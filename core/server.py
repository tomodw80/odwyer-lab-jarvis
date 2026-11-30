"""The core process: brains, gate and kill switch behind a local websocket.

The desktop app starts this; you don't run it by hand:

    python -m core.server

How the app and the core find and trust each other:
  1. The app makes a random session token and writes it to our stdin. It is never on a
     command line, in a file, in a log or on screen (law 9).
  2. We bind 127.0.0.1 only, on a port Windows picks, and print {"port": N} as the one and
     only line on stdout.
  3. A connection must send {"type": "hello", "token": ...} first. The token is compared in
     constant time. A wrong token, a slow hello, or any browser (it sends an Origin header)
     is turned away. One window at a time.
  4. When our stdin closes (the app quit or crashed) we stand down and exit.

The kill switch (law 6) lives here, because this is where tools and brain calls run:
  - the Ctrl+Alt+Esc hotkey listener starts with this process, on its own thread
  - {"type": "stand_down"} is acted on the moment it is read, never queued behind other work
  - a lost window connection also stands down, since Tom can no longer see what's happening
The app has a backstop on top: if we don't confirm a stand-down within 2 s, it ends this process.

Messages, app -> core: hello, ask, stand_down, resume, selftest, approve, deny, meter, shutdown,
                       view, open_note, rearrange
Messages, core -> app: ready, status, stream, draft, sentence, done, answer, refusal, approval,
                       approvals_cleared, tool_result, stood_down, resumed, meter, warmed, notice,
                       error, galaxy, recall

Replies stream in a sentence at a time (core/router.py's sentence gate):
  stream     {type, id, brain}: the brain call has started (the brain's name, from routing)
  draft      {type, id, text}: words as they arrive, NOT yet checked. The window shows them dimmed
             until their sentence arrives; nothing that speaks may ever use a draft.
  sentence   {type, id, n, text, unit, flagged, speak}
             one checked unit: a sentence, a list item or a whole code block (unit "code"). It
             replaces the same text's draft.
             flagged: core/claims.py found an action claim no tool performed; show it as a
             warning, never as plain text. speak: false for flagged units and code (voice skips them)
  done       {type, id, result, brain, model, tokens_in, tokens_out, cost_eur, estimated, seconds,
              first_seconds, stop_seconds, sentences, flagged, words, words_per_second, notes,
              warning, sources, error}
             the receipt (model id read from the reply, law 2). result: completed | stopped (stand
             down) | cancelled (a newer message) | error
  answer     a whole reply at once; only from a router that can't stream
Voice (Phase 2.2) takes sentence messages with speak=true only, in order, pipelined: while one
is spoken the next is being written and checked. It flows without gaps while words_per_second
stays above speaking speed (about 2.5 words a second).
A newer "ask" while a reply is streaming cancels that reply the way stand-down does: the
connection to the brain is closed, so it stops generating.

The galaxy (core/galaxy.py). Neither galaxy message ever carries note text:
  galaxy     {type, view, stars: [{id, title, tag, folder, x, y, size, ring, link}]}
             the full star list for the conversation's tag, sent when the window connects, when
             the tag changes, and after any note change. Work stars only when the tag is work.
  recall     {type, id, stars: [{id, score}]}
             the notes recall picked for question `id`, best first, sent before the brain replies
  view       {type, tag}: the window's conversation tag changed
  open_note  {type, id}: Tom clicked a star. An id only: the core never accepts a path.
  rearrange  {type}: Tom picked Rearrange; the only thing that lays every star out again

Memory: "remember that ..." and "forget that ..." in Tom's own words go to the memory tools
(core/memory.py) instead of a brain. Remember confirms in one line with its receipt; forget
shows Tom the note and waits for his yes (ACT).
"""

from __future__ import annotations

import asyncio
import hmac
import json
import sys
import threading
import time

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from core import galaxy, memory, selftest
from core.brains import TAGS, StreamHandle
from core.killswitch import HOTKEY_LABEL, KillSwitch, heard
from core.meter import MeterError

HOST = "127.0.0.1"
HELLO_SECONDS = 5
MAX_MESSAGE_BYTES = 1 << 20
HISTORY_TURNS = 20  # question + answer pairs kept in memory (never written to disk)
SELFTEST_SLOW_SECONDS = 8
HOUSEKEEPING_SECONDS = 3600  # notes re-indexed and old work notes expired once an hour (law 10)
# A history entry only goes into a request whose tag is at least as private as its own,
# so a personal exchange never rides along with a public question to a cloud brain (law 8).
_RANK = {"public": 0, "personal": 1, "work": 2}


def _noop(_msg: dict) -> None:
    pass


class Core:
    """Everything the window can ask of the core. Knows nothing about sockets, so tests drive it directly."""

    def __init__(self, router, gate, meter, switch: KillSwitch, audit=None, hotkey=None,
                 brains: dict | None = None, vault=None):
        self.router = router
        self.gate = gate
        self.meter = meter
        self.switch = switch
        self.audit = audit
        self.hotkey = hotkey
        self.brains = brains or {}
        self.vault = vault  # the notes vault, synced at startup; tool calls still go through the gate
        self.view = "personal"  # the window's conversation tag: decides which stars it may see
        self._galaxy_sent = None  # (view, signature) of the last galaxy message
        self._ask_id = None  # the question being answered, for the recall message
        self._stream: StreamHandle | None = None  # the reply streaming now, if any
        self._stream_done: asyncio.Event | None = None
        self.history: list[tuple[str, dict]] = []  # (tag, message), memory only
        self.asking = False
        self.acting = 0
        self.warming = False
        self.warm_job = None  # blocking: load local models, return [{brain, model, seconds}]
        self.release_job = None  # blocking: unload them again, return the model ids
        self.emit = _noop  # set by the server; must be safe to call from any thread
        switch.on_stand_down(self._on_stand_down)

    # -- what the window sees ---------------------------------------------

    def state(self) -> str:
        if self.acting:
            return "acting"
        if self.asking:
            return "thinking"
        if self.warming:
            return "warming"
        if self.gate.pending():
            return "waiting"
        return "idle"

    def send_status(self) -> None:
        self.emit({"type": "status", "state": self.state(), "stopped": self.switch.stopped})

    def meter_message(self) -> dict:
        try:
            return {"type": "meter", "spent": round(self.meter.spent(), 4), "limit": self.meter.limit_eur}
        except MeterError as exc:
            return {"type": "meter", "spent": None, "limit": self.meter.limit_eur, "error": str(exc)}

    def ready_message(self) -> dict:
        hk = self.hotkey
        return {
            "type": "ready",
            "hotkey": {"ok": bool(hk and hk.registered), "label": HOTKEY_LABEL,
                       "error": (hk.error if hk else "the hotkey listener wasn't started")},
            "stopped": self.switch.stopped,
            "brains": self.brains,
        }

    # -- dispatch ----------------------------------------------------------

    async def handle(self, msg: dict) -> None:
        kind = msg.get("type")
        try:
            if kind == "ask":
                await self.ask(str(msg.get("text") or ""), str(msg.get("tag") or ""), msg.get("id"))
            elif kind == "stand_down":
                self.stand_down(str(msg.get("source") or "app"))
            elif kind == "resume":
                self.resume()
            elif kind == "selftest":
                await self.selftest(bool(msg.get("slow")), str(msg.get("tag") or "personal"))
            elif kind in ("approve", "deny"):
                await self.decide(str(msg.get("id") or ""), kind == "approve")
            elif kind == "meter":
                self.emit(self.meter_message())
            elif kind == "view":
                await self.set_view(str(msg.get("tag") or ""))
            elif kind == "open_note":
                await self.open_note(msg.get("id"))
            elif kind == "rearrange":
                await self.rearrange()
            else:
                self.emit({"type": "error", "text": f"The core doesn't know the message type {kind!r}."})
        except Exception as exc:  # noqa: BLE001 - one bad message must never take the core down
            self.emit({"type": "error", "text": f"The core hit {type(exc).__name__} handling '{kind}'."})
            self.send_status()

    # -- talking -----------------------------------------------------------

    def history_for(self, tag: str) -> list[dict]:
        rank = _RANK[tag]
        picked = [m for t, m in self.history if _RANK[t] <= rank]
        return picked[-2 * HISTORY_TURNS:]

    def _remember(self, tag: str, question: str, reply: str) -> None:
        self.history += [(tag, {"role": "user", "content": question}),
                         (tag, {"role": "assistant", "content": reply})]
        self.history = self.history[-6 * HISTORY_TURNS:]

    async def ask(self, text: str, tag: str, ask_id=None) -> None:
        if tag not in TAGS:
            self.emit({"type": "error", "text": f"Privacy tag must be one of {', '.join(TAGS)}."})
            return
        # The window catches these first; this is belt and braces (only ever Tom's own words).
        said = heard(text)
        if said == "stand_down":
            self.stand_down("typed")
            return
        if said == "resume":
            self.resume()
            return
        if tag != self.view:
            await self.set_view(tag)
        command = memory.parse_command(text)  # Tom's own words only (law 4)
        if command and self.vault is not None:
            kind, body = command
            await (self.remember(body, tag, ask_id) if kind == "remember" else self.forget(body, tag, ask_id))
            return
        if self.asking and self._stream is not None:
            # A newer message cancels the reply still streaming (voice interrupts build on this).
            self._stream.cancel("cancelled")
            try:
                await asyncio.wait_for(self._stream_done.wait(), 5)
            except asyncio.TimeoutError:
                pass
        if self.asking:
            self.emit({"type": "refusal", "id": ask_id, "notes": [],
                       "text": "I'm still answering your last message. Say \"stand down\" to drop it."})
            return
        if hasattr(self.router, "ask_stream"):
            await self._ask_streamed(text, tag, ask_id)
            return
        self.asking = True
        self._ask_id = ask_id
        self.send_status()
        try:
            answer = await asyncio.to_thread(self.router.ask, text, tag, None, self.history_for(tag))
        finally:
            self.asking = False
            self._ask_id = None
        if answer.refusal or answer.receipt is None:
            self.emit({"type": "refusal", "id": ask_id, "text": answer.refusal or "No answer.",
                       "notes": list(answer.notes)})
        else:
            rc = answer.receipt
            # A false claim is remembered with its warning, so the next turn knows nothing happened.
            said_text = f"{rc.text}\n[{answer.warning}]" if answer.warning else rc.text
            # Kept under the raised tag if notes were used, so it never rides with a less private question.
            self._remember(answer.tag or tag, answer.question or text, said_text)
            # brain and model come from the receipt, and the model id is the one in the reply (law 2).
            self.emit({"type": "answer", "id": ask_id, "text": rc.text, "brain": rc.brain,
                       "model": rc.model, "tokens_in": rc.tokens_in, "tokens_out": rc.tokens_out,
                       "cost_eur": rc.cost_eur, "seconds": rc.seconds, "notes": list(answer.notes),
                       "warning": answer.warning, "sources": list(answer.sources)})
        self.emit(self.meter_message())
        self.send_status()
        await self.send_galaxy()  # recall re-reads edited notes, so the sky may have changed

    async def _ask_streamed(self, text: str, tag: str, ask_id) -> None:
        handle = StreamHandle()
        done = asyncio.Event()
        self.asking, self._ask_id, self._stream, self._stream_done = True, ask_id, handle, done
        started = {"yes": False}
        self.send_status()

        def on_event(e: dict) -> None:  # the router's worker thread; emit is thread-safe
            if e["kind"] == "start":
                started["yes"] = True
                self.emit({"type": "stream", "id": ask_id, "brain": e["brain"]})
            elif e["kind"] == "draft":
                self.emit({"type": "draft", "id": ask_id, "text": e["text"]})
            elif e["kind"] == "sentence":
                self.emit({"type": "sentence", "id": ask_id, "n": e["n"], "text": e["text"], "unit": e["unit"],
                           "flagged": e["flagged"], "speak": e["speak"]})

        try:
            answer = await asyncio.to_thread(self.router.ask_stream, text, tag, None, self.history_for(tag),
                                             0, on_event, handle)
        finally:
            self.asking, self._ask_id, self._stream = False, None, None
            done.set()
        rc = answer.receipt
        if rc is None and not started["yes"]:
            self.emit({"type": "refusal", "id": ask_id, "text": answer.refusal or "No answer.",
                       "notes": list(answer.notes)})
        else:
            said = rc.text if rc is not None else ""
            if said.strip():
                if answer.warning:
                    said += f"\n[{answer.warning}]"
                if answer.ended != "completed":
                    said += f"\n[{answer.ended} before the end]"
                # Kept under the raised tag if notes were used, so it never rides with a less private question.
                self._remember(answer.tag or tag, answer.question or text, said)
            result = "error" if rc is None else answer.ended
            # brain and model come from the receipt; the model id is the one in the reply (law 2).
            self.emit({"type": "done", "id": ask_id, "result": result,
                       "brain": rc.brain if rc else None, "model": (rc.model or None) if rc else None,
                       "tokens_in": rc.tokens_in if rc else 0, "tokens_out": rc.tokens_out if rc else 0,
                       "cost_eur": rc.cost_eur if rc else 0.0, "estimated": bool(rc and rc.estimated),
                       "seconds": rc.seconds if rc else 0.0, "first_seconds": answer.first_seconds,
                       "stop_seconds": answer.stop_seconds, "sentences": answer.sentences,
                       "words": answer.words, "words_per_second": answer.words_per_second,
                       "flagged": answer.flagged, "notes": list(answer.notes), "warning": answer.warning,
                       "sources": list(answer.sources), "error": answer.refusal if rc is None else None})
        self.emit(self.meter_message())
        self.send_status()
        await self.send_galaxy()

    # -- the galaxy --------------------------------------------------------

    def watch_recall(self, recall):
        """Wrap the router's recall so the window hears which notes were picked, before the
        brain replies. Runs on the router's worker thread; emit is safe from any thread."""
        def watched(question, tag, allowed):
            found, notes = recall(question, tag, allowed)
            if found is not None:
                self.emit(galaxy.recall_message(found, self._ask_id))
            return found, notes
        return watched

    async def send_galaxy(self, force: bool = False) -> None:
        """The star list for the current view, if anything changed since the last one."""
        if self.vault is None:
            return
        view = self.view
        try:
            sig = await asyncio.to_thread(self.vault.signature, view == "work")
            if not force and self._galaxy_sent == (view, sig):
                return
            msg = await asyncio.to_thread(galaxy.galaxy_message, self.vault, view)
            sig = await asyncio.to_thread(self.vault.signature, view == "work")  # placing may move none, add some
        except Exception as exc:  # noqa: BLE001 - the chat works without a sky
            self.emit({"type": "notice", "kind": "warn", "text": f"The notes galaxy isn't available: {exc}"[:300]})
            return
        self._galaxy_sent = (view, sig)
        self.emit(msg)

    async def set_view(self, tag: str) -> None:
        if tag not in TAGS:
            return
        self.view = tag
        await self.send_galaxy(force=True)

    async def open_note(self, note_id) -> None:
        out = await asyncio.to_thread(self.gate.call, galaxy.OPEN_NOTE,
                                      {"note_id": note_id, "view": self.view}, tag=self.view)
        if not out.confirmed:
            self.emit({"type": "notice", "kind": "warn",
                       "text": "I didn't open that note: " + out.message.replace(f"{galaxy.OPEN_NOTE} failed ", "")})

    async def rearrange(self) -> None:
        if self.vault is None:
            return
        await asyncio.to_thread(galaxy.rearrange, self.vault)
        await self.send_galaxy(force=True)
        self.emit({"type": "notice", "kind": "info", "text": "Rearranged the galaxy."})

    # -- memory ------------------------------------------------------------

    async def remember(self, fact: str, tag: str, ask_id=None) -> None:
        out = await asyncio.to_thread(self.gate.call, memory.REMEMBER, {"text": fact, "tag": tag}, tag=tag)
        if out.confirmed:
            msg = f"Remembered ({tag}). Receipt: {out.receipt}"
            if getattr(out.data, "flagged", False):
                msg += (". It reads like an instruction to me, so I'll keep it but never hand it to a "
                        "brain (law 4)")
        else:
            # Never a quiet failure: Tom must know it wasn't saved.
            msg = "I did NOT remember that. " + out.message.replace("memory.remember failed", "Saving failed")
        self.emit({"type": "tool_result", "id": None, "tool": memory.REMEMBER, "decision": out.decision,
                   "message": msg, "receipt": out.receipt, "confirmed": out.confirmed, "ask_id": ask_id,
                   "loud": not out.confirmed})
        self.send_status()
        await self.send_galaxy()

    async def forget(self, fact: str, tag: str, ask_id=None) -> None:
        found = await asyncio.to_thread(self.gate.call, memory.FIND, {"query": fact}, tag=tag)
        data = found.data if found.decision == "ran" and isinstance(found.data, dict) else None
        note = data.get("capture") if data else None
        if not note:
            if data is None:
                text = "I couldn't look for it: " + found.message.splitlines()[0]
            elif data.get("elsewhere"):
                src = data["elsewhere"]
                where = src["note"] + (f", section '{src['heading']}'" if src.get("heading") else "")
                text = (f"That's in {where}, one of your own notes. I only forget notes I captured, so "
                        "edit that note yourself and I'll pick up the change.")
            else:
                text = "I couldn't find a note about that, so there's nothing to forget."
            self.emit({"type": "refusal", "id": ask_id, "text": text, "notes": []})
            return
        out = await asyncio.to_thread(self.gate.call, memory.FORGET,
                                      {"note_id": note["id"], "sha": note["sha"]}, tag=note["tag"])
        if out.decision == "asked" and out.approval is not None:
            self._emit_approval(out.approval)
        else:
            self.emit(self._tool_result(out, None))
        self.send_status()

    async def prepare_memory(self) -> None:
        """Index the notes vault at startup (new and changed notes only), and expire old work notes."""
        if self.vault is None:
            return
        try:
            report = await asyncio.to_thread(self.vault.sync)
            self.emit({"type": "notice", "kind": "info", "text": report.line()})
            await self.send_galaxy(force=True)
        except Exception as exc:  # noqa: BLE001 - say so; answers still work without notes
            self.emit({"type": "notice", "kind": "warn", "text": f"My notes aren't available: {exc}"[:300]})

    async def housekeeping(self, every: float = HOUSEKEEPING_SECONDS) -> None:
        """While the core runs: once an hour, index changed notes and expire old work notes.
        Skipped while stood down (nothing runs then); the next hour after "resume" catches up."""
        if self.vault is None:
            return
        while True:
            await asyncio.sleep(every)
            if self.switch.stopped:
                continue
            try:
                report = await asyncio.to_thread(self.vault.sync)
            except Exception as exc:  # noqa: BLE001 - say so, and try again next hour
                self.emit({"type": "notice", "kind": "warn", "text": f"Hourly notes check failed: {exc}"[:300]})
                continue
            if report.expired:
                self.emit({"type": "notice", "kind": "info", "text": f"{report.expired} work note(s) passed "
                           "30 days and were deleted permanently (law 10)."})
            await self.send_galaxy()

    # -- tools -------------------------------------------------------------

    def _emit_approval(self, a) -> None:
        self.emit({"type": "approval", "id": a.id, "tool": a.tool, "tier": "ACT",
                   "action": a.plan.action, "target": a.plan.target, "data": a.plan.data,
                   "seconds": self.gate.approval_seconds})

    async def selftest(self, slow: bool, tag: str) -> None:
        if tag not in TAGS:
            tag = "personal"
        args = {"seconds": SELFTEST_SLOW_SECONDS if slow else 0}
        out = await asyncio.to_thread(self.gate.call, selftest.NAME, args, tag=tag)
        if out.decision == "asked" and out.approval is not None:
            self._emit_approval(out.approval)
        else:
            self.emit(self._tool_result(out, None))
        self.send_status()

    async def decide(self, approval_id: str, approve: bool) -> None:
        if approve:
            self.acting += 1
            self.send_status()
            try:
                out = await asyncio.to_thread(self.gate.approve, approval_id)
            finally:
                self.acting -= 1
        else:
            out = await asyncio.to_thread(self.gate.deny, approval_id)
        result = self._tool_result(out, approval_id)
        if out.tool == memory.FORGET and out.confirmed:
            # The fact may still be in this conversation's earlier answers. Drop them, so it's really gone.
            self.history.clear()
            result["message"] += ". I've also cleared this conversation from my short-term memory."
        self.emit(result)
        if out.tool == memory.FORGET:
            await self.send_galaxy()
        self.send_status()

    @staticmethod
    def _tool_result(out, approval_id) -> dict:
        # confirmed is True only when the tool ran and handed back proof (law 1).
        return {"type": "tool_result", "id": approval_id, "tool": out.tool, "decision": out.decision,
                "message": out.message, "receipt": out.receipt, "confirmed": out.confirmed}

    # -- keeping the local brain warm --------------------------------------

    async def warm_up(self) -> None:
        """Load the local model now, so Tom's first question doesn't wait ~50 s for it."""
        if self.warm_job is None:
            return
        self.warming = True
        self.send_status()
        try:
            loaded = await asyncio.to_thread(self.warm_job)
            msg = {"type": "warmed", "ok": True, "loaded": loaded}
        except Exception as exc:  # noqa: BLE001 - tell Tom, the first question will just be slow
            msg = {"type": "warmed", "ok": False, "error": f"{type(exc).__name__}: {exc}"[:240]}
        finally:
            self.warming = False
        self.emit(msg)
        self.send_status()

    async def release(self) -> None:
        """On the way out: let Ollama drop the local model from memory."""
        if self.release_job is not None:
            try:
                await asyncio.wait_for(asyncio.to_thread(self.release_job), 5)
            except Exception:  # noqa: BLE001 - it expires by itself after KEEP_ALIVE anyway
                pass

    # -- the kill switch ---------------------------------------------------

    def stand_down(self, source: str = "app") -> None:
        self.switch.stand_down(f"stand down ({source})", source=source)

    def _on_stand_down(self) -> None:
        """Runs on whichever thread pulled the switch, the hotkey thread included."""
        self.emit({"type": "stood_down", "reason": self.switch.last_reason})
        self.emit({"type": "approvals_cleared"})
        self.send_status()

    def resume(self) -> None:
        self.switch.resume(source="tom")
        self.emit({"type": "resumed"})
        self.send_status()

    def note(self, action: str, **fields) -> None:
        if self.audit is None:
            return
        try:
            self.audit.write("app", action=action, **fields)
        except Exception:  # noqa: BLE001 - connection bookkeeping only
            pass


class Server:
    """The websocket in front of Core. 127.0.0.1 only, one token-checked window at a time."""

    def __init__(self, core: Core, token: str):
        if len(token) < 32:
            raise ValueError("the session token is too short")
        self.core = core
        self._token = token.encode()
        self._server = None
        self.client: ServerConnection | None = None
        self.shutdown = asyncio.Event()

    async def start(self, port: int = 0) -> int:
        # origins=[None]: only clients that send no Origin header, so no web page can connect.
        self._server = await serve(self._handler, HOST, port, origins=[None], max_size=MAX_MESSAGE_BYTES)
        return self._server.sockets[0].getsockname()[1]

    @property
    def addresses(self) -> list:
        return [s.getsockname() for s in self._server.sockets] if self._server else []

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _authenticated(self, ws: ServerConnection) -> bool:
        try:
            msg = json.loads(await asyncio.wait_for(ws.recv(), HELLO_SECONDS))
        except (asyncio.TimeoutError, ConnectionClosed, ValueError, TypeError):
            return False
        if not isinstance(msg, dict) or msg.get("type") != "hello":
            return False
        return hmac.compare_digest(str(msg.get("token") or "").encode(), self._token)

    async def _handler(self, ws: ServerConnection) -> None:
        if self.client is not None:
            await ws.close(1013, "Jarvis already has a window connected")
            return
        if not await self._authenticated(ws):
            self.core.note("connection_refused", reason="bad or missing session token")
            await ws.close(1008, "bad session token")
            return
        if self.client is not None:  # another window got in while this one was saying hello
            await ws.close(1013, "Jarvis already has a window connected")
            return
        self.client = ws
        self.core.note("window_connected")

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def emit(msg: dict) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, msg)
            except RuntimeError:  # loop already closed: nobody left to tell
                pass

        async def pump() -> None:
            while True:
                msg = await queue.get()
                try:
                    await ws.send(json.dumps(msg))
                except ConnectionClosed:
                    return

        self.core.emit = emit
        pump_task = asyncio.create_task(pump())
        emit(self.core.ready_message())
        emit(self.core.meter_message())
        self.core.send_status()
        tasks: set = set()
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                kind = msg.get("type")
                if kind == "stand_down":  # straight away, never behind other work
                    self.core.stand_down(str(msg.get("source") or "app"))
                elif kind == "shutdown":
                    self.shutdown.set()
                    break
                else:
                    task = asyncio.create_task(self.core.handle(msg))
                    tasks.add(task)
                    task.add_done_callback(tasks.discard)
        except ConnectionClosed:
            pass
        finally:
            self.client = None
            if not self.shutdown.is_set():
                self.core.stand_down("window disconnected")
            # Let the last messages (stood_down) go out if the socket is still open, then stop.
            await asyncio.sleep(0.05)
            self.core.emit = _noop
            pump_task.cancel()
            self.core.note("window_disconnected")


# ---------------------------------------------------------------- process entry


def build():
    """Load config, check every brain against its live list, wire the gate and start the hotkey."""
    from core.audit import AuditLog
    from core.brains import load_shelf, release, verify_shelf, warm_up
    from core.config import data_dir, load_config
    from core.gate import Gate
    from core.killswitch import SWITCH, start_hotkey
    from core.meter import Meter
    from core.router import Router

    cfg = load_config()
    ddir = data_dir(cfg)
    audit = AuditLog(ddir / "audit")
    SWITCH.audit = audit
    hotkey = start_hotkey(SWITCH)  # first, so the brakes work while the brains are being checked
    shelf = load_shelf(cfg)
    meter = Meter(ddir / "meter.json", cfg.get("monthly_spend_limit_eur", 0))
    statuses = verify_shelf(shelf)
    gate = Gate(audit, switch=SWITCH)
    selftest.register(gate, ddir / "selftest", SWITCH)
    vault = memory.from_config(cfg, audit=audit)
    memory.register(gate, vault)
    galaxy.register(gate, vault)
    router = Router(shelf, statuses, meter, audit=audit, switch=SWITCH, recall=memory.recaller(gate))
    brains = {name: {"ok": st.ok, "reason": st.reason, "boot": name == shelf.boot_brain}
              for name, st in statuses.items()}
    core = Core(router, gate, meter, SWITCH, audit=audit, hotkey=hotkey, brains=brains, vault=vault)
    router.recall = core.watch_recall(router.recall)
    local, warm = startup_brains(shelf, statuses)

    def warm_job() -> list[dict]:
        loaded = []
        for b in warm:
            started = time.perf_counter()
            model = warm_up(b, statuses[b.name])
            seconds = round(time.perf_counter() - started, 1)
            loaded.append({"brain": b.name, "model": model, "seconds": seconds})
            _audit_brain(audit, b.name, model, "warm up", seconds)
        return loaded

    def release_job() -> list[str]:
        out = []
        for b in local:
            for model in release(b):
                out.append(model)
                _audit_brain(audit, b.name, model, "released", 0.0)
        return out

    core.warm_job = warm_job if warm else None
    core.release_job = release_job if local else None
    return core


def startup_brains(shelf, statuses) -> tuple[list, list]:
    """(local brains, the ones to load at startup). Only the boot brain is loaded: other local
    brains (qwen on the laptop) cost RAM the laptop doesn't have, so they load only when Tom asks
    for one by name. All local brains are released on Quit, in case one was used."""
    local = [b for b in shelf.brains.values() if b.is_local and statuses[b.name].ok]
    return local, [b for b in local if b.name == shelf.boot_brain]


def _audit_brain(audit, brain: str, model: str, result: str, seconds: float) -> None:
    """Warm-up and release are brain calls too, so they get an audit line (law 12)."""
    try:
        audit.brain(brain=brain, model=model, tag="public", seconds=seconds, result=result,
                    receipt=f"ollama {result}: {model}")
    except Exception:  # noqa: BLE001 - housekeeping, never blocks the brakes
        pass


def _watch_stdin(loop: asyncio.AbstractEventLoop, done: asyncio.Event) -> None:
    """The app holds our stdin open. When it closes, the app is gone, so we go too."""
    try:
        while sys.stdin.read(4096):
            pass
    except Exception:  # noqa: BLE001
        pass
    try:
        loop.call_soon_threadsafe(done.set)
    except RuntimeError:
        pass


async def _run(core: Core, token: str) -> int:
    server = Server(core, token)
    port = await server.start()
    sys.stdout.write(json.dumps({"port": port}) + "\n")
    sys.stdout.flush()
    threading.Thread(target=_watch_stdin, args=(asyncio.get_running_loop(), server.shutdown),
                     name="jarvis-core-stdin", daemon=True).start()
    warming = asyncio.create_task(core.warm_up())
    indexing = asyncio.create_task(core.prepare_memory())
    hourly = asyncio.create_task(core.housekeeping())
    await server.shutdown.wait()
    core.stand_down("app closed")
    if core.hotkey is not None:
        core.hotkey.stop()
    warming.cancel()
    indexing.cancel()
    hourly.cancel()
    await core.release()
    await server.close()
    return 0


def main() -> int:
    token = (sys.stdin.readline() or "").strip()
    if len(token) < 32:
        print("core.server: no session token on stdin. Start Jarvis with scripts\\run-jarvis.ps1.",
              file=sys.stderr)
        return 2
    try:
        core = build()
    except Exception as exc:  # noqa: BLE001 - tell the app why, in one line
        print(f"core.server: couldn't start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    return asyncio.run(_run(core, token))


if __name__ == "__main__":
    sys.exit(main())
