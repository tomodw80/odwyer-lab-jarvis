"""Streaming replies through the sentence gate (core/router.py ask_stream, core/brains.py stream).

The stop tests run a real HTTP server on 127.0.0.1 that streams like Ollama, slowly, and notes
when the client hangs up: proof that stopping closes the connection, so the brain stops
generating, rather than just hiding the text.
"""

import asyncio
import json
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from core.audit import AuditLog
from core.brains import Brain, LiveStatus, Shelf, StreamHandle, stream
from core.killswitch import KillSwitch
from core.meter import Meter
from core.router import Router
from core.server import Core

SECRET = "Zanzibar-ottoman-7731"  # a word that must never reach the audit log


# ---------------------------------------------------------------- a fake Ollama that streams


class FakeOllama:
    """Streams NDJSON chunks with a delay between them; records disconnects and chunks sent."""

    def __init__(self, pieces, delay=0.05, thinking=(), stall_after=None, stall=5.0):
        self.pieces, self.delay, self.thinking = list(pieces), delay, list(thinking)
        self.stall_after, self.stall = stall_after, stall  # go quiet (a slow, thinking brain) after chunk n
        self.sent = 0
        self.hung_up = threading.Event()
        self.hung_up_at = None
        self.finished = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _client_left(self, seconds):
                """Stay quiet for `seconds`, watching the socket the way a real server does:
                True as soon as the client closes its end."""
                end = time.perf_counter() + seconds
                while time.perf_counter() < end:
                    ready, _, _ = select.select([self.connection], [], [], 0.05)
                    if ready:
                        try:
                            if self.connection.recv(1, socket.MSG_PEEK) == b"":
                                return True
                        except OSError:
                            return True
                return False

            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                chunks = [{"model": "gemma4:e2b", "message": {"role": "assistant", "content": "",
                                                              "thinking": t}, "done": False}
                          for t in outer.thinking]
                chunks += [{"model": "gemma4:e2b", "message": {"role": "assistant", "content": p}, "done": False}
                           for p in outer.pieces]
                chunks.append({"model": "gemma4:e2b", "message": {"role": "assistant", "content": ""},
                               "done": True, "done_reason": "stop", "prompt_eval_count": 50,
                               "eval_count": len(chunks), "created_at": "2026-11-30T12:00:00Z"})
                try:
                    for c in chunks:
                        self.wfile.write((json.dumps(c) + "\n").encode())
                        self.wfile.flush()
                        outer.sent += 1
                        time.sleep(outer.delay)
                        if outer.sent == outer.stall_after and self._client_left(outer.stall):
                            raise ConnectionAbortedError("client hung up while the brain was quiet")
                    outer.finished.set()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    outer.hung_up_at = time.perf_counter()
                    outer.hung_up.set()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def ollama_factory():
    made = []

    def make(*a, **kw):
        f = FakeOllama(*a, **kw)
        made.append(f)
        return f

    yield make
    for f in made:
        f.close()


def local_brain(url, name="local"):
    return Brain(name=name, provider="ollama", model="gemma4:e2b",
                 allowed_tags=frozenset({"public", "personal", "work"}), tools_allowed=False,
                 price_in=0, price_out=0, base_url=url)


def router_for(tmp_path, brain, switch=None, **kw):
    shelf = Shelf(brains={brain.name: brain}, boot_brain=brain.name, personal_allowed_cloud=frozenset(),
                  usd_to_eur=0.86)
    audit = AuditLog(tmp_path / "audit")
    meter = Meter(tmp_path / "meter.json", 10.0)
    return Router(shelf, {brain.name: LiveStatus(ok=True)}, meter, audit=audit, switch=switch, **kw), audit, meter


def quiet_switch():
    return KillSwitch(releaser=lambda skip=frozenset(): 0)


def audit_text(tmp_path):
    return "".join(p.read_text(encoding="ascii", errors="replace") for p in (tmp_path / "audit").glob("*.jsonl"))


def brain_lines(tmp_path):
    return [json.loads(line) for line in audit_text(tmp_path).splitlines() if '"kind": "brain"' in line
            or '"kind":"brain"' in line]


# ---------------------------------------------------------------- the sentence gate


def test_sentences_arrive_one_at_a_time_before_the_reply_ends(tmp_path, ollama_factory):
    fake = ollama_factory(["Good ", "morning, sir. ", "It's 3.", "5 degrees at 11:", "30. ", "Bring a coat."],
                          delay=0.03)
    router, _, _ = router_for(tmp_path, local_brain(fake.url))
    events = []
    ans = router.ask_stream("weather?", "personal", on_event=lambda e: events.append((time.perf_counter(), e)))
    kinds = [e["kind"] for _, e in events]
    assert kinds[0] == "start" and events[0][1]["brain"] == "local"
    sentences = [e["text"].strip() for _, e in events if e["kind"] == "sentence"]
    assert sentences == ["Good morning, sir.", "It's 3.5 degrees at 11:30.", "Bring a coat."]
    assert ans.ended == "completed" and ans.receipt.model == "gemma4:e2b"  # law 2: from the reply
    assert ans.receipt.text == "Good morning, sir. It's 3.5 degrees at 11:30. Bring a coat."
    assert ans.first_seconds is not None and ans.first_seconds < ans.receipt.seconds


def test_a_false_action_claim_is_released_flagged_never_plain(tmp_path, ollama_factory):
    fake = ollama_factory(["Right away, sir. ", "I've set a timer for ten minutes. ", "Enjoy the pasta."], delay=0)
    router, _, _ = router_for(tmp_path, local_brain(fake.url))
    events = []
    ans = router.ask_stream("set a timer for the pasta", "personal", on_event=events.append)
    sent = [e for e in events if e["kind"] == "sentence"]
    assert [(e["text"].strip(), e["flagged"], e["speak"]) for e in sent] == [
        ("Right away, sir.", False, True),
        ("I've set a timer for ten minutes.", True, False),  # flagged, and the voice skips it
        ("Enjoy the pasta.", False, True),
    ]
    assert sent[1]["claims"] == ["i-did"]
    assert ans.flagged == 1 and ans.warning == "No action was taken: no tool ran."  # whole-reply check too
    claim_lines = [json.loads(x) for x in audit_text(tmp_path).splitlines() if '"claim"' in x]
    assert claim_lines and claim_lines[-1]["result"] == "false_claim"


def test_code_blocks_come_whole_and_are_never_spoken(tmp_path, ollama_factory):
    fake = ollama_factory(["Try:\n```py", "thon\nx = 1. ", "Stop.\n", "```\nDone."], delay=0)
    router, _, _ = router_for(tmp_path, local_brain(fake.url))
    events = []
    router.ask_stream("code?", "public", on_event=events.append)
    sent = [e for e in events if e["kind"] == "sentence"]
    assert [e["unit"] for e in sent] == ["text", "code", "text"]
    assert sent[1]["text"].strip() == "```python\nx = 1. Stop.\n```" and sent[1]["speak"] is False


# ---------------------------------------------------------------- thinking is never emitted


def test_thinking_text_is_never_emitted_shown_or_stored(tmp_path, ollama_factory):
    fake = ollama_factory(["<think>Tom wants ", f"{SECRET}. I'll fib.</thi", "nk>Hello, sir. ",
                           "<thinking>more secrets</thinking>All well."],
                          delay=0, thinking=[f"reasoning field: {SECRET}"])
    router, _, _ = router_for(tmp_path, local_brain(fake.url))
    events = []
    ans = router.ask_stream("hi", "personal", on_event=events.append)
    shown = "".join(e["text"] for e in events if e["kind"] == "sentence")
    assert shown == "Hello, sir. All well."
    assert ans.receipt.text == shown
    for leak in (SECRET, "fib", "secrets", "think", "reasoning"):
        assert leak not in json.dumps(events) and leak not in ans.receipt.text
    assert SECRET not in audit_text(tmp_path)


def test_stream_drops_thinking_before_on_text_sees_it(ollama_factory):
    fake = ollama_factory(["<think>no</think>", "Yes."], delay=0, thinking=["hidden"])
    pieces = []
    r = stream(local_brain(fake.url), [{"role": "user", "content": "q"}], on_text=pieces.append,
               status=LiveStatus(ok=True))
    assert "".join(pieces) == "Yes." == r.text and r.ended == "completed" and r.tokens_out > 0


# ---------------------------------------------------------------- stopping (law 6)


def test_stand_down_closes_the_connection_mid_reply(tmp_path, ollama_factory):
    pieces = ["First sentence here. ", "Second"] + [f" word{i}" for i in range(200)] + [". End."]
    # After two chunks the brain goes quiet for 5 s, as a model does while it thinks. Only closing
    # the connection stops it inside that silence; checking between chunks would wait it out.
    fake = ollama_factory(pieces, delay=0.02, stall_after=2, stall=5.0)
    switch = quiet_switch()
    router, _, _ = router_for(tmp_path, local_brain(fake.url), switch=switch)
    events, out = [], {}
    first = threading.Event()

    def on_event(e):
        events.append((time.perf_counter(), e))
        if e["kind"] == "sentence":
            first.set()

    t = threading.Thread(target=lambda: out.setdefault("ans", router.ask_stream("go", "public", on_event=on_event)))
    t.start()
    assert first.wait(5)
    stopped_at = time.perf_counter()
    switch.stand_down("test", source="test")
    t.join(5)
    ans = out["ans"]
    assert ans.ended == "stopped" and ans.receipt.ended == "stopped"
    assert fake.hung_up.wait(3), "the brain's connection was not closed"
    sent_then = fake.sent
    time.sleep(0.3)
    assert fake.sent == sent_then and not fake.finished.is_set()  # it really stopped generating
    assert fake.sent < len(pieces) // 2
    assert not [e for ts, e in events if ts > stopped_at and e["kind"] == "sentence"]  # nothing shown after
    assert ans.stop_seconds is not None and ans.stop_seconds < 1.0
    (line,) = brain_lines(tmp_path)
    assert line["result"] == "stopped" and line["streamed"] is True and line["stop_s"] < 1.0


def test_a_new_message_cancels_the_reply_still_streaming(tmp_path, ollama_factory):
    slow = ollama_factory(["One. ", "Two"] + [" more" for _ in range(300)], delay=0.02, stall_after=2, stall=5.0)
    switch = quiet_switch()
    router, _, _ = router_for(tmp_path, local_brain(slow.url), switch=switch)
    core = Core(router, SimpleNamespace(pending=lambda: []), Meter(tmp_path / "m.json", 10), switch)
    sent = []
    core.emit = sent.append

    async def scenario():
        first = asyncio.create_task(core.ask("tell me a long story", "public", 1))
        for _ in range(200):
            await asyncio.sleep(0.02)
            if any(m["type"] == "sentence" for m in sent):
                break
        fast = ollama_factory(["Short answer."], delay=0)
        router.shelf.brains["local"] = local_brain(fast.url)  # the next call goes to a quick brain
        await core.ask("actually, just the gist", "public", 2)
        await first

    asyncio.run(scenario())
    dones = {m["id"]: m for m in sent if m["type"] == "done"}
    assert dones[1]["result"] == "cancelled" and dones[2]["result"] == "completed"
    assert slow.hung_up.wait(3) and not slow.finished.is_set()
    assert dones[1]["stop_seconds"] < 1.0  # inside the brain's 5 s silence: the connection was closed
    assert not switch.stopped  # a cancel isn't a stand-down: tools stay available
    assert [m["text"] for m in sent if m["type"] == "sentence" and m["id"] == 2] == ["Short answer."]
    assert sent.index(dones[1]) < sent.index([m for m in sent if m["type"] == "stream" and m["id"] == 2][0])
    assert "cancelled before the end" in core.history[1][1]["content"]


# ---------------------------------------------------------------- a cancelled cloud reply still costs


class FakeEvents:
    """Stands in for the anthropic SDK's Stream: events arrive slowly until close()."""

    def __init__(self, n_text=500, delay=0.01):
        self.n_text, self.delay, self.closed = n_text, delay, False

    def close(self):
        self.closed = True

    def __iter__(self):
        usage = SimpleNamespace(input_tokens=1200, cache_creation_input_tokens=0, cache_read_input_tokens=0,
                                output_tokens=1)
        yield SimpleNamespace(type="message_start", message=SimpleNamespace(model="claude-opus-5-5",
                                                                            id="msg_123", usage=usage))
        for _ in range(20):
            yield SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="thinking_delta",
                                                                                    thinking="hmm " * 5))
            time.sleep(self.delay)
        for i in range(self.n_text):
            if self.closed:
                raise ConnectionError("closed")
            yield SimpleNamespace(type="content_block_delta",
                                  delta=SimpleNamespace(type="text_delta", text=f"Sentence {i}. "))
            time.sleep(self.delay)
        yield SimpleNamespace(type="message_delta", delta=SimpleNamespace(stop_reason="end_turn"),
                              usage=SimpleNamespace(output_tokens=9999))
        yield SimpleNamespace(type="message_stop")


def test_a_cancelled_cloud_reply_is_still_billed_conservatively(tmp_path, monkeypatch):
    import anthropic
    events = FakeEvents()

    class FakeClient:
        def __init__(self, **kw):
            self.messages = SimpleNamespace(create=lambda **k: events)

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    smart = Brain(name="cloud_smart", provider="anthropic", model="claude-opus-5-5",
                  allowed_tags=frozenset({"public"}), tools_allowed=True, price_in=4.0, price_out=20.0,
                  key_name="anthropic")
    router, _, meter = router_for(tmp_path, smart)
    router.streamer = lambda brain, msgs, **kw: stream(brain, msgs, secret_getter=lambda k: "k" * 40, **kw)
    handle = StreamHandle()
    seen = []

    def on_event(e):
        if e["kind"] == "sentence":
            seen.append(e)
            if len(seen) == 5:
                threading.Thread(target=handle.cancel, args=("stopped",)).start()

    ans = router.ask_stream("explain tides", "public", on_event=on_event, handle=handle)
    r = ans.receipt
    assert ans.ended == "stopped" and events.closed
    assert r.tokens_in == 1200 and r.estimated
    chars = 20 * len("hmm " * 5) + sum(len(f"Sentence {i}. ") for i in range(6))
    assert r.tokens_out >= chars // 2  # never fewer than half the characters it sent
    assert r.cost_eur > 0 and meter.spent() == pytest.approx(r.cost_eur)  # on the meter: the cap still counts it
    assert any("conservative count" in n for n in ans.notes)
    (line,) = brain_lines(tmp_path)
    assert line["result"] == "stopped" and line["estimated"] is True and line["cost_eur"] > 0


def test_a_completed_cloud_reply_uses_the_real_counts(tmp_path, monkeypatch):
    import anthropic
    events = FakeEvents(n_text=3, delay=0)
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: SimpleNamespace(
        messages=SimpleNamespace(create=lambda **k: events)))
    smart = Brain(name="cloud_smart", provider="anthropic", model="claude-opus-5-5",
                  allowed_tags=frozenset({"public"}), tools_allowed=True, price_in=4.0, price_out=20.0,
                  key_name="anthropic")
    r = stream(smart, [{"role": "user", "content": "q"}], on_text=lambda t: None, secret_getter=lambda k: "k" * 40)
    assert r.ended == "completed" and not r.estimated and r.tokens_out == 9999 and r.model == "claude-opus-5-5"


# ---------------------------------------------------------------- the audit log: counts, never content


def test_audit_lines_for_streamed_calls_hold_no_content(tmp_path, ollama_factory):
    fake = ollama_factory([f"The code word is {SECRET}. ", "I've sent the email. ", "Bye."], delay=0)
    router, _, _ = router_for(tmp_path, local_brain(fake.url))
    router.ask_stream(f"what is {SECRET}?", "personal")
    text = audit_text(tmp_path)
    assert SECRET not in text and "email" not in text and "Bye" not in text
    (line,) = brain_lines(tmp_path)
    assert line["result"] == "completed" and line["streamed"] is True
    assert line["sentences"] == 3 and line["flagged"] == 1 and line["model"] == "gemma4:e2b"
    assert set(line) >= {"tokens_in", "tokens_out", "cost_eur", "first_sentence_s", "stop_s"}


# ---------------------------------------------------------------- privacy happens before the stream


def test_law_8_refusal_comes_before_any_stream(tmp_path):
    cloud = Brain(name="cloud_fast", provider="anthropic", model="claude-haiku-5-5",
                  allowed_tags=frozenset({"public"}), tools_allowed=True, price_in=0.1, price_out=0.5)
    local = local_brain("http://127.0.0.1:9")
    shelf = Shelf(brains={"local": local, "cloud_fast": cloud}, boot_brain="local",
                  personal_allowed_cloud=frozenset(), usd_to_eur=0.86)
    called = []
    router = Router(shelf, {n: LiveStatus(ok=True) for n in shelf.brains}, Meter(tmp_path / "m.json", 10),
                    streamer=lambda *a, **k: called.append(1))
    events = []
    ans = router.ask_stream("use the fast brain: my contract", "work", on_event=events.append)
    assert ans.receipt is None and "law 8" in ans.refusal and events == [] and called == []


# ---------------------------------------------------------------- drafts and the voice margin


def test_drafts_come_before_their_checked_sentence_and_are_never_spoken(tmp_path, ollama_factory):
    fake = ollama_factory(["Hello ", "there. ", "Bye."], delay=0.05)
    router, _, _ = router_for(tmp_path, local_brain(fake.url))
    events = []
    ans = router.ask_stream("hi", "public", on_event=events.append)
    kinds = [e["kind"] for e in events]
    # "Hello there." is only certain once the next word starts, so it is released with "Bye."
    assert kinds == ["start", "draft", "draft", "draft", "sentence", "sentence"]
    assert all("speak" not in e for e in events if e["kind"] == "draft")  # a voice can't take a draft
    assert "".join(e["text"] for e in events if e["kind"] == "draft") == ans.receipt.text
    assert ans.words == 3 and ans.words_per_second and ans.words_per_second > 0
