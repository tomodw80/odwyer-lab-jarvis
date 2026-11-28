"""Core process tests: the websocket door, the message handling, the self-test ACT tool and
stand-down from every direction. No brains are called: the router is faked."""

import asyncio
import json
import threading
import time

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from core import selftest
from core.audit import AuditLog
from core.brains import Receipt
from core.gate import Gate
from core.killswitch import KillSwitch
from core.meter import Meter
from core.router import Answer
from core.server import HOST, Core, Server

TOKEN = "s" * 43


class FakeRouter:
    def __init__(self, switch=None, delay=0.0):
        self.calls = []
        self.switch = switch
        self.delay = delay

    def ask(self, text, tag, explicit=None, history=None):
        self.calls.append((text, tag, list(history or [])))
        if tag == "work" and "fast" in text:
            return Answer(None, "Refused: work content never leaves this machine (law 8).")
        if self.delay:
            try:
                self.switch.run(time.sleep, self.delay, name="brain-fake", allow_when_stopped=True)
            except Exception:  # noqa: BLE001
                return Answer(None, "Stopped: you told me to stand down.")
        return Answer(Receipt(text=f"reply to {text}", brain="local", model="qwen3.5:9b-from-reply",
                              tokens_in=3, tokens_out=2, cost_usd=0, cost_eur=0, seconds=0.1), None, [])


@pytest.fixture
def parts(tmp_path):
    switch = KillSwitch(releaser=lambda skip=frozenset(): 0)
    audit = AuditLog(tmp_path / "audit")
    gate = Gate(audit, switch=switch)
    selftest.register(gate, tmp_path / "selftest", switch)
    meter = Meter(tmp_path / "meter.json", 10)
    router = FakeRouter(switch)
    core = Core(router, gate, meter, switch, audit=audit)
    sent = []
    core.emit = sent.append
    return core, sent, tmp_path


def of(sent, kind):
    return [m for m in sent if m.get("type") == kind]


# ---------------------------------------------------------------- Core


def test_answer_carries_model_id_from_the_receipt(parts):
    core, sent, _ = parts
    asyncio.run(core.handle({"type": "ask", "id": 1, "text": "hello", "tag": "personal"}))
    (ans,) = of(sent, "answer")
    assert ans["model"] == "qwen3.5:9b-from-reply" and ans["brain"] == "local" and ans["id"] == 1
    assert of(sent, "meter")[-1]["spent"] == 0
    assert of(sent, "status")[-1]["state"] == "idle"


def test_history_never_carries_a_more_private_tag(parts):
    core, _, _ = parts
    asyncio.run(core.ask("my secret", "personal", 1))
    asyncio.run(core.ask("public question", "public", 2))
    assert core.router.calls[1][2] == []  # the personal exchange stayed out of the public request
    asyncio.run(core.ask("work thing", "work", 3))
    contents = [m["content"] for m in core.router.calls[2][2]]
    assert "my secret" in contents and "public question" in contents


def test_refusal_is_passed_on_and_not_remembered(parts):
    core, sent, _ = parts
    asyncio.run(core.ask("use the fast brain: summarise this", "work", 7))
    (ref,) = of(sent, "refusal")
    assert "never leaves" in ref["text"] and core.history == []


def test_bad_tag_is_refused(parts):
    core, sent, _ = parts
    asyncio.run(core.ask("hi", "secret", 1))
    assert of(sent, "error") and core.router.calls == []


def test_typed_stand_down_reaching_the_core_never_goes_to_a_brain(parts):
    core, sent, _ = parts
    asyncio.run(core.ask("Jarvis, stand down", "personal", 1))
    assert core.router.calls == [] and core.switch.stopped and of(sent, "stood_down")


def test_selftest_approved_writes_a_note_with_a_receipt(parts):
    core, sent, tmp = parts
    asyncio.run(core.handle({"type": "selftest", "tag": "personal"}))
    (card,) = of(sent, "approval")
    assert card["tier"] == "ACT" and card["action"] and card["target"] and card["data"]
    assert of(sent, "status")[-1]["state"] == "waiting"
    asyncio.run(core.handle({"type": "approve", "id": card["id"]}))
    (res,) = of(sent, "tool_result")
    assert res["confirmed"] and "sha256" in res["receipt"]
    assert len(list((tmp / "selftest").glob("note-*.txt"))) == 1


def test_selftest_denied_writes_nothing(parts):
    core, sent, tmp = parts
    asyncio.run(core.handle({"type": "selftest"}))
    card = of(sent, "approval")[0]
    asyncio.run(core.handle({"type": "deny", "id": card["id"]}))
    res = of(sent, "tool_result")[0]
    assert res["decision"] == "denied" and not res["confirmed"]
    assert not (tmp / "selftest").exists()
    # a denied id can't be approved afterwards
    asyncio.run(core.handle({"type": "approve", "id": card["id"]}))
    assert of(sent, "tool_result")[-1]["decision"] == "refused"


def test_stand_down_mid_tool_cancels_and_writes_nothing(parts):
    core, sent, tmp = parts

    async def scenario():
        await core.selftest(slow=True, tag="personal")
        card = of(sent, "approval")[0]
        task = asyncio.create_task(core.decide(card["id"], True))
        for _ in range(100):
            await asyncio.sleep(0.02)
            if core.switch.running():
                break
        assert core.state() == "acting"
        core.stand_down("tray")
        await asyncio.wait_for(task, 2)

    asyncio.run(scenario())
    res = of(sent, "tool_result")[0]
    assert not res["confirmed"] and "stand down" in res["message"]
    assert of(sent, "stood_down")
    assert not list(tmp.glob("selftest/*.txt"))  # cancelled before it wrote anything


def test_stand_down_mid_answer_drops_it(parts):
    core, sent, _ = parts
    core.router.delay = 5

    async def scenario():
        task = asyncio.create_task(core.ask("long essay", "personal", 1))
        for _ in range(100):
            await asyncio.sleep(0.02)
            if core.switch.running():
                break
        assert core.state() == "thinking"
        started = time.perf_counter()
        core.stand_down("typed")
        await asyncio.wait_for(task, 2)
        return time.perf_counter() - started

    took = asyncio.run(scenario())
    assert took < 1.0
    assert of(sent, "refusal") and not of(sent, "answer")


def test_pending_card_is_cleared_by_stand_down(parts):
    core, sent, _ = parts
    asyncio.run(core.selftest(False, "personal"))
    card = of(sent, "approval")[0]
    core.stand_down("tray")
    assert of(sent, "approvals_cleared") and core.gate.pending() == []
    asyncio.run(core.decide(card["id"], True))
    assert not of(sent, "tool_result")[-1]["confirmed"]


def test_hotkey_stand_down_from_another_thread_reaches_the_window(parts):
    core, sent, _ = parts
    t = threading.Thread(target=core.switch.stand_down, kwargs={"reason": "Ctrl+Alt+Esc pressed",
                                                                "source": "hotkey"})
    t.start()
    t.join(2)
    (msg,) = of(sent, "stood_down")
    assert "Ctrl+Alt+Esc" in msg["reason"]


def test_resume_lets_tools_run_again(parts):
    core, sent, _ = parts
    core.stand_down("tray")
    asyncio.run(core.selftest(False, "personal"))
    assert of(sent, "tool_result")[-1]["decision"] == "refused"
    asyncio.run(core.handle({"type": "resume"}))
    assert not core.switch.stopped and of(sent, "resumed")
    asyncio.run(core.selftest(False, "personal"))
    assert of(sent, "approval")


def test_a_bad_message_never_takes_the_core_down(parts):
    core, sent, _ = parts
    asyncio.run(core.handle({"type": "launch_missiles"}))
    assert of(sent, "error")


# ---------------------------------------------------------------- Server (real websocket)


def run_server(core, scenario):
    async def main():
        server = Server(core, TOKEN)
        port = await server.start()
        try:
            return await scenario(server, f"ws://{HOST}:{port}")
        finally:
            await server.close()

    return asyncio.run(main())


async def recv_until(ws, kind, limit=20):
    for _ in range(limit):
        msg = json.loads(await asyncio.wait_for(ws.recv(), 3))
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"no {kind} message")


def test_server_binds_loopback_only(parts):
    core, _, _ = parts

    async def scenario(server, url):
        return server.addresses

    addrs = run_server(core, scenario)
    assert addrs and all(a[0] == "127.0.0.1" for a in addrs)


def test_wrong_token_is_turned_away(parts):
    core, _, _ = parts

    async def scenario(server, url):
        async with connect(url) as ws:
            await ws.send(json.dumps({"type": "hello", "token": "x" * 43}))
            with pytest.raises(ConnectionClosed) as info:
                await ws.recv()
            return info.value.rcvd.code

    assert run_server(core, scenario) == 1008


def test_browser_origin_is_turned_away(parts):
    core, _, _ = parts

    async def scenario(server, url):
        with pytest.raises(InvalidStatus) as info:
            async with connect(url, origin="http://evil.example"):
                pass
        return info.value.response.status_code

    assert run_server(core, scenario) == 403


def test_right_token_gets_ready_and_answers(parts):
    core, _, _ = parts

    async def scenario(server, url):
        async with connect(url) as ws:
            await ws.send(json.dumps({"type": "hello", "token": TOKEN}))
            ready = await recv_until(ws, "ready")
            await ws.send(json.dumps({"type": "ask", "id": 5, "text": "hi", "tag": "public"}))
            answer = await recv_until(ws, "answer")
            return ready, answer

    ready, answer = run_server(core, scenario)
    assert "hotkey" in ready and answer["id"] == 5 and answer["model"] == "qwen3.5:9b-from-reply"


def test_stand_down_over_the_socket_is_confirmed(parts):
    core, _, _ = parts

    async def scenario(server, url):
        async with connect(url) as ws:
            await ws.send(json.dumps({"type": "hello", "token": TOKEN}))
            await recv_until(ws, "ready")
            await ws.send(json.dumps({"type": "stand_down", "source": "tray"}))
            return await recv_until(ws, "stood_down")

    assert "tray" in run_server(core, scenario)["reason"] and core.switch.stopped


def test_second_window_is_refused(parts):
    core, _, _ = parts

    async def scenario(server, url):
        async with connect(url) as first:
            await first.send(json.dumps({"type": "hello", "token": TOKEN}))
            await recv_until(first, "ready")
            async with connect(url) as second:
                with pytest.raises(ConnectionClosed) as info:  # turned away before it can say hello
                    await second.recv()
                return info.value.rcvd.code

    assert run_server(core, scenario) == 1013


def test_lost_window_stands_down(parts):
    core, _, _ = parts

    async def scenario(server, url):
        async with connect(url) as ws:
            await ws.send(json.dumps({"type": "hello", "token": TOKEN}))
            await recv_until(ws, "ready")
        for _ in range(50):
            await asyncio.sleep(0.02)
            if core.switch.stopped:
                break

    run_server(core, scenario)
    assert core.switch.stopped


# ---------------------------------------------------------------- warming the local brain


def test_status_says_warming_while_the_local_brain_loads(parts):
    core, sent, _ = parts
    loaded = threading.Event()

    def warm():
        loaded.wait(2)
        return [{"brain": "local", "model": "qwen3.5:9b", "seconds": 41.0}]

    core.warm_job = warm

    async def scenario():
        task = asyncio.create_task(core.warm_up())
        await asyncio.sleep(0.05)
        assert core.state() == "warming"
        assert of(sent, "status")[-1]["state"] == "warming"
        loaded.set()
        await asyncio.wait_for(task, 2)

    asyncio.run(scenario())
    assert core.state() == "idle" and of(sent, "status")[-1]["state"] == "idle"
    (msg,) = of(sent, "warmed")
    assert msg["ok"] and msg["loaded"][0]["model"] == "qwen3.5:9b"


def test_failed_warm_up_is_reported_not_hidden(parts):
    core, sent, _ = parts

    def warm():
        raise RuntimeError("Ollama isn't answering")

    core.warm_job = warm
    asyncio.run(core.warm_up())
    (msg,) = of(sent, "warmed")
    assert not msg["ok"] and "Ollama" in msg["error"] and core.state() == "idle"


def test_release_runs_on_the_way_out(parts):
    core, _, _ = parts
    released = []
    core.release_job = lambda: released.append(True) or ["qwen3.5:9b"]
    asyncio.run(core.release())
    assert released == [True]


# ---------------------------------------------------------------- action-claim warning (law 1)


def test_false_claim_warning_reaches_the_app_and_the_history(parts):
    core, sent, _ = parts
    claim = "I've set a timer for thirty minutes."
    core.router.ask = lambda text, tag, explicit=None, history=None: Answer(
        Receipt(text=claim, brain="local", model="gemma4:12b", tokens_in=3, tokens_out=8,
                cost_usd=0, cost_eur=0, seconds=0.1),
        None, [], text, warning="No action was taken: no tool ran.")
    asyncio.run(core.handle({"type": "ask", "id": 7, "text": "Remind me in half an hour", "tag": "personal"}))
    (ans,) = of(sent, "answer")
    assert ans["text"] == claim and ans["warning"] == "No action was taken: no tool ran."
    # The brain's next turn sees that nothing happened, so it can't build on its own false claim.
    remembered = core.history_for("personal")[-1]["content"]
    assert remembered.startswith(claim) and "No action was taken: no tool ran." in remembered


def test_plain_answer_has_no_warning(parts):
    core, sent, _ = parts
    asyncio.run(core.handle({"type": "ask", "id": 1, "text": "hello", "tag": "personal"}))
    (ans,) = of(sent, "answer")
    assert ans["warning"] is None
