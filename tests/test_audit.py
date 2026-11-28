"""Audit log tests (law 12): one append-only file per day, every decision, no content, no secrets."""

import datetime
import json
import threading

import pytest
import yaml

from core.audit import AuditLog, summarise
from core.brains import LiveStatus, Receipt, load_shelf
from core.config import REPO_DIR
from core.gate import Gate, Plan, Spec, Tier, ToolResult
from core.killswitch import KillSwitch
from core.meter import Meter
from core.router import Router

TZ = datetime.timezone(datetime.timedelta(hours=1))


class Clock:
    def __init__(self, when):
        self.when = when

    def __call__(self):
        return self.when


def all_lines(folder):
    return [json.loads(line) for p in sorted(folder.glob("*.jsonl")) for line in p.read_text().splitlines()]


# ---------------------------------------------------------------- files and the chain


def test_one_file_per_day_appended(tmp_path):
    clock = Clock(datetime.datetime(2026, 11, 28, 23, 59, tzinfo=TZ))
    log = AuditLog(tmp_path, clock=clock)
    log.write("note", n=1)
    log.write("note", n=2)
    clock.when = datetime.datetime(2026, 11, 29, 0, 1, tzinfo=TZ)
    log.write("note", n=3)
    assert sorted(p.name for p in tmp_path.glob("*.jsonl")) == ["2026-11-28.jsonl", "2026-11-29.jsonl"]
    assert [r["n"] for r in log.read_day(datetime.date(2026, 11, 28))] == [1, 2]
    assert log.verify_day(datetime.date(2026, 11, 28))[0] and log.verify_day(datetime.date(2026, 11, 29))[0]


def test_a_second_writer_carries_on_the_chain(tmp_path):
    AuditLog(tmp_path).write("note", n=1)
    AuditLog(tmp_path).write("note", n=2)
    assert AuditLog(tmp_path).verify_day(datetime.date.today()) == (True, "2 lines ok")


@pytest.mark.parametrize("tamper", ["edit", "delete", "insert"])
def test_tampering_breaks_the_chain(tmp_path, tamper):
    log = AuditLog(tmp_path)
    for n in range(4):
        log.write("tool", n=n, decision="denied")
    path = log.path_for(datetime.date.today())
    lines = path.read_text().splitlines()
    if tamper == "edit":
        lines[1] = lines[1].replace("denied", "approved")
    elif tamper == "delete":
        del lines[2]
    else:
        lines.insert(1, lines[0])
    path.write_text("\n".join(lines) + "\n")
    ok, msg = log.verify_day(datetime.date.today())
    assert not ok and "line" in msg


def test_torn_last_line_from_a_crash_is_tolerated(tmp_path):
    log = AuditLog(tmp_path)
    log.write("note", n=1)
    path = log.path_for(datetime.date.today())
    with open(path, "a") as fh:
        fh.write('{"time": "2026')
    log.write("note", n=2)  # starts a fresh line and chains from the last good one
    ok, msg = log.verify_day(datetime.date.today())
    assert ok and msg == "2 lines ok; torn line(s) 2 from a crash while writing"
    assert [r["n"] for r in log.read_day(datetime.date.today())] == [1, 2]


def test_concurrent_writers_keep_a_valid_chain(tmp_path):
    log = AuditLog(tmp_path)
    threads = [threading.Thread(target=lambda: [log.write("note") for _ in range(25)]) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert log.verify_day(datetime.date.today()) == (True, "200 lines ok")


def test_probe_does_not_touch_the_day_log(tmp_path):
    log = AuditLog(tmp_path / "audit")
    log.probe()
    assert list((tmp_path / "audit").iterdir()) == []


# ---------------------------------------------------------------- summaries


def test_summaries_hide_secrets_and_personal_data():
    s = summarise({"to": "ann.smith@example.com", "password": "hunter2", "api_key": "abc",
                   "note": "key sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAA", "phone": "+353 87 123 4567"}, "public")
    assert "ann.smith" not in s and "a***@example.com" in s
    assert "hunter2" not in s and "password=[secret]" in s and "api_key=[secret]" in s
    assert "sk-ant" not in s and "[secret]" in s
    assert "123 4567" not in s and "[number]" in s


def test_personal_summaries_are_short():
    s = summarise({"body": "Dear Ann, about the diagnosis we discussed on Monday, the results are"}, "personal")
    assert "results" not in s and "chars" in s


def test_work_summaries_carry_no_content():
    s = summarise({"client": "Acme Holdings", "body": "Merger terms", "pages": 37, "ids": [1, 2]}, "work")
    assert "Acme" not in s and "Merger" not in s and "37" not in s
    assert s == "client=<13 chars>, body=<12 chars>, pages=<value>, ids=<2 items>"


# ---------------------------------------------------------------- every gate decision is one line


def test_every_decision_is_logged(tmp_path):
    audit = AuditLog(tmp_path)
    table = {"notes.read": Spec(Tier.READ), "email.send": Spec(Tier.ACT), "payments.send": Spec(Tier.NEVER)}
    gate = Gate(audit, switch=KillSwitch(releaser=lambda skip=frozenset(): 0), table=table)
    gate.register("notes.read", lambda **kw: "x")
    gate.register("email.send", lambda **kw: ToolResult(receipt="id-1"),
                  describe=lambda a: Plan("Send an email", a["to"], "body"))
    gate.register("payments.send", lambda **kw: None)

    gate.call("notes.read", {})
    a = gate.call("email.send", {"to": "ann@example.com"})
    gate.approve(a.approval.id)
    b = gate.call("email.send", {"to": "bob@example.com"})
    gate.deny(b.approval.id)
    gate.call("payments.send", {"amount": 5})

    lines = all_lines(tmp_path)
    assert [r["decision"] for r in lines] == ["ran", "asked", "approved", "asked", "denied", "refused"]
    for r in lines:
        assert {"time", "tool", "tier", "tag", "decision", "input", "result", "receipt"} <= set(r)
    assert lines[2]["receipt"] == "id-1" and lines[2]["approval"] == lines[1]["approval"]
    raw = "".join(p.read_text() for p in tmp_path.glob("*.jsonl"))
    assert "ann@example.com" not in raw and "bob@example.com" not in raw


def test_tools_dont_run_when_the_audit_log_is_broken(tmp_path):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("")
    ran = []
    gate = Gate(AuditLog(blocker), switch=KillSwitch(releaser=lambda skip=frozenset(): 0),
                table={"notes.read": Spec(Tier.READ), "email.send": Spec(Tier.ACT)})
    gate.register("notes.read", lambda **kw: ran.append(1))
    gate.register("email.send", lambda **kw: ran.append(2), describe=lambda a: Plan("Send", "x", "y"))
    assert gate.call("notes.read", {}).decision == "refused"
    out = gate.call("email.send", {})
    assert out.decision == "refused" and "law 12" in out.message and gate.pending() == []
    assert ran == []


# ---------------------------------------------------------------- brain calls


def test_brain_calls_are_logged_without_content(tmp_path):
    cfg = yaml.safe_load((REPO_DIR / "config.example.yaml").read_text(encoding="utf-8"))
    shelf = load_shelf(cfg)
    audit = AuditLog(tmp_path)

    def sender(brain, messages, **kw):
        return Receipt("Your diary says you were sad.", brain.name, "qwen3.5:9b-actual", 42, 7, 0, 0, 1.25,
                       reply_id="ollama:2026-11-28T10:00:00Z")

    router = Router(shelf, {n: LiveStatus(ok=True) for n in shelf.brains}, Meter(tmp_path / "m.json", 10),
                    sender=sender, audit=audit)
    router.ask("Summarise my diary entry about feeling sad", "personal")
    router.ask("use the smart brain: summarise my diary", "work")  # refused: work stays local

    ok, refused = all_lines(tmp_path)
    assert ok["kind"] == "brain" and ok["brain"] == "local" and ok["model"] == "qwen3.5:9b-actual"
    assert (ok["tag"], ok["tokens_in"], ok["tokens_out"], ok["seconds"]) == ("personal", 42, 7, 1.25)
    assert ok["cost_eur"] == 0 and ok["result"] == "ok" and ok["receipt"] == "ollama:2026-11-28T10:00:00Z"
    assert refused["result"] == "refused" and refused["tag"] == "work"
    raw = "".join(p.read_text() for p in tmp_path.glob("*.jsonl"))
    assert "diary" not in raw and "sad" not in raw
