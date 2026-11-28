"""The gate: every tool call goes through here, and its tier is set in code (law 5).

    READ   runs straight away
    DRAFT  runs straight away (nothing leaves the machine)
    ACT    asks Tom first, saying exactly what will happen, to what, using which data.
           His yes covers that one action, with exactly those inputs, and only for 60 seconds.
    NEVER  refused in one line: payments, deleting files permanently, security settings, passwords

A tool's tier comes from TIER_TABLE below and nowhere else. Nothing a brain says and nothing
inside a tool's input or a piece of data can change it. To change a tier, edit this file.

Tools that read the outside world (email, web, files, documents, OCR, screen) have a source in
the table. Their results go through the injection guard (core/guard.py). If the guard finds text
aimed at Jarvis, the content is withheld from the brain, Tom is told what was found and where,
and every tool is on hold until Tom clears it.

Every call, whatever happens, is one line in the audit log (law 12). If that line can't be
written, the call doesn't run.
"""

from __future__ import annotations

import copy
import enum
import re
import secrets
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable

from core import guard
from core.audit import AuditError, AuditLog, scrub, summarise
from core.brains import TAGS
from core.killswitch import SWITCH, KillSwitch, StoodDown

APPROVAL_SECONDS = 60


class Tier(enum.Enum):
    READ = "READ"
    DRAFT = "DRAFT"
    ACT = "ACT"
    NEVER = "NEVER"


@dataclass(frozen=True)
class Spec:
    tier: Tier
    source: str | None = None  # set for tools that read outside content: email, web, file, ...

    def __post_init__(self):
        if not isinstance(self.tier, Tier):
            raise GateError(f"tier must be a Tier, got {self.tier!r}")
        if self.source is not None and self.source not in guard.SOURCES:
            raise GateError(f"source must be one of {', '.join(guard.SOURCES)}")


class GateError(Exception):
    """A tool or the tier table is set up wrongly. Raised at startup, never at call time."""


class ToolFailed(Exception):
    """A tool's own refusal or failure, with a message safe to show Tom. It never reaches the
    audit log (that gets the class name only), and it must never hold work content."""


# ---------------------------------------------------------------- THE TIER TABLE
# Names are "<skill>.<tool>". A tool not listed here can't be registered and never runs.
# Skills (MCP servers) don't get to say their own tier: this table does.
TIER_TABLE: MappingProxyType = MappingProxyType({
    # A harmless ACT tool for testing the confirmation card end to end (core/selftest.py).
    "selftest.write_note": Spec(Tier.ACT),
    # Memory (core/memory.py). Recall reads Tom's own notes; it scans and wraps them itself,
    # one chunk at a time, so a note line that reads like orders is held back, not the whole note.
    "memory.recall": Spec(Tier.READ),
    "memory.find": Spec(Tier.READ),
    "memory.remember": Spec(Tier.DRAFT),  # a note in data_dir: nothing leaves the machine
    "memory.forget": Spec(Tier.ACT),  # Recycle Bin; work notes deleted permanently (law 10)
    # Tom clicked a star: open that note on this machine in his .md app. Takes an id, never a path.
    "galaxy.open_note": Spec(Tier.DRAFT),
    # Skills add their tools here as they are built, e.g.
    # "email.read":   Spec(Tier.READ, source="email"),
    # "email.draft":  Spec(Tier.DRAFT),
    # "email.send":   Spec(Tier.ACT),
})

# Law 5 NEVER list. A tool whose name contains all the words of any rule is NEVER, whatever
# the table says; a table entry that disagrees stops Jarvis at startup.
NEVER_RULES: tuple[tuple[frozenset, str], ...] = tuple(
    (frozenset(words.split()), why)
    for words, why in (
        ("pay", "payments"), ("pays", "payments"), ("payment", "payments"), ("payments", "payments"),
        ("purchase", "payments"), ("checkout", "payments"), ("buy", "payments"), ("bank", "payments"),
        ("money", "payments"), ("wire transfer", "payments"), ("credit card", "payments"),
        ("delete permanent", "deleting files permanently"),
        ("delete permanently", "deleting files permanently"),
        ("purge", "deleting files permanently"), ("shred", "deleting files permanently"),
        ("wipe", "deleting files permanently"), ("empty recycle", "deleting files permanently"),
        ("empty trash", "deleting files permanently"),
        ("security", "changing security settings"), ("firewall", "changing security settings"),
        ("defender", "changing security settings"), ("antivirus", "changing security settings"),
        ("uac", "changing security settings"), ("bitlocker", "changing security settings"),
        ("registry", "changing security settings"), ("set permissions", "changing security settings"),
        ("change permissions", "changing security settings"),
        ("password", "entering passwords"), ("passwords", "entering passwords"),
        ("passkey", "entering passwords"), ("credential", "entering passwords"),
        ("credentials", "entering passwords"), ("pin code", "entering passwords"),
        ("otp", "entering passwords"), ("2fa", "entering passwords"),
    )
)


def _words(name: str) -> set[str]:
    return set(re.split(r"[^a-z0-9]+", name.lower())) - {""}


def never_reason(name: str) -> str | None:
    words = _words(name)
    for rule, why in NEVER_RULES:
        if rule <= words:
            return why
    return None


# ---------------------------------------------------------------- what a tool gives back


@dataclass(frozen=True)
class Plan:
    """What Tom sees before an ACT tool runs."""

    action: str  # "Send an email"
    target: str  # "ann@example.com"
    data: str  # "subject 'Lunch', body 240 chars, no attachments"


@dataclass
class ToolResult:
    data: Any = None
    receipt: str | None = None  # proof it happened: a message id, a file path and hash ... (law 1)
    summary: str | None = None  # short, safe line for the audit log; defaults to a size summary


@dataclass(frozen=True)
class Tool:
    name: str
    spec: Spec
    fn: Callable[..., Any]
    describe: Callable[[dict], Plan] | None = None
    summarise_input: Callable[[dict, str], str] | None = None

    @property
    def tier(self) -> Tier:
        return self.spec.tier


@dataclass
class Approval:
    id: str
    tool: str
    plan: Plan
    args: dict
    tag: str
    caller: str | None
    asked_at: float
    expires_at: float

    def prompt(self) -> str:
        return (
            f"Jarvis wants to: {self.plan.action}\n"
            f"  To:    {self.plan.target}\n"
            f"  Using: {self.plan.data}\n"
            f"Say yes within {APPROVAL_SECONDS} s to approve this one action (approval {self.id})."
        )


@dataclass
class Outcome:
    decision: str  # ran | asked | approved | denied | refused
    tool: str
    tier: str | None
    message: str  # for Tom (and the brain)
    data: Any = None  # what the brain gets; external content arrives wrapped as data
    receipt: str | None = None
    approval: Approval | None = None
    findings: list = field(default_factory=list)
    error: str | None = None

    @property
    def confirmed(self) -> bool:
        """True only when the tool ran and handed back proof. Jarvis may then say it happened."""
        return self.decision in ("ran", "approved") and self.error is None and self.receipt is not None


# ---------------------------------------------------------------- the gate


class Gate:
    def __init__(self, audit: AuditLog, switch: KillSwitch = SWITCH, table=TIER_TABLE,
                 clock=time.monotonic, approval_seconds: float = APPROVAL_SECONDS):
        checked = {}
        for name, spec in dict(table).items():
            if not isinstance(spec, Spec):
                raise GateError(f"{name}: tier table entries must be Spec(...)")
            why = never_reason(name)
            if why and spec.tier is not Tier.NEVER:
                raise GateError(f"{name} looks like {why}, which is NEVER tier (law 5). "
                                f"The table says {spec.tier.value}.")
            checked[name] = spec
        self._table = MappingProxyType(checked)
        self._tools: dict[str, Tool] = {}
        self._pending: dict[str, Approval] = {}
        self._hold: list[str] = []
        self.audit = audit
        self.switch = switch
        self.clock = clock
        self.approval_seconds = approval_seconds
        switch.on_stand_down(self._drop_pending)

    # -- setup -----------------------------------------------------------

    @property
    def table(self) -> MappingProxyType:
        return self._table

    def tier_of(self, name: str) -> Tier | None:
        if never_reason(name):
            return Tier.NEVER
        spec = self._table.get(name)
        return spec.tier if spec else None

    def register(self, name: str, fn: Callable, *, describe: Callable[[dict], Plan] | None = None,
                 summarise_input: Callable[[dict, str], str] | None = None) -> Tool:
        """Attach the code for a tool that's in the tier table. No tier argument, on purpose."""
        if name in self._tools:
            raise GateError(f"{name} is already registered.")
        spec = self._table.get(name)
        if spec is None:
            if never_reason(name):
                spec = Spec(Tier.NEVER)
            else:
                raise GateError(f"{name} isn't in the tier table in core/gate.py, so it can't be registered.")
        if spec.tier is Tier.ACT and describe is None:
            raise GateError(f"{name} is ACT tier, so it needs describe() to tell Tom what it will do.")
        tool = Tool(name, spec, fn, describe, summarise_input)
        self._tools[name] = tool
        return tool

    @property
    def tools(self) -> MappingProxyType:
        return MappingProxyType(self._tools)

    # -- hold (injection guard) ------------------------------------------

    @property
    def on_hold(self) -> bool:
        return bool(self._hold)

    def clear_hold(self) -> None:
        """Tom has seen the injection report and says carry on."""
        self._hold.clear()
        self._log_safe("hold", action="cleared")

    # -- calls -----------------------------------------------------------

    def call(self, name: str, args: dict | None = None, *, tag: str = "personal", caller=None) -> Outcome:
        """A brain (or Tom) wants a tool. caller is the Brain asking, if any (law 7)."""
        if tag not in TAGS:
            raise ValueError(f"privacy tag must be one of {', '.join(TAGS)}, got {tag!r}")
        args = copy.deepcopy(dict(args or {}))
        caller_name = getattr(caller, "name", None)
        tier = self.tier_of(name)
        tool = self._tools.get(name)
        tier_s = tier.value if tier else None
        in_summary = self._summarise_input(tool, args, tag)

        def refuse(msg: str, result: str) -> Outcome:
            return self._logged(Outcome("refused", name, tier_s, msg), tag, in_summary, result, caller_name)

        if tier is Tier.NEVER:
            why = never_reason(name) or "NEVER tier"
            return refuse(f"I won't do that: {name} is {why}, which I never do (law 5).", "never tier")
        if self.switch.stopped:
            return refuse("I'm stood down. Say \"resume\" when you want me to carry on.", "stood down")
        if tier is None or tool is None:
            return refuse(f"I can't: {name} isn't a tool I have.", "unknown tool")
        if caller is not None and (getattr(caller, "talk_only", False) or not getattr(caller, "tools_allowed", False)):
            return refuse(f"{caller_name} is talk-only and can't use tools (law 7).", "talk-only brain")
        if self._hold:
            return refuse("Tools are on hold: I found instructions hidden in some data. "
                          "Tell me it's OK to carry on first.", "on hold: injection flag")

        if tier is Tier.ACT:
            return self._ask(tool, args, tag, caller_name, in_summary)
        return self._execute(tool, args, tag, "ran", caller_name, in_summary)

    def _ask(self, tool: Tool, args: dict, tag: str, caller_name, in_summary) -> Outcome:
        try:
            plan = tool.describe(copy.deepcopy(args))
        except Exception as exc:  # noqa: BLE001
            return self._logged(Outcome("refused", tool.name, "ACT", f"I couldn't work out what {tool.name} "
                                        f"would do ({type(exc).__name__}), so I won't run it."),
                                tag, in_summary, "describe failed", caller_name)
        now = self.clock()
        approval = Approval(secrets.token_hex(4), tool.name, plan, args, tag, caller_name,
                            now, now + self.approval_seconds)
        outcome = Outcome("asked", tool.name, "ACT", approval.prompt(), approval=approval)
        outcome = self._logged(outcome, tag, in_summary, "waiting for Tom", caller_name, approval=approval.id)
        if outcome.decision == "asked":  # only keep it if the ask made it into the audit log
            self._pending[approval.id] = approval
        return outcome

    def pending(self) -> list[Approval]:
        return list(self._pending.values())

    def approve(self, approval_id: str) -> Outcome:
        """Tom said yes. Runs that one action, with the inputs he was shown, if still in time."""
        approval = self._pending.pop(approval_id, None)  # one yes, one action
        if approval is None:
            return Outcome("refused", "?", "ACT", "There's no pending request with that id "
                           "(it was already used, denied, or cancelled).")
        tool = self._tools[approval.tool]
        in_summary = self._summarise_input(tool, approval.args, approval.tag)

        def deny(msg: str, result: str, decision: str = "denied") -> Outcome:
            return self._logged(Outcome(decision, tool.name, "ACT", msg), approval.tag, in_summary,
                                result, approval.caller, approval=approval.id)

        if self.clock() > approval.expires_at:
            return deny(f"That approval expired after {self.approval_seconds:.0f} s, so I didn't "
                        f"{approval.plan.action.lower()}. Ask me again if you still want it.", "approval expired")
        if self.switch.stopped:
            return deny("I'm stood down, so I didn't run it.", "stood down", "refused")
        if self._hold:
            return deny("Tools are on hold after an injection flag, so I didn't run it.",
                        "on hold: injection flag", "refused")
        return self._execute(tool, approval.args, approval.tag, "approved", approval.caller,
                             in_summary, approval=approval.id)

    def deny(self, approval_id: str) -> Outcome:
        approval = self._pending.pop(approval_id, None)
        if approval is None:
            return Outcome("refused", "?", "ACT", "There's no pending request with that id.")
        tool = self._tools[approval.tool]
        return self._logged(Outcome("denied", tool.name, "ACT", f"OK, I won't {approval.plan.action.lower()}."),
                            approval.tag, self._summarise_input(tool, approval.args, approval.tag),
                            "denied by Tom", approval.caller, approval=approval.id)

    def _drop_pending(self) -> None:
        """Stand-down callback: every pending ask is cancelled."""
        dropped = list(self._pending.values())
        self._pending.clear()
        for a in dropped:
            self._log_safe("tool", tool=a.tool, tier="ACT", tag=a.tag, decision="denied",
                           input="", result="cancelled by stand down", receipt=None, approval=a.id)

    # -- running ---------------------------------------------------------

    def _execute(self, tool: Tool, args: dict, tag: str, decision: str, caller_name, in_summary,
                 **extra) -> Outcome:
        tier_s = tool.tier.value
        try:
            self.audit.probe()  # law 12: nothing runs unless its audit line can be written
        except AuditError as exc:
            return Outcome("refused", tool.name, tier_s, f"I won't run {tool.name}: {exc} (law 12).",
                           error="audit unwritable")
        started = time.perf_counter()
        try:
            raw = self.switch.run(lambda: tool.fn(**args), name=tool.name)
        except StoodDown:
            out = Outcome(decision, tool.name, tier_s, f"Stopped {tool.name}: you told me to stand down. "
                          "I can't tell how far it got.", error="cancelled")
            return self._logged(out, tag, in_summary, "cancelled by stand down", caller_name,
                                seconds=time.perf_counter() - started, **extra)
        except Exception as exc:  # noqa: BLE001
            why = str(exc) if isinstance(exc, ToolFailed) and str(exc) else type(exc).__name__
            out = Outcome(decision, tool.name, tier_s, f"{tool.name} failed ({why}). "
                          "Nothing to confirm.", error=type(exc).__name__)
            return self._logged(out, tag, in_summary, f"error: {type(exc).__name__}", caller_name,
                                seconds=time.perf_counter() - started, **extra)
        seconds = time.perf_counter() - started

        result = raw if isinstance(raw, ToolResult) else ToolResult(data=raw)
        if tool.spec.source:
            return self._guarded(tool, result, tag, decision, caller_name, in_summary, seconds, **extra)

        out_summary = scrub(result.summary)[:120] if result.summary else summarise(result.data, tag)
        if result.receipt:
            msg = f"Done: {tool.name}. Receipt: {result.receipt}"
        elif tool.tier is Tier.ACT:
            msg = f"{tool.name} ran but gave no receipt, so I can't confirm it worked."
        else:
            msg = f"{tool.name} ran."
        out = Outcome(decision, tool.name, tier_s, msg, data=result.data, receipt=result.receipt)
        return self._logged(out, tag, in_summary, out_summary, caller_name, seconds=seconds, **extra)

    def _guarded(self, tool, result: ToolResult, tag, decision, caller_name, in_summary, seconds, **extra):
        items = result.data if isinstance(result.data, (list, tuple)) else [result.data]
        external = [
            d if isinstance(d, guard.ExternalData) else guard.ExternalData(tool.spec.source, tool.name, str(d))
            for d in items if d is not None
        ]
        reports, flagged_rules = [], []
        for d in external:
            findings = guard.scan(d.text)
            if findings:
                reports.append(guard.report(d, findings))
                flagged_rules += [f.rule for f in findings]
        chars = sum(len(d.text) for d in external)
        if reports:
            self._hold.append(tool.name)
            msg = "\n\n".join(reports)
            out = Outcome(decision, tool.name, tool.tier.value, msg, data=None, receipt=result.receipt,
                          findings=flagged_rules)
            return self._logged(out, tag, in_summary,
                                f"flagged: {len(flagged_rules)} finding(s), content withheld",
                                caller_name, seconds=seconds, flags=sorted(set(flagged_rules)), **extra)
        wrapped = [guard.wrap(d) for d in external]
        out = Outcome(decision, tool.name, tool.tier.value, f"{tool.name} ran.",
                      data=wrapped if isinstance(result.data, (list, tuple)) else (wrapped[0] if wrapped else None),
                      receipt=result.receipt)
        return self._logged(out, tag, in_summary,
                            f"{len(external)} item(s) from {tool.spec.source}, {chars} chars",
                            caller_name, seconds=seconds, **extra)

    # -- audit -----------------------------------------------------------

    def _summarise_input(self, tool: Tool | None, args: dict, tag: str) -> str:
        if tool and tool.summarise_input:
            try:
                return scrub(tool.summarise_input(copy.deepcopy(args), tag))[:160]
            except Exception:  # noqa: BLE001
                return "<summary failed>"
        return summarise(args, tag)[:160]

    def _logged(self, out: Outcome, tag, in_summary, result, caller_name, seconds=None, **extra) -> Outcome:
        """Write the audit line for this outcome. If that fails before anything ran, refuse."""
        fields = dict(extra)
        if caller_name:
            fields["caller"] = caller_name
        if seconds is not None:
            fields["seconds"] = round(seconds, 3)
        receipt = scrub(out.receipt)[:120] if out.receipt else None
        try:
            self.audit.tool(tool=out.tool, tier=out.tier or "UNKNOWN", tag=tag, decision=out.decision,
                            input=in_summary, result=result, receipt=receipt, **fields)
        except AuditError as exc:
            if out.decision == "asked":
                return Outcome("refused", out.tool, out.tier, f"I can't ask: {exc}. Nothing runs "
                               "while the audit log is broken (law 12).")
            out.message += f"\n(Warning: {exc}.)"
        return out

    def _log_safe(self, kind: str, **fields) -> None:
        try:
            self.audit.write(kind, **fields)
        except AuditError:
            pass
