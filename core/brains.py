"""The brain shelf: which brains exist, what they may see, and one send() for all of them.

Laws enforced here (in code, not by the model):
  2  the model id on a receipt is read from the provider's reply
  3  every model id is checked against the provider's live model list; missing = unavailable,
     never substituted
  7  third-party brains (openai_compatible, or anything marked talk_only) get no tools and
     public content only
  8  a brain that is not on this machine can never be given work content. "This machine" means an
     Ollama brain whose host is 127.0.0.1, localhost or ::1. Any other host (a GPU box on Tom's
     network included) counts as off the laptop, exactly like a cloud brain; so does a blank host.
  9  API keys come from Windows Credential Manager (keyring service "jarvis")
"""

from __future__ import annotations

import json
import math
import threading
import time
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx

from core.config import ConfigError, REPO_DIR
from core.killswitch import StoodDown
from core.sentences import ThinkFilter

TAGS = ("public", "personal", "work")
PROVIDERS = ("ollama", "anthropic", "openai_compatible")
KEYRING_SERVICE = "jarvis"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
REQUEST_TIMEOUT_S = 300
# How long Ollama keeps a local model in memory after each request. While the app is open every
# local call renews it; on Quit the app releases the model (keep_alive 0).
KEEP_ALIVE = "30m"
# A cancelled paid stream is billed on an upper bound, so stopping early can't dodge the spend cap:
# the most of (characters seen / 2, chunks seen, seconds generating x this rate) output tokens.
CANCEL_TOKENS_PER_S = 250


class BrainError(Exception):
    """A brain could not answer. The message is safe to show Tom (never contains a key)."""


@dataclass(frozen=True)
class Brain:
    name: str
    provider: str
    model: str
    allowed_tags: frozenset
    tools_allowed: bool
    price_in: float  # USD per million input tokens
    price_out: float  # USD per million output tokens
    key_name: str | None = None
    base_url: str | None = None
    fallback_model: str | None = None  # ollama only: used if the main model won't fit in memory
    max_tokens: int = 16000
    effort: str | None = None  # anthropic only: output_config.effort
    think: bool | None = None  # ollama only: let the model think before answering
    # ollama only: load options sent on every call, as sorted (name, value) pairs (see OLLAMA_OPTIONS)
    options: tuple = ()
    talk_only: bool = False
    enabled: bool = True

    @property
    def is_local(self) -> bool:
        """True only for an Ollama brain served from this machine (law 8).

        base_url is the Ollama host for ollama brains; None means the default, this laptop. A blank
        host is never local: an address nobody has filled in can't be trusted with anything private."""
        if self.provider != "ollama":
            return False
        url = DEFAULT_OLLAMA_URL if self.base_url is None else self.base_url
        if not url:
            return False
        try:
            host = urlparse(url).hostname or ""
        except ValueError:
            return False
        return host in LOCAL_HOSTS

    @property
    def num_batch(self) -> int | None:
        return dict(self.options).get("num_batch")

    @property
    def aliases(self) -> set[str]:
        """Words Tom can use for this brain: 'cloud_smart', 'cloud smart', 'smart'."""
        return {self.name, self.name.replace("_", " "), self.name.split("_")[-1]}


@dataclass
class LiveStatus:
    """Result of checking a brain against its provider's live model list."""

    ok: bool
    reason: str = ""
    fallback_ok: bool = False
    model_max_tokens: int | None = None


@dataclass
class Receipt:
    text: str
    brain: str
    model: str  # read from the reply, never from config
    tokens_in: int
    tokens_out: int
    cost_usd: float
    cost_eur: float
    seconds: float
    stop_reason: str = ""
    notes: list[str] = field(default_factory=list)
    reply_id: str = ""  # the provider's own id for this reply: the receipt in the audit log
    ended: str = "completed"  # streams only: completed | stopped (stand down) | cancelled (new message)
    estimated: bool = False  # token counts are a conservative estimate (a stream cut short)


class StreamHandle:
    """One streamed brain call, which any thread can stop.

    cancel() marks it stopped, then closes the connection to the brain at once (the closers
    registered with on_close), so the brain really stops generating; it never just hides text.
    The stream fills in the counters as it goes, so a stopped paid call can still be billed.
    """

    def __init__(self):
        self.cancelled = threading.Event()
        self.closed = threading.Event()  # set when stream() has returned, whatever happened
        self.reason = ""
        self.cancel_at: float | None = None
        self.closed_at: float | None = None
        self.started_at: float | None = None  # first event from the brain
        self.receipt: Receipt | None = None
        self.model = ""
        self.reply_id = ""
        self.tokens_in = 0
        self.tokens_out = 0
        self.chunks = 0
        self.chars = 0  # visible and thinking characters received
        self.exact_out = False  # tokens_out came from the provider, not an estimate
        self._closers: list = []
        self._lock = threading.Lock()

    def on_close(self, fn) -> None:
        with self._lock:
            if not self.cancelled.is_set():
                self._closers.append(fn)
                return
        _quietly(fn)

    def cancel(self, reason: str = "stopped") -> None:
        with self._lock:
            if self.cancelled.is_set():
                return
            self.reason = reason
            self.cancel_at = time.perf_counter()
            self.cancelled.set()
            closers, self._closers = list(self._closers), []
        for fn in closers:
            _quietly(fn)

    @property
    def stop_seconds(self) -> float | None:
        if self.cancel_at is None or self.closed_at is None:
            return None
        return round(max(0.0, self.closed_at - self.cancel_at), 3)

    def estimate_out(self) -> int:
        """Output tokens for a stream cut short: an upper bound, never a guess low."""
        if self.exact_out:
            return self.tokens_out
        busy = 0.0
        if self.started_at is not None:
            busy = (self.cancel_at or time.perf_counter()) - self.started_at
        return max(self.tokens_out, self.chunks, math.ceil(self.chars / 2),
                   math.ceil(busy * CANCEL_TOKENS_PER_S))


def _quietly(fn) -> None:
    try:
        fn()
    except Exception:  # noqa: BLE001 - closing an already-broken connection
        pass


# ---------------------------------------------------------------- shelf

# Ollama load options a brain may carry, and the smallest value each accepts.
#   num_gpu   layers on the GPU; 0 = CPU only (on the laptop's iGPU the model is held twice)
#   num_ctx   context length in tokens
#   num_batch prompt batch size; for gemma4 also where the cache checkpoints land
OLLAMA_OPTIONS = {"num_gpu": 0, "num_ctx": 512, "num_batch": 1}


def _options(name: str, raw) -> tuple:
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise ConfigError(f"brains.{name}.options must be a mapping, like {{num_gpu: 0, num_ctx: 4096}}.")
    out = {}
    for key, value in raw.items():
        if key not in OLLAMA_OPTIONS:
            raise ConfigError(
                f"brains.{name}.options.{key} isn't supported; use {', '.join(OLLAMA_OPTIONS)}."
            )
        low = OLLAMA_OPTIONS[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise ConfigError(f"brains.{name}.options.{key} must be a whole number of at least {low}.")
        out[key] = value
    if "num_batch" in out and "num_ctx" in out and out["num_batch"] > out["num_ctx"]:
        raise ConfigError(f"brains.{name}.options.num_batch can't be bigger than num_ctx.")
    return tuple(sorted(out.items()))


def _ollama_host(name: str, e: dict) -> str:
    """The Ollama address: missing means this laptop; blank stays blank (and is never local)."""
    if "base_url" in e:
        raise ConfigError(f"brains.{name}: Ollama brains name their address with host, not base_url.")
    if "host" not in e:
        return DEFAULT_OLLAMA_URL
    host = str(e.get("host") or "").strip()
    if not host:
        return ""
    try:
        parsed = urlparse(host)
        ok = parsed.scheme in ("http", "https") and bool(parsed.hostname)
        parsed.port  # noqa: B018 - raises ValueError on a bad port
    except ValueError:
        ok = False
    if not ok:
        raise ConfigError(f"brains.{name}.host must look like http://192.168.1.20:11434.")
    return host.rstrip("/")


def _brain_from_entry(name: str, e: dict) -> Brain:
    provider = e.get("provider")
    if provider not in PROVIDERS:
        raise ConfigError(f"brains.{name}.provider must be one of {', '.join(PROVIDERS)}.")
    enabled = e.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError(f"brains.{name}.enabled must be true or false.")
    if enabled and not e.get("model"):
        raise ConfigError(f"brains.{name}.model is missing.")
    if provider != "ollama":
        for key in ("host", "options", "num_batch"):
            if key in e:
                raise ConfigError(f"brains.{name}.{key} is only supported for ollama brains.")
    if "num_batch" in e:
        raise ConfigError(f"brains.{name}.num_batch now lives under options (config version 4).")
    base_url = _ollama_host(name, e) if provider == "ollama" else e.get("base_url")
    if provider == "ollama" and enabled and not base_url:
        raise ConfigError(f"brains.{name}.host is blank. Fill it in, or set enabled: false.")
    tags = e.get("allowed_tags") or []
    bad = [t for t in tags if t not in TAGS]
    if bad:
        raise ConfigError(f"brains.{name}.allowed_tags has unknown tag(s): {', '.join(bad)}.")
    price = e.get("price_usd_per_mtok") or {}
    key_name = e.get("key_name")
    if isinstance(key_name, str) and key_name.lower() == "none":
        key_name = None

    brain = Brain(
        name=name,
        provider=provider,
        model=str(e.get("model") or ""),
        allowed_tags=frozenset(tags),
        tools_allowed=bool(e.get("tools_allowed", False)),
        price_in=float(price.get("in", 0)),
        price_out=float(price.get("out", 0)),
        key_name=key_name,
        base_url=base_url,
        fallback_model=e.get("fallback_model"),
        max_tokens=int(e.get("max_tokens", 16000)),
        effort=e.get("effort"),
        think=e.get("think"),
        options=_options(name, e.get("options")) if provider == "ollama" else (),
        talk_only=bool(e.get("talk_only", False)) or provider == "openai_compatible",
        enabled=enabled,
    )

    # Law 8: work content is local-only, and no config setting can change that. This holds for
    # switched-off brains too, so one can't be readied for work and switched on later.
    if "work" in brain.allowed_tags and not brain.is_local:
        where = "isn't on this laptop" if brain.provider == "ollama" else "is a cloud brain"
        raise ConfigError(
            f"brains.{name}: work content is local-only (law 8), and this brain {where}. "
            "Remove 'work' from allowed_tags."
        )
    # Law 7: third-party / uncensored brains are talk-only.
    if brain.talk_only:
        if brain.tools_allowed:
            raise ConfigError(
                f"brains.{name} is talk-only (law 7): set tools_allowed: false."
            )
        if brain.allowed_tags - {"public"}:
            raise ConfigError(
                f"brains.{name} is talk-only (law 7): it may only see public content."
            )
    if provider == "openai_compatible" and not brain.base_url:
        raise ConfigError(f"brains.{name}.base_url is required for openai_compatible.")
    if provider != "ollama" and brain.fallback_model:
        raise ConfigError(f"brains.{name}.fallback_model is only supported for ollama brains.")
    return brain


def _ollama_options(brain: Brain) -> dict:
    """Load options sent on every Ollama call, warm-up included: Ollama reloads the model
    whenever these change, so warm-up and chat must agree."""
    return dict(brain.options)


@dataclass
class Shelf:
    brains: dict[str, Brain]  # switched-on brains only: the only ones that can be checked or asked
    boot_brain: str
    personal_allowed_cloud: frozenset
    usd_to_eur: float
    disabled: dict[str, Brain] = field(default_factory=dict)  # enabled: false in config.yaml

    def get(self, name: str) -> Brain | None:
        return self.brains.get(name)

    def find_disabled(self, word: str) -> Brain | None:
        word = word.strip().lower()
        hits = [b for n, b in self.disabled.items() if n == word or word in b.aliases]
        return hits[0] if len(hits) == 1 else None

    @property
    def boot(self) -> Brain:
        return self.brains[self.boot_brain]

    def find(self, word: str) -> Brain | None:
        """Match a word Tom used ('smart', 'cloud_fast') to exactly one brain."""
        word = word.strip().lower()
        hits = [b for b in self.brains.values() if word in b.aliases]
        return hits[0] if len(hits) == 1 else None


def load_shelf(cfg: dict) -> Shelf:
    entries = cfg.get("brains") or {}
    if not isinstance(entries, dict) or not entries:
        raise ConfigError(
            "No brains on the shelf. Copy the brains section from config.example.yaml."
        )
    every = {name: _brain_from_entry(name, e or {}) for name, e in entries.items()}
    brains = {n: b for n, b in every.items() if b.enabled}
    boot = cfg.get("boot_brain")
    if boot in every and boot not in brains:
        raise ConfigError(f"boot_brain '{boot}' is switched off (enabled: false).")
    if boot not in brains:
        raise ConfigError(f"boot_brain '{boot}' is not on the shelf.")
    if not brains[boot].is_local:
        raise ConfigError("boot_brain must be a local brain (default routing is local).")
    privacy = cfg.get("privacy") or {}
    meter = cfg.get("meter") or {}
    return Shelf(
        brains=brains,
        boot_brain=boot,
        personal_allowed_cloud=frozenset(privacy.get("personal_allowed_cloud_brains") or []),
        usd_to_eur=float(meter.get("usd_to_eur", 0.86)),
        disabled={n: b for n, b in every.items() if not b.enabled},
    )


# ---------------------------------------------------------------- secrets


def get_secret(key_name: str) -> str | None:
    import keyring

    return keyring.get_password(KEYRING_SERVICE, key_name)


def _key_for(brain: Brain, secret_getter) -> str:
    if not brain.key_name:
        raise BrainError(f"{brain.name} has no key_name in config.yaml.")
    key = (secret_getter or get_secret)(brain.key_name)
    if not key:
        raise BrainError(
            f"No key '{brain.key_name}' in Credential Manager. Run scripts\\set-secret.ps1 -Name {brain.key_name}"
        )
    # Catch a bad paste (Ctrl+V stored as 0x16) before it turns into a puzzling HTTP 400.
    if len(key) < 16 or any(ord(c) < 32 for c in key):
        raise BrainError(
            f"The stored key '{brain.key_name}' looks malformed ({len(key)} chars). "
            f"Re-run scripts\\set-secret.ps1 -Name {brain.key_name} and paste with right-click."
        )
    return key


# ---------------------------------------------------------------- live model lists (law 3)


def _ollama_url(brain: Brain) -> str:
    if brain.base_url is None:
        return DEFAULT_OLLAMA_URL
    if not brain.base_url:
        raise BrainError(f"{brain.name} has no host in config.yaml.")
    return brain.base_url.rstrip("/")


def _in_ollama_list(model: str, names: set[str]) -> bool:
    return model in names or (":" not in model and f"{model}:latest" in names)


def live_models(brain: Brain, *, http: httpx.Client | None = None, secret_getter=None) -> dict:
    """Ask the provider which models exist right now. Returns {model_id: max_tokens or None}."""
    http = http or httpx.Client(timeout=15)
    if brain.provider == "ollama":
        try:
            r = http.get(f"{_ollama_url(brain)}/api/tags")
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise BrainError(f"Ollama isn't answering at {_ollama_url(brain)} ({type(exc).__name__}).")
        return {m["name"]: None for m in r.json().get("models", [])}

    key = _key_for(brain, secret_getter)
    if brain.provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=key, timeout=30, max_retries=1)
        try:
            # max_tokens is the model's output cap; the SDK pages through the full list.
            return {m.id: m.max_tokens for m in client.models.list()}
        except anthropic.AuthenticationError:
            raise BrainError(f"Anthropic rejected the key '{brain.key_name}'.")
        except anthropic.APIConnectionError:
            raise BrainError("Can't reach the Anthropic API (network).")
        except anthropic.APIStatusError as exc:
            raise BrainError(f"Anthropic model list failed (HTTP {exc.status_code}).")

    # openai_compatible
    try:
        r = http.get(
            f"{brain.base_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {key}"}
        )
        r.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise BrainError(f"{brain.name} model list failed (HTTP {exc.response.status_code}).")
    except httpx.HTTPError as exc:
        raise BrainError(f"{brain.name} isn't answering ({type(exc).__name__}).")
    return {m["id"]: None for m in r.json().get("data", [])}


def verify(brain: Brain, *, http=None, secret_getter=None, cache: dict | None = None) -> LiveStatus:
    """Check this brain's model id (and fallback) against the live list. Never substitutes."""
    cache_key = (brain.provider, brain.base_url, brain.key_name)
    try:
        if cache is not None and cache_key in cache:
            models = cache[cache_key]
        else:
            models = live_models(brain, http=http, secret_getter=secret_getter)
            if cache is not None:
                cache[cache_key] = models
    except BrainError as exc:
        return LiveStatus(ok=False, reason=str(exc))

    names = set(models)
    present = (
        _in_ollama_list(brain.model, names) if brain.provider == "ollama" else brain.model in names
    )
    if not present:
        return LiveStatus(
            ok=False,
            reason=f"model '{brain.model}' is not in {brain.provider}'s live model list. "
            "Tell me which model to use; I won't pick one for you.",
        )
    fallback_ok = bool(brain.fallback_model) and _in_ollama_list(brain.fallback_model, names)
    return LiveStatus(ok=True, fallback_ok=fallback_ok, model_max_tokens=models.get(brain.model))


def verify_shelf(shelf: Shelf, **kw) -> dict[str, LiveStatus]:
    cache: dict = {}
    return {name: verify(b, cache=cache, **kw) for name, b in shelf.brains.items()}


# ---------------------------------------------------------------- persona (law 17)


def load_persona(brain: Brain) -> str:
    """core/persona.md for every brain; talk-only brains get the clean example (no private data)."""
    private = REPO_DIR / "core" / "persona.md"
    example = REPO_DIR / "core" / "persona.example.md"
    path = example if brain.talk_only or not private.exists() else private
    return Path(path).read_text(encoding="utf-8")


# ---------------------------------------------------------------- clock (every brain call)


def clock_line(now: datetime | None = None) -> str:
    """Local date, time and weekday from the system clock, so Jarvis never says good evening at noon."""
    now = now or datetime.now().astimezone()
    zone = now.tzname() or ""
    return (f"Current local time: {now:%A} {now.day} {now:%B %Y}, {now:%H:%M}"
            + (f" ({zone})" if zone else "") + ".")


def brain_line(brain: Brain, model: str) -> str:
    """Tell the brain which brain it is, so it never argues with the router about it."""
    return (f"You are answering as the {brain.name} brain, model {model}. Jarvis's router chose this "
            f"brain for this message before it reached you; that is already done, so never say you "
            f"can't switch or swap brains.")


def context_note(now: datetime | None = None, brain: Brain | None = None, model: str | None = None) -> str:
    """The clock and which brain is answering, labelled so the brain knows Tom didn't type it."""
    lines = [clock_line(now)]
    if brain is not None:
        lines.append(brain_line(brain, model or brain.model))
    return "[System note from Jarvis, not from Tom: " + " ".join(lines) + "]"


def frame(system: str | None, messages: list[dict], now: datetime | None = None,
          brain: Brain | None = None, model: str | None = None) -> tuple[str | None, list[dict]]:
    """Return (system prompt, messages) for one brain call.

    The persona and the history go out unchanged, so a local model's cache can reuse them. The
    parts that change per call (the clock, the brain line) go at the start of Tom's newest message
    only. Older messages never carry a note, so no stale time sits in the history, and the
    caller's list and dicts are left alone. If the conversation doesn't end on Tom's message,
    the note goes at the end of the system prompt instead."""
    note = context_note(now, brain, model)
    last = messages[-1] if messages else None
    if last and last.get("role") == "user" and isinstance(last.get("content"), str):
        return system, list(messages[:-1]) + [{**last, "content": f"{note}\n\n{last['content']}"}]
    return (f"{system.rstrip()}\n\n{note}" if system else note), list(messages)


# ---------------------------------------------------------------- send (one function, all providers)


def _cost(brain: Brain, tin: int, tout: int, usd_to_eur: float) -> tuple[float, float]:
    usd = (tin * brain.price_in + tout * brain.price_out) / 1_000_000
    return usd, usd * usd_to_eur


def send(
    brain: Brain,
    messages: list[dict],
    *,
    system: str | None = None,
    status: LiveStatus | None = None,
    usd_to_eur: float = 0.86,
    http: httpx.Client | None = None,
    secret_getter=None,
    now: datetime | None = None,
) -> Receipt:
    """Send a conversation to one brain and return a receipt.

    Every call gets the current local date, time and weekday (now= overrides the system clock,
    for tests) and a line naming the brain and model id the router chose, as a note at the start
    of Tom's newest message (see frame()).

    messages: [{"role": "user" | "assistant", "content": str}, ...]
    status:   result of verify(); a brain that failed verification is never called.
    """
    if status is not None and not status.ok:
        raise BrainError(f"{brain.name} is unavailable: {status.reason}")
    persona, history = system, messages

    def framed(model: str) -> tuple[str | None, list[dict]]:
        return frame(persona, history, now, brain, model)

    system, messages = framed(brain.model)
    started = time.perf_counter()
    if brain.provider == "ollama":
        r = _send_ollama(brain, messages, system, status, http, framed)
    elif brain.provider == "anthropic":
        r = _send_anthropic(brain, messages, system, status, secret_getter)
    else:
        r = _send_openai_compatible(brain, messages, system, http, secret_getter)
    r.seconds = round(time.perf_counter() - started, 2)
    r.cost_usd, r.cost_eur = _cost(brain, r.tokens_in, r.tokens_out, usd_to_eur)
    return r


def stream(
    brain: Brain,
    messages: list[dict],
    *,
    on_text,
    handle: StreamHandle | None = None,
    system: str | None = None,
    status: LiveStatus | None = None,
    usd_to_eur: float = 0.86,
    http: httpx.Client | None = None,
    secret_getter=None,
    now: datetime | None = None,
) -> Receipt:
    """Like send(), but hands the reply over as it is written: on_text(str) with each new piece.

    Only visible text reaches on_text: a model's reasoning field and any <think> section are
    dropped here, so thinking is never shown, stored or spoken. handle.cancel() from any thread
    closes the connection, and stream() returns what arrived, with ended="stopped" or
    "cancelled" and, for paid brains, conservatively estimated tokens.
    """
    if status is not None and not status.ok:
        raise BrainError(f"{brain.name} is unavailable: {status.reason}")
    handle = handle or StreamHandle()
    persona, history = system, messages

    def framed(model: str) -> tuple[str | None, list[dict]]:
        return frame(persona, history, now, brain, model)

    system, messages = framed(brain.model)
    think = ThinkFilter()
    shown: list[str] = []
    prompt_chars = len(system or "") + sum(len(str(m.get("content") or "")) for m in messages)

    def visible(piece: str) -> None:
        if handle.started_at is None:
            handle.started_at = time.perf_counter()
        handle.chunks += 1
        handle.chars += len(piece)
        text = think.feed(piece)
        if text and not handle.cancelled.is_set():
            shown.append(text)
            on_text(text)

    def hidden(piece: str) -> None:  # reasoning: counted for the bill, never shown
        if handle.started_at is None:
            handle.started_at = time.perf_counter()
        handle.chunks += 1
        handle.chars += len(piece)

    started = time.perf_counter()
    notes: list[str] = []
    stop_reason = ""
    try:
        if brain.provider == "ollama":
            stop_reason = _stream_ollama(brain, messages, system, status, http, handle, visible, hidden,
                                         framed, notes)
        elif brain.provider == "anthropic":
            stop_reason = _stream_anthropic(brain, messages, system, status, secret_getter, handle,
                                            visible, hidden, notes)
        else:
            stop_reason = _stream_openai_compatible(brain, messages, system, http, secret_getter, handle,
                                                    visible, hidden)
        tail = think.flush()
        if tail and not handle.cancelled.is_set():
            shown.append(tail)
            on_text(tail)
    except BaseException as exc:  # noqa: BLE001 - a closed connection is how a stop looks from here
        if isinstance(exc, StoodDown):  # the kill switch raises this in our thread before it cancels
            handle.cancel("stopped")
        if not handle.cancelled.is_set():
            raise
    finally:
        if handle.cancelled.is_set():
            ended = "cancelled" if handle.reason == "cancelled" else "stopped"
            if brain.price_in or brain.price_out:
                handle.tokens_in = handle.tokens_in or math.ceil(prompt_chars / 2)
                tokens_out, estimated = handle.estimate_out(), not handle.exact_out
            else:
                tokens_out, estimated = handle.tokens_out or handle.chunks, not handle.exact_out
        else:
            ended, tokens_out, estimated = "completed", handle.tokens_out, False
        r = Receipt(text="".join(shown), brain=brain.name, model=handle.model, tokens_in=handle.tokens_in,
                    tokens_out=tokens_out, cost_usd=0.0, cost_eur=0.0,
                    seconds=round(time.perf_counter() - started, 2), stop_reason=stop_reason, notes=notes,
                    reply_id=handle.reply_id, ended=ended, estimated=estimated)
        r.cost_usd, r.cost_eur = _cost(brain, r.tokens_in, r.tokens_out, usd_to_eur)
        handle.receipt = r
        handle.closed_at = time.perf_counter()
        handle.closed.set()
    if ended == "completed" and not r.model:
        raise BrainError(f"{brain.name}'s reply carried no model id; refusing to guess (law 2).")
    return r


def _open_stream(http: httpx.Client, handle: StreamHandle, url: str, **kw) -> httpx.Response:
    """Start a streamed request, registered so handle.cancel() closes it from any thread."""
    resp = http.send(http.build_request("POST", url, **kw), stream=True)
    handle.on_close(resp.close)
    return resp


def _stream_ollama(brain, messages, system, status, http, handle, visible, hidden, framed, notes) -> str:
    http = http or httpx.Client(timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=10))
    msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)

    def body(model: str, msgs: list[dict]) -> dict:
        b = {"model": model, "messages": msgs, "stream": True, "keep_alive": KEEP_ALIVE}
        if _ollama_options(brain):
            b["options"] = _ollama_options(brain)
        if brain.think is not None:
            b["think"] = brain.think
        return b

    def start(model: str, msgs: list[dict]) -> httpx.Response:
        try:
            return _open_stream(http, handle, f"{_ollama_url(brain)}/api/chat", json=body(model, msgs))
        except httpx.HTTPError as exc:
            if handle.cancelled.is_set():
                raise
            raise BrainError(f"Ollama isn't answering at {_ollama_url(brain)} ({type(exc).__name__}).")

    resp = start(brain.model, msgs)
    if resp.status_code != 200:
        resp.read()
        err = _ollama_error(resp)
        resp.close()
        fallback_allowed = status.fallback_ok if status is not None else bool(brain.fallback_model)
        if "memory" in err.lower() and brain.fallback_model and fallback_allowed:
            notes.append(f"{brain.model} didn't fit in memory; fell back to {brain.fallback_model} (configured).")
            fb_system, fb_messages = framed(brain.fallback_model)
            msgs = ([{"role": "system", "content": fb_system}] if fb_system else []) + fb_messages
            resp = start(brain.fallback_model, msgs)
            if resp.status_code != 200:
                resp.read()
                raise BrainError(f"Ollama error: {_ollama_error(resp)[:200]}")
        else:
            raise BrainError(f"Ollama error: {err[:200]}")
    stop_reason = ""
    try:
        for line in resp.iter_lines():
            if handle.cancelled.is_set():
                break
            if not line.strip():
                continue
            data = json.loads(line)
            if data.get("error"):
                raise BrainError(f"Ollama error: {str(data['error'])[:200]}")
            handle.model = data.get("model") or handle.model
            msg = data.get("message") or {}
            if msg.get("thinking"):
                hidden(msg["thinking"])
            if msg.get("content"):
                visible(msg["content"])
            if data.get("done"):
                handle.tokens_in = int(data.get("prompt_eval_count") or 0)
                handle.tokens_out = int(data.get("eval_count") or 0)
                handle.exact_out = True
                handle.reply_id = f"ollama:{data.get('created_at', '')}"
                stop_reason = data.get("done_reason", "")
                break
    finally:
        resp.close()
    return stop_reason


def _stream_anthropic(brain, messages, system, status, secret_getter, handle, visible, hidden, notes) -> str:
    """Claude, streamed. Same request rules as _send_anthropic; text_delta is shown, thinking_delta
    only counted. Usage: input from message_start, output from message_delta (exact at the end)."""
    import anthropic

    if messages and messages[-1].get("role") != "user":
        raise BrainError("Conversation must end with Tom's message (no prefill on Claude).")
    key = _key_for(brain, secret_getter)
    client = anthropic.Anthropic(api_key=key, timeout=REQUEST_TIMEOUT_S, max_retries=2)
    max_tokens = brain.max_tokens
    if status is not None and status.model_max_tokens:
        max_tokens = min(max_tokens, status.model_max_tokens)
    kwargs = {"model": brain.model, "max_tokens": max_tokens, "messages": messages, "stream": True}
    if system:
        kwargs["system"] = system
    if brain.effort:
        kwargs["output_config"] = {"effort": brain.effort}
    try:
        events = client.messages.create(**kwargs)
    except anthropic.AuthenticationError:
        raise BrainError(f"Anthropic rejected the key '{brain.key_name}'.")
    except anthropic.NotFoundError:
        raise BrainError(f"Anthropic says model '{brain.model}' doesn't exist.")
    except anthropic.RateLimitError:
        raise BrainError("Anthropic rate limit hit; try again shortly.")
    except anthropic.BadRequestError as exc:
        raise BrainError(f"Anthropic refused the request: {exc.message[:200]}")
    except anthropic.APIStatusError as exc:
        raise BrainError(f"Anthropic error (HTTP {exc.status_code}).")
    except anthropic.APIConnectionError:
        if handle.cancelled.is_set():
            raise
        raise BrainError("Can't reach the Anthropic API (network).")
    handle.on_close(events.close)
    stop_reason = ""
    try:
        for ev in events:
            if handle.cancelled.is_set():
                break
            kind = getattr(ev, "type", "")
            if kind == "message_start":
                m = ev.message
                handle.model = getattr(m, "model", "") or handle.model
                handle.reply_id = str(getattr(m, "id", "") or "")
                u = getattr(m, "usage", None)
                if u is not None:
                    handle.tokens_in = ((getattr(u, "input_tokens", 0) or 0)
                                        + (getattr(u, "cache_creation_input_tokens", 0) or 0)
                                        + (getattr(u, "cache_read_input_tokens", 0) or 0))
                    handle.tokens_out = getattr(u, "output_tokens", 0) or 0
                if handle.started_at is None:
                    handle.started_at = time.perf_counter()
            elif kind == "content_block_delta":
                d = ev.delta
                if getattr(d, "type", "") == "text_delta":
                    visible(d.text)
                elif getattr(d, "type", "") == "thinking_delta":
                    hidden(getattr(d, "thinking", "") or "")
            elif kind == "message_delta":
                u = getattr(ev, "usage", None)
                if u is not None and getattr(u, "output_tokens", None) is not None:
                    handle.tokens_out = u.output_tokens
                stop_reason = getattr(ev.delta, "stop_reason", None) or stop_reason
            elif kind == "message_stop":
                handle.exact_out = True
                break
    except anthropic.APIStatusError as exc:
        raise BrainError(f"Anthropic error mid-reply (HTTP {exc.status_code}).")
    finally:
        _quietly(events.close)
    if stop_reason == "refusal":
        notes.append("The model declined this request.")
    elif stop_reason == "max_tokens":
        notes.append(f"Reply was cut off at max_tokens={max_tokens}.")
    return stop_reason


def _stream_openai_compatible(brain, messages, system, http, secret_getter, handle, visible, hidden) -> str:
    key = _key_for(brain, secret_getter)
    http = http or httpx.Client(timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=10))
    msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
    try:
        resp = _open_stream(http, handle, f"{brain.base_url.rstrip('/')}/chat/completions",
                            headers={"Authorization": f"Bearer {key}"},
                            json={"model": brain.model, "messages": msgs, "max_tokens": brain.max_tokens,
                                  "stream": True, "stream_options": {"include_usage": True}})
    except httpx.HTTPError as exc:
        if handle.cancelled.is_set():
            raise
        raise BrainError(f"{brain.name} isn't answering ({type(exc).__name__}).")
    stop_reason = ""
    try:
        if resp.status_code != 200:
            raise BrainError(f"{brain.name} error (HTTP {resp.status_code}).")
        for line in resp.iter_lines():
            if handle.cancelled.is_set():
                break
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                handle.exact_out = handle.exact_out or bool(handle.tokens_out)
                break
            data = json.loads(payload)
            handle.model = data.get("model") or handle.model
            handle.reply_id = str(data.get("id") or handle.reply_id)
            usage = data.get("usage") or {}
            if usage:
                handle.tokens_in = int(usage.get("prompt_tokens") or 0)
                handle.tokens_out = int(usage.get("completion_tokens") or 0)
                handle.exact_out = True
            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                for field_name in ("reasoning_content", "reasoning"):
                    if delta.get(field_name):
                        hidden(str(delta[field_name]))
                if delta.get("content"):
                    visible(delta["content"])
                stop_reason = choice.get("finish_reason") or stop_reason
    finally:
        resp.close()
    return stop_reason


def _ollama_chat(http: httpx.Client, brain: Brain, model: str, msgs: list[dict]) -> httpx.Response:
    body = {"model": model, "messages": msgs, "stream": False, "keep_alive": KEEP_ALIVE}
    if _ollama_options(brain):
        body["options"] = _ollama_options(brain)
    if brain.think is not None:
        body["think"] = brain.think
    try:
        return http.post(f"{_ollama_url(brain)}/api/chat", json=body)
    except httpx.HTTPError as exc:
        raise BrainError(f"Ollama isn't answering at {_ollama_url(brain)} ({type(exc).__name__}).")


def warm_up(brain: Brain, status: LiveStatus | None = None, *, http: httpx.Client | None = None) -> str:
    """Load a local model into memory without asking it anything. Returns the model id Ollama
    reports as loaded (law 2), which is the fallback model if the main one didn't fit."""
    if brain.provider != "ollama":
        raise BrainError(f"{brain.name} isn't a local brain; there's nothing to warm up.")
    if status is not None and not status.ok:
        raise BrainError(f"{brain.name} is unavailable: {status.reason}")
    http = http or httpx.Client(timeout=REQUEST_TIMEOUT_S)

    def load(model: str) -> httpx.Response:
        try:
            body = {"model": model, "keep_alive": KEEP_ALIVE}
            if _ollama_options(brain):
                body["options"] = _ollama_options(brain)
            return http.post(f"{_ollama_url(brain)}/api/generate", json=body)
        except httpx.HTTPError as exc:
            raise BrainError(f"Ollama isn't answering at {_ollama_url(brain)} ({type(exc).__name__}).")

    resp = load(brain.model)
    if resp.status_code != 200:
        err = _ollama_error(resp)
        fallback_allowed = status.fallback_ok if status is not None else bool(brain.fallback_model)
        if "memory" in err.lower() and brain.fallback_model and fallback_allowed:
            resp = load(brain.fallback_model)
        if resp.status_code != 200:
            raise BrainError(f"Ollama couldn't load {brain.name}: {_ollama_error(resp)[:200]}")
    model = resp.json().get("model")
    if not model:
        raise BrainError("Ollama's reply carried no model id; refusing to guess (law 2).")
    return model


def release(brain: Brain, *, http: httpx.Client | None = None) -> list[str]:
    """Unload this brain's models (keep_alive 0), only the ones actually loaded. Returns their ids."""
    if brain.provider != "ollama":
        return []
    http = http or httpx.Client(timeout=10)
    try:
        r = http.get(f"{_ollama_url(brain)}/api/ps")
        r.raise_for_status()
        loaded = {m.get("name") or m.get("model") for m in r.json().get("models", [])}
    except (httpx.HTTPError, ValueError):
        return []
    mine = [m for m in (brain.model, brain.fallback_model) if m and _in_ollama_list(m, loaded)]
    released = []
    for model in mine:
        try:
            if http.post(f"{_ollama_url(brain)}/api/generate", json={"model": model, "keep_alive": 0}).status_code == 200:
                released.append(model)
        except httpx.HTTPError:
            pass
    return released


def _ollama_error(resp: httpx.Response) -> str:
    try:
        return str(resp.json().get("error", resp.text))
    except ValueError:
        return resp.text


def _send_ollama(brain, messages, system, status, http, framed=None) -> Receipt:
    http = http or httpx.Client(timeout=REQUEST_TIMEOUT_S)
    msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
    notes = []
    resp = _ollama_chat(http, brain, brain.model, msgs)
    if resp.status_code != 200:
        err = _ollama_error(resp)
        fallback_allowed = status.fallback_ok if status is not None else bool(brain.fallback_model)
        if "memory" in err.lower() and brain.fallback_model and fallback_allowed:
            notes.append(
                f"{brain.model} didn't fit in memory; fell back to {brain.fallback_model} (configured)."
            )
            if framed is not None:  # the brain is told the model really answering
                fb_system, fb_messages = framed(brain.fallback_model)
                msgs = ([{"role": "system", "content": fb_system}] if fb_system else []) + fb_messages
            resp = _ollama_chat(http, brain, brain.fallback_model, msgs)
            if resp.status_code != 200:
                raise BrainError(f"Ollama error: {_ollama_error(resp)[:200]}")
        else:
            raise BrainError(f"Ollama error: {err[:200]}")
    data = resp.json()
    model = data.get("model")
    if not model:
        raise BrainError("Ollama reply carried no model id; refusing to guess (law 2).")
    return Receipt(
        text=(data.get("message") or {}).get("content", ""),
        brain=brain.name,
        model=model,
        tokens_in=int(data.get("prompt_eval_count") or 0),
        tokens_out=int(data.get("eval_count") or 0),
        cost_usd=0.0,
        cost_eur=0.0,
        seconds=0.0,
        stop_reason=data.get("done_reason", ""),
        notes=notes,
        reply_id=f"ollama:{data.get('created_at', '')}",
    )


def _send_anthropic(brain, messages, system, status, secret_getter) -> Receipt:
    """Claude via the official anthropic SDK.

    Rules followed for the current models (claude-haiku-5-5, claude-opus-5-5):
      - thinking is omitted: both run adaptive thinking by default, and Opus 5.5 rejects
        {"type": "disabled"} and budget_tokens with a 400.
      - effort is set explicitly in output_config (both default to "medium" otherwise).
      - no temperature / top_p / top_k (non-default values 400 on these models).
      - no assistant prefill (400); the conversation must end on a user turn.
      - max_tokens 16000 for non-streaming requests, capped at the live model's limit.
        Thinking counts toward max_tokens, so it is not set low.
      - content is read by block type: replies can start with thinking blocks.
    """
    import anthropic

    if messages and messages[-1].get("role") != "user":
        raise BrainError("Conversation must end with Tom's message (no prefill on Claude).")
    key = _key_for(brain, secret_getter)
    client = anthropic.Anthropic(api_key=key, timeout=REQUEST_TIMEOUT_S, max_retries=2)
    max_tokens = brain.max_tokens
    if status is not None and status.model_max_tokens:
        max_tokens = min(max_tokens, status.model_max_tokens)
    kwargs = {"model": brain.model, "max_tokens": max_tokens, "messages": messages}
    if system:
        kwargs["system"] = system
    if brain.effort:
        kwargs["output_config"] = {"effort": brain.effort}
    try:
        resp = client.messages.create(**kwargs)
    except anthropic.AuthenticationError:
        raise BrainError(f"Anthropic rejected the key '{brain.key_name}'.")
    except anthropic.NotFoundError:
        raise BrainError(f"Anthropic says model '{brain.model}' doesn't exist.")
    except anthropic.RateLimitError:
        raise BrainError("Anthropic rate limit hit; try again shortly.")
    except anthropic.BadRequestError as exc:
        raise BrainError(f"Anthropic refused the request: {exc.message[:200]}")
    except anthropic.APIStatusError as exc:
        raise BrainError(f"Anthropic error (HTTP {exc.status_code}).")
    except anthropic.APIConnectionError:
        raise BrainError("Can't reach the Anthropic API (network).")

    notes = []
    if resp.stop_reason == "refusal":
        details = getattr(resp, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        notes.append(f"The model declined this request (category: {category or 'none given'}).")
    elif resp.stop_reason == "max_tokens":
        notes.append(f"Reply was cut off at max_tokens={max_tokens}.")
    u = resp.usage
    tokens_in = (
        (u.input_tokens or 0)
        + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        + (getattr(u, "cache_read_input_tokens", 0) or 0)
    )
    return Receipt(
        text="".join(b.text for b in resp.content if b.type == "text"),
        brain=brain.name,
        model=resp.model,
        tokens_in=tokens_in,
        tokens_out=u.output_tokens or 0,
        cost_usd=0.0,
        cost_eur=0.0,
        seconds=0.0,
        stop_reason=resp.stop_reason or "",
        notes=notes,
        reply_id=str(getattr(resp, "id", "") or ""),
    )


def _send_openai_compatible(brain, messages, system, http, secret_getter) -> Receipt:
    key = _key_for(brain, secret_getter)
    http = http or httpx.Client(timeout=REQUEST_TIMEOUT_S)
    msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
    try:
        resp = http.post(
            f"{brain.base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": brain.model, "messages": msgs, "max_tokens": brain.max_tokens},
        )
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise BrainError(f"{brain.name} error (HTTP {exc.response.status_code}).")
    except httpx.HTTPError as exc:
        raise BrainError(f"{brain.name} isn't answering ({type(exc).__name__}).")
    data = resp.json()
    model = data.get("model")
    if not model:
        raise BrainError(f"{brain.name} reply carried no model id; refusing to guess (law 2).")
    choice = (data.get("choices") or [{}])[0]
    usage = data.get("usage") or {}
    return Receipt(
        text=(choice.get("message") or {}).get("content") or "",
        brain=brain.name,
        model=model,
        tokens_in=int(usage.get("prompt_tokens") or 0),
        tokens_out=int(usage.get("completion_tokens") or 0),
        cost_usd=0.0,
        cost_eur=0.0,
        seconds=0.0,
        stop_reason=choice.get("finish_reason") or "",
        reply_id=str(data.get("id") or ""),
    )


def check_options(brain: Brain, *, http: httpx.Client | None = None) -> tuple[bool, str]:
    """Preflight: are this Ollama brain's load options valid for its model? Reads the model's
    details with /api/show, which never loads it. Free, and nothing is asked."""
    if brain.provider != "ollama":
        return True, f"{brain.name}: no load options (not an ollama brain)"
    opts = dict(brain.options)
    shown = ", ".join(f"{k} {v}" for k, v in sorted(opts.items())) or "Ollama's defaults"
    http = http or httpx.Client(timeout=15)
    try:
        r = http.post(f"{_ollama_url(brain)}/api/show", json={"model": brain.model})
    except (httpx.HTTPError, BrainError) as exc:
        return False, f"{brain.name}: can't read {brain.model}'s details ({type(exc).__name__})"
    if r.status_code != 200:
        return False, f"{brain.name}: Ollama has no details for {brain.model} (HTTP {r.status_code})"
    info = (r.json() or {}).get("model_info") or {}
    trained = next((v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int)), None)
    if "num_ctx" in opts and trained and opts["num_ctx"] > trained:
        return False, (f"{brain.name}: num_ctx {opts['num_ctx']} is more than {brain.model} was trained "
                       f"for ({trained})")
    blocks = next((v for k, v in info.items() if k.endswith(".block_count") and isinstance(v, int)), None)
    if opts.get("num_gpu") and blocks and opts["num_gpu"] > blocks + 1:
        return False, f"{brain.name}: num_gpu {opts['num_gpu']} is more layers than {brain.model} has ({blocks})"
    return True, f"{brain.name}: {brain.model} options valid ({shown}), not loaded"


def ping(brain: Brain, status: LiveStatus) -> tuple[bool, str]:
    """Free health check used by preflight: provider reachable, key works, model id is live."""
    if status.ok:
        extra = ""
        if brain.fallback_model:
            extra = f"; fallback {brain.fallback_model} {'live' if status.fallback_ok else 'MISSING'}"
        # A configured fallback that isn't installed is a fail: it's what answers when the main
        # model doesn't fit in memory, and it won't be there when needed.
        ok = status.fallback_ok or not brain.fallback_model
        return ok, f"{brain.name}: {brain.model} live on {brain.provider}{extra}"
    return False, f"{brain.name}: {status.reason}"
