"""The brain shelf: which brains exist, what they may see, and one send() for all of them.

Laws enforced here (in code, not by the model):
  2  the model id on a receipt is read from the provider's reply
  3  every model id is checked against the provider's live model list; missing = unavailable,
     never substituted
  7  third-party brains (openai_compatible, or anything marked talk_only) get no tools and
     public content only
  8  a brain that is not on this machine can never be given work content
  9  API keys come from Windows Credential Manager (keyring service "jarvis")
"""

from __future__ import annotations

import time
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx

from core.config import ConfigError, REPO_DIR

TAGS = ("public", "personal", "work")
PROVIDERS = ("ollama", "anthropic", "openai_compatible")
KEYRING_SERVICE = "jarvis"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
REQUEST_TIMEOUT_S = 300
# How long Ollama keeps a local model in memory after each request. While the app is open every
# local call renews it; on Quit the app releases the model (keep_alive 0).
KEEP_ALIVE = "30m"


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
    num_batch: int | None = None  # ollama only: prompt batch size; also where the SWA cache checkpoints land
    talk_only: bool = False

    @property
    def is_local(self) -> bool:
        """True only for an Ollama brain served from this machine."""
        if self.provider != "ollama":
            return False
        host = urlparse(self.base_url or DEFAULT_OLLAMA_URL).hostname or ""
        return host in LOCAL_HOSTS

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


# ---------------------------------------------------------------- shelf


def _brain_from_entry(name: str, e: dict) -> Brain:
    provider = e.get("provider")
    if provider not in PROVIDERS:
        raise ConfigError(f"brains.{name}.provider must be one of {', '.join(PROVIDERS)}.")
    if not e.get("model"):
        raise ConfigError(f"brains.{name}.model is missing.")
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
        model=str(e["model"]),
        allowed_tags=frozenset(tags),
        tools_allowed=bool(e.get("tools_allowed", False)),
        price_in=float(price.get("in", 0)),
        price_out=float(price.get("out", 0)),
        key_name=key_name,
        base_url=e.get("base_url"),
        fallback_model=e.get("fallback_model"),
        max_tokens=int(e.get("max_tokens", 16000)),
        effort=e.get("effort"),
        think=e.get("think"),
        num_batch=_num_batch(name, e.get("num_batch")),
        talk_only=bool(e.get("talk_only", False)) or provider == "openai_compatible",
    )

    # Law 8: work content is local-only, and no config setting can change that.
    if "work" in brain.allowed_tags and not brain.is_local:
        raise ConfigError(
            f"brains.{name}: work content is local-only (law 8). Remove 'work' from allowed_tags."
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
    if provider != "ollama" and brain.num_batch is not None:
        raise ConfigError(f"brains.{name}.num_batch is only supported for ollama brains.")
    return brain


def _num_batch(name: str, value) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"brains.{name}.num_batch must be a whole number above 0, like 128.")
    return value


def _ollama_options(brain: Brain) -> dict:
    """Load options sent on every Ollama call, warm-up included: Ollama reloads the model
    whenever these change, so warm-up and chat must agree."""
    return {"num_batch": brain.num_batch} if brain.num_batch else {}


@dataclass
class Shelf:
    brains: dict[str, Brain]
    boot_brain: str
    personal_allowed_cloud: frozenset
    usd_to_eur: float

    def get(self, name: str) -> Brain | None:
        return self.brains.get(name)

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
    brains = {name: _brain_from_entry(name, e or {}) for name, e in entries.items()}
    boot = cfg.get("boot_brain")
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
    return (brain.base_url or DEFAULT_OLLAMA_URL).rstrip("/")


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
