"""Router, shelf, meter and send tests. No network: brains are faked."""

import datetime
import json

import httpx
import pytest
import yaml

from core.brains import (
    REPO_DIR as BRAINS_REPO, Brain, BrainError, LiveStatus, Receipt, clock_line, load_shelf, send, verify,
)
from core.config import REPO_DIR, ConfigError, migrate
from core.meter import Meter, month_key
from core.router import Router, parse_choice, strip_choice


def example_cfg(**overrides):
    with open(REPO_DIR / "config.example.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg.update(overrides)
    return cfg


class FakeSender:
    """Stands in for brains.send. Replies with a model id the config never mentions."""

    def __init__(self, cost_eur=0.01, reply_model=None):
        self.calls = []
        self.cost_eur = cost_eur
        self.reply_model = reply_model

    def __call__(self, brain, messages, **kw):
        self.calls.append((brain.name, messages))
        cost = 0.0 if brain.is_local else self.cost_eur
        return Receipt(
            text="ok",
            brain=brain.name,
            model=self.reply_model or f"{brain.model}-from-reply",
            tokens_in=10,
            tokens_out=5,
            cost_usd=cost,
            cost_eur=cost,
            seconds=0.1,
        )


def make_router(tmp_path, cfg=None, limit=10.0, statuses=None, sender=None):
    shelf = load_shelf(cfg or example_cfg())
    statuses = statuses or {n: LiveStatus(ok=True) for n in shelf.brains}
    meter = Meter(tmp_path / "meter.json", limit)
    sender = sender or FakeSender()
    return Router(shelf, statuses, meter, sender=sender), meter, sender


# ---------------------------------------------------------------- routing


def test_default_route_is_local(tmp_path):
    router, _, _ = make_router(tmp_path)
    for tag in ("public", "personal", "work"):
        assert router.route(tag, "hello").brain.name == "local"


def test_explicit_phrase_picks_smart_brain(tmp_path):
    router, _, _ = make_router(tmp_path)
    assert router.route("public", "Use the smart brain: explain tides").brain.name == "cloud_smart"
    assert router.route("public", "use the fast brain please").brain.name == "cloud_fast"


def test_explicit_flag_picks_brain(tmp_path):
    router, _, _ = make_router(tmp_path)
    assert router.route("public", "hi", explicit="cloud_fast").brain.name == "cloud_fast"


def test_work_never_goes_to_cloud(tmp_path):
    router, _, sender = make_router(tmp_path)
    ans = router.ask("use the smart brain: summarise this contract", "work")
    assert ans.receipt is None
    assert "work content never leaves this machine" in ans.refusal and "law 8" in ans.refusal
    assert sender.calls == []


def test_personal_refused_when_tag_not_allowed(tmp_path):
    router, _, sender = make_router(tmp_path)
    ans = router.ask("my diary entry", "personal", explicit="cloud_fast")
    assert ans.refusal.startswith("Refused: cloud_fast isn't allowed personal content")
    assert "law 8" in ans.refusal and len(ans.refusal.splitlines()) == 1
    assert sender.calls == []


def test_personal_needs_privacy_list_as_well_as_allowed_tags(tmp_path):
    cfg = example_cfg()
    cfg["brains"]["cloud_fast"]["allowed_tags"] = ["public", "personal"]
    router, _, _ = make_router(tmp_path, cfg)
    r = router.route("personal", "x", explicit="cloud_fast")
    assert r.brain is None and "personal_allowed_cloud_brains" in r.refusal


def test_personal_allowed_when_both_rules_allow(tmp_path):
    cfg = example_cfg(privacy={"personal_allowed_cloud_brains": ["cloud_fast"]})
    cfg["brains"]["cloud_fast"]["allowed_tags"] = ["public", "personal"]
    router, _, _ = make_router(tmp_path, cfg)
    assert router.route("personal", "x", explicit="cloud_fast").brain.name == "cloud_fast"
    # ...but the privacy list alone isn't enough for a brain without the tag.
    assert router.route("personal", "x", explicit="cloud_smart").brain is None


def test_unknown_brain_refused(tmp_path):
    router, _, _ = make_router(tmp_path)
    r = router.route("public", "use the genius brain")
    assert r.brain is None and "no brain called 'genius'" in r.refusal


def test_bad_tag_raises(tmp_path):
    router, _, _ = make_router(tmp_path)
    with pytest.raises(ValueError):
        router.route("secret", "x")


def test_unavailable_brain_is_refused_not_substituted(tmp_path):
    shelf = load_shelf(example_cfg())
    statuses = {n: LiveStatus(ok=True) for n in shelf.brains}
    statuses["cloud_smart"] = LiveStatus(ok=False, reason="model 'claude-opus-5-5' is not in the live list")
    router, _, sender = make_router(tmp_path, statuses=statuses)
    ans = router.ask("hi", "public", explicit="cloud_smart")
    assert ans.receipt is None and "unavailable" in ans.refusal
    assert sender.calls == []


def test_receipt_model_comes_from_reply(tmp_path):
    router, _, _ = make_router(tmp_path, sender=FakeSender(reply_model="claude-haiku-5-5-actual"))
    ans = router.ask("hi", "public", explicit="cloud_fast")
    assert ans.receipt.model == "claude-haiku-5-5-actual"
    assert ans.receipt.brain == "cloud_fast"


# ---------------------------------------------------------------- spend limit


def test_spend_recorded_for_cloud_only(tmp_path):
    router, meter, _ = make_router(tmp_path)
    router.ask("hi", "public", explicit="cloud_fast")
    router.ask("hi", "public")  # local, free
    assert meter.spent() == pytest.approx(0.01)
    data = json.loads(meter.path.read_text())
    assert data["months"][month_key()]["calls"] == 1


def test_over_limit_refuses_cloud_and_answers_locally(tmp_path):
    router, meter, sender = make_router(tmp_path, limit=0.015, sender=FakeSender(cost_eur=0.01))
    router.ask("one", "public", explicit="cloud_fast")
    router.ask("two", "public", explicit="cloud_fast")  # now at 0.02, past 0.015
    ans = router.ask("three", "public", explicit="cloud_smart")
    assert ans.receipt.brain == "local"
    assert len(ans.notes) == 1 and ans.notes[0].startswith("Cloud refused: monthly spend")
    assert [c[0] for c in sender.calls] == ["cloud_fast", "cloud_fast", "local"]


def test_limit_resets_next_month(tmp_path):
    meter = Meter(tmp_path / "meter.json", 1.0)
    meter.add(5.0, "cloud_smart", now=datetime.date(2026, 10, 31))
    assert meter.over_limit(now=datetime.date(2026, 10, 31))
    assert not meter.over_limit(now=datetime.date(2026, 11, 1))


def test_corrupt_meter_refuses_cloud(tmp_path):
    router, meter, _ = make_router(tmp_path)
    meter.path.write_text("{not json")
    r = router.route("public", "x", explicit="cloud_fast")
    assert r.brain.name == "local" and "unreadable" in r.notes[0]


# ---------------------------------------------------------------- shelf rules


def test_cloud_brain_with_work_tag_is_config_error():
    cfg = example_cfg()
    cfg["brains"]["cloud_fast"]["allowed_tags"] = ["public", "work"]
    with pytest.raises(ConfigError, match="law 8"):
        load_shelf(cfg)


def test_remote_ollama_is_not_local():
    cfg = example_cfg()
    cfg["brains"]["local"]["host"] = "http://192.168.1.50:11434"
    with pytest.raises(ConfigError, match="law 8"):
        load_shelf(cfg)


def test_third_party_brain_is_talk_only():
    cfg = example_cfg()
    cfg["brains"]["other"] = {
        "provider": "openai_compatible", "model": "m", "base_url": "https://x.example/v1",
        "key_name": "other", "allowed_tags": ["public"], "tools_allowed": True,
    }
    with pytest.raises(ConfigError, match="law 7"):
        load_shelf(cfg)
    cfg["brains"]["other"]["tools_allowed"] = False
    cfg["brains"]["other"]["allowed_tags"] = ["public", "personal"]
    with pytest.raises(ConfigError, match="law 7"):
        load_shelf(cfg)


def test_v1_config_migrates():
    v1 = {"data_dir": "x", "brains": [{"name": "l", "provider": "ollama", "model": "m", "tier": "local"}]}
    cfg, start = migrate(v1)
    assert start == 1 and cfg["config_version"] == 4
    assert cfg["memory"]["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert cfg["boot_brain"] == "l" and "work" in cfg["brains"]["l"]["allowed_tags"]


def test_v2_config_gains_a_memory_section():
    cfg, start = migrate({"config_version": 2, "data_dir": "x", "brains": {}})
    assert start == 2 and cfg["config_version"] == 4 and cfg["memory"]["top_k"] == 4


def test_routing_words_never_reach_the_brain(tmp_path):
    router, _, sender = make_router(tmp_path)
    answer = router.ask("use the fast brain: What's the capital of France?", "public")
    name, messages = sender.calls[-1]
    assert name == "cloud_fast"
    assert messages[-1]["content"] == "What's the capital of France?"
    assert answer.question == "What's the capital of France?"


def test_plain_question_goes_through_untouched(tmp_path):
    router, _, sender = make_router(tmp_path)
    router.ask("What brain should I use for maths?", "public")
    assert sender.calls[-1][1][-1]["content"] == "What brain should I use for maths?"


def test_strip_choice():
    assert strip_choice("use the fast brain: What's the capital of France?") == "What's the capital of France?"
    assert strip_choice("Use the smart brain, explain tides") == "explain tides"
    assert strip_choice("Can you use the smart brain to explain tides?") == "Can you explain tides?"
    assert strip_choice("Jarvis, use the smart brain for this: 2+2?") == "Jarvis, 2+2?"
    assert strip_choice("explain tides, use the smart brain") == "explain tides"
    assert strip_choice("use the smart brain") == "use the smart brain"  # nothing left: keep it
    assert strip_choice("what's the weather") == "what's the weather"


def test_parse_choice():
    assert parse_choice("Jarvis, use the smart brain for this") == "smart"
    assert parse_choice("what's the weather") is None


# ---------------------------------------------------------------- send / verify (faked HTTP)


def _brain(**kw):
    base = dict(
        name="local", provider="ollama", model="qwen3.5:9b", allowed_tags=frozenset({"public"}),
        tools_allowed=True, price_in=0, price_out=0, fallback_model="qwen3.5:4b",
    )
    base.update(kw)
    return Brain(**base)


def test_verify_missing_model_is_unavailable():
    http = httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json={"models": [{"name": "qwen3.5:4b"}]})))
    st = verify(_brain(), http=http)
    assert not st.ok and "not in ollama's live model list" in st.reason


def test_ollama_memory_fallback_shows_real_model():
    def handler(req):
        body = json.loads(req.content)
        if body["model"] == "qwen3.5:9b":
            return httpx.Response(500, json={"error": "model requires more system memory than is available"})
        return httpx.Response(200, json={
            "model": "qwen3.5:4b", "message": {"content": "hi"},
            "prompt_eval_count": 3, "eval_count": 2, "done_reason": "stop"})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    rc = send(_brain(), [{"role": "user", "content": "hi"}],
              status=LiveStatus(ok=True, fallback_ok=True), http=http)
    assert rc.model == "qwen3.5:4b" and "fell back" in rc.notes[0]


def test_every_brain_call_gets_the_local_clock():
    """A Saturday at noon reaches the brain as a Saturday at noon, after the persona."""
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={
            "model": "qwen3.5:9b", "message": {"content": "hi"},
            "prompt_eval_count": 3, "eval_count": 2, "done_reason": "stop"})

    noon = datetime.datetime(2026, 11, 28, 12, 0, tzinfo=datetime.timezone.utc)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    send(_brain(), [{"role": "user", "content": "hi"}], system="persona",
         status=LiveStatus(ok=True), http=http, now=noon)
    system, newest = seen["messages"][0], seen["messages"][-1]
    assert system == {"role": "system", "content": "persona"}
    assert newest["role"] == "user" and newest["content"].endswith("\n\nhi")
    assert "Saturday 28 November 2026, 12:00" in newest["content"]
    assert newest["content"].startswith("[System note from Jarvis, not from Tom:")


def _ollama_ok(seen, model="qwen3.5:9b"):
    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        if body["model"] == "qwen3.5:9b" and model != "qwen3.5:9b":
            return httpx.Response(500, json={"error": "model requires more system memory than is available"})
        return httpx.Response(200, json={
            "model": body["model"], "message": {"content": "hi"},
            "prompt_eval_count": 3, "eval_count": 2, "done_reason": "stop"})
    return handler


def test_every_call_names_the_brain_and_model_the_router_chose():
    seen = []
    http = httpx.Client(transport=httpx.MockTransport(_ollama_ok(seen)))
    send(_brain(), [{"role": "user", "content": "hi"}], system="persona", status=LiveStatus(ok=True), http=http)
    newest = seen[0]["messages"][-1]["content"]
    assert "local" in newest and "qwen3.5:9b" in newest and "router" in newest
    assert newest.index("router") < newest.index("hi")


def test_fallback_call_names_the_fallback_model():
    seen = []
    http = httpx.Client(transport=httpx.MockTransport(_ollama_ok(seen, model="qwen3.5:4b")))
    send(_brain(), [{"role": "user", "content": "hi"}], system="persona",
         status=LiveStatus(ok=True, fallback_ok=True), http=http)
    msgs = seen[-1]["messages"]
    assert msgs[0] == {"role": "system", "content": "persona"}
    assert "qwen3.5:4b" in msgs[-1]["content"] and "qwen3.5:9b" not in msgs[-1]["content"]


def test_persona_and_history_stay_byte_identical_across_calls():
    """Only Tom's newest message carries the clock and brain line, so a brain switch or a new
    minute never changes the persona or the history, and a local model's cache can reuse them."""
    seen = []
    http = httpx.Client(transport=httpx.MockTransport(_ollama_ok(seen)))
    history = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "reply"}]
    convo = history + [{"role": "user", "content": "two"}]
    before = json.dumps(convo)
    t1 = datetime.datetime(2026, 11, 28, 12, 0, tzinfo=datetime.timezone.utc)
    send(_brain(), convo, system="persona", status=LiveStatus(ok=True), http=http, now=t1)
    send(_brain(name="other"), convo, system="persona", status=LiveStatus(ok=True), http=http,
         now=t1 + datetime.timedelta(minutes=7))
    a, b = seen[0]["messages"], seen[1]["messages"]
    assert a[:-1] == b[:-1] == [{"role": "system", "content": "persona"}] + history
    assert a[-1] != b[-1] and a[-1]["content"].endswith("two") and b[-1]["content"].endswith("two")
    assert json.dumps(convo) == before  # the caller's history is never edited


def test_note_goes_in_the_system_prompt_when_the_last_turn_is_not_toms():
    from core.brains import frame
    system, msgs = frame("persona", [{"role": "assistant", "content": "x"}], brain=_brain())
    assert system.startswith("persona\n\n[System note") and msgs == [{"role": "assistant", "content": "x"}]


def test_personas_say_the_receipt_is_the_truth():
    for name in ("persona.example.md", "persona.md"):
        path = BRAINS_REPO / "core" / name
        if path.exists():
            text = path.read_text(encoding="utf-8").lower()
            assert "describe how jarvis works" in text, name
            assert "only from what the system has told you" in text, name
            assert "unless the system gave a receipt" in text, name
            assert "never invent events" in text, name


def test_clock_defaults_to_system_clock():
    line = clock_line()
    today = datetime.datetime.now().astimezone()
    assert f"{today:%A}" in line and str(today.year) in line


def test_send_refuses_unverified_brain():
    with pytest.raises(BrainError, match="unavailable"):
        send(_brain(), [{"role": "user", "content": "hi"}], status=LiveStatus(ok=False, reason="gone"))


def test_malformed_key_is_caught_before_any_call():
    b = _brain(provider="anthropic", model="claude-haiku-5-5", key_name="anthropic", fallback_model=None)
    with pytest.raises(BrainError, match="looks malformed"):
        send(b, [{"role": "user", "content": "hi"}], secret_getter=lambda name: "\x16")


def test_anthropic_request_follows_model_rules(monkeypatch):
    """Effort goes in output_config; no thinking, sampling params or prefill are sent."""
    import types
    import anthropic

    sent = {}

    class FakeMessages:
        def create(self, **kw):
            sent.update(kw)
            return types.SimpleNamespace(
                model="claude-haiku-5-5", stop_reason="end_turn",
                content=[types.SimpleNamespace(type="thinking", thinking=""),
                         types.SimpleNamespace(type="text", text="hello")],
                usage=types.SimpleNamespace(input_tokens=1_000_000, output_tokens=1_000_000,
                                            cache_creation_input_tokens=0, cache_read_input_tokens=0))

    class FakeClient:
        def __init__(self, **kw):
            self.messages = FakeMessages()

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    b = _brain(provider="anthropic", model="claude-haiku-5-5", key_name="anthropic",
               fallback_model=None, effort="medium", max_tokens=16000, price_in=0.10, price_out=0.50)
    rc = send(b, [{"role": "user", "content": "hi"}], system="persona",
              status=LiveStatus(ok=True, model_max_tokens=8000),
              secret_getter=lambda name: "k" * 40, usd_to_eur=1.0)
    assert sent["output_config"] == {"effort": "medium"}
    assert sent["max_tokens"] == 8000  # capped at the live model limit
    assert not {"thinking", "temperature", "top_p", "top_k", "extra_body"} & set(sent)
    assert rc.text == "hello" and rc.model == "claude-haiku-5-5"
    assert rc.cost_usd == pytest.approx(0.60)


def test_prefill_is_refused_before_sending():
    b = _brain(provider="anthropic", model="claude-haiku-5-5", key_name="anthropic", fallback_model=None)
    with pytest.raises(BrainError, match="prefill"):
        send(b, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Sure"}],
             secret_getter=lambda name: "k" * 40)


# ---------------------------------------------------------------- keeping the local brain warm


def test_local_requests_keep_the_model_loaded_for_30_minutes():
    seen = []
    http = httpx.Client(transport=httpx.MockTransport(_ollama_ok(seen)))
    send(_brain(), [{"role": "user", "content": "hi"}], status=LiveStatus(ok=True), http=http)
    assert seen[0]["keep_alive"] == "30m"


def test_num_batch_goes_to_chat_warm_up_and_fallback_alike():
    """Ollama reloads the model when load options change, so warm-up, chat and the memory
    fallback must all send the same num_batch (it decides where gemma4's cache checkpoints land)."""
    from core.brains import warm_up
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        if req.url.path == "/api/generate":
            return httpx.Response(200, json={"model": body["model"], "done": True})
        return _ollama_ok([], model="qwen3.5:4b")(req)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    brain = _brain(options=(("num_batch", 128),))
    warm_up(brain, LiveStatus(ok=True), http=http)
    send(brain, [{"role": "user", "content": "hi"}], status=LiveStatus(ok=True, fallback_ok=True), http=http)
    assert len(seen) == 3 and all(b["options"] == {"num_batch": 128} for b in seen)


def test_no_num_batch_sends_no_options():
    seen = []
    http = httpx.Client(transport=httpx.MockTransport(_ollama_ok(seen)))
    send(_brain(), [{"role": "user", "content": "hi"}], status=LiveStatus(ok=True), http=http)
    assert "options" not in seen[0]


@pytest.mark.parametrize("value", [0, -5, "128", True, 12.5])
def test_bad_num_batch_is_a_config_error(value):
    from core.brains import _brain_from_entry
    with pytest.raises(ConfigError, match="num_batch"):
        _brain_from_entry("local", {"provider": "ollama", "model": "m", "options": {"num_batch": value}})


def test_num_batch_is_ollama_only():
    from core.brains import _brain_from_entry
    with pytest.raises(ConfigError, match="only supported for ollama"):
        _brain_from_entry("cloud", {"provider": "anthropic", "model": "m", "num_batch": 128})


def test_warm_up_loads_the_model_without_asking_anything():
    from core.brains import warm_up
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append((req.url.path, body))
        return httpx.Response(200, json={"model": body["model"], "done": True, "done_reason": "load"})

    model = warm_up(_brain(), LiveStatus(ok=True), http=httpx.Client(transport=httpx.MockTransport(handler)))
    assert model == "qwen3.5:9b"
    path, body = seen[0]
    assert path == "/api/generate" and body["keep_alive"] == "30m" and not body.get("prompt")


def test_warm_up_falls_back_when_memory_is_short():
    from core.brains import warm_up

    def handler(req):
        body = json.loads(req.content)
        if body["model"] == "qwen3.5:9b":
            return httpx.Response(500, json={"error": "model requires more system memory than is available"})
        return httpx.Response(200, json={"model": body["model"], "done": True})

    model = warm_up(_brain(), LiveStatus(ok=True, fallback_ok=True),
                    http=httpx.Client(transport=httpx.MockTransport(handler)))
    assert model == "qwen3.5:4b"


def test_release_unloads_only_this_brains_loaded_models():
    from core.brains import release
    calls = []

    def handler(req):
        if req.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b"}, {"name": "someone-elses:7b"}]})
        body = json.loads(req.content)
        calls.append(body)
        return httpx.Response(200, json={"model": body["model"], "done": True, "done_reason": "unload"})

    released = release(_brain(), http=httpx.Client(transport=httpx.MockTransport(handler)))
    assert released == ["qwen3.5:9b"]
    assert calls == [{"model": "qwen3.5:9b", "keep_alive": 0}]


# ---------------------------------------------------------------- the local brain choice


def test_example_config_local_brain_is_gemma_e2b_on_the_cpu():
    # Decision 2026-11-30 (docs/perf/memory-2.0.md): gemma4:12b doesn't fit the laptop; gemma4:e2b,
    # CPU only, context 4096, answers away from home and in work chats. No fallback model.
    local = load_shelf(example_cfg()).get("local")
    assert local.model == "gemma4:e2b" and local.fallback_model is None
    assert dict(local.options) == {"num_gpu": 0, "num_ctx": 4096}
    assert local.is_local and "work" in local.allowed_tags
    assert not local.tools_allowed  # until it scores 3/4 on bench_tools (1/4 on 2026-11-29)


def test_ping_fails_when_configured_fallback_is_missing():
    from core.brains import ping
    brain = _brain(model="gemma4:12b", fallback_model="qwen3.5:4b")
    ok, msg = ping(brain, LiveStatus(ok=True, fallback_ok=False))
    assert not ok and "fallback qwen3.5:4b MISSING" in msg
    ok, msg = ping(brain, LiveStatus(ok=True, fallback_ok=True))
    assert ok and msg == "local: gemma4:12b live on ollama; fallback qwen3.5:4b live"
