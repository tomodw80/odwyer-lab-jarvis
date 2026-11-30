"""Config v4: brain options, a switched-off home brain, and law 8 for brains on other hosts.

A brain on any host but this laptop is off the laptop: work never goes there, whatever
config.yaml says; personal only if privacy.personal_allowed_cloud_brains names it. No network:
Ollama is faked with httpx.MockTransport.
"""

import json

import httpx
import pytest
import yaml

from core.brains import (
    Brain, LiveStatus, Receipt, _brain_from_entry, check_options, load_shelf, send, verify_shelf, warm_up,
)
from core.config import REPO_DIR, ConfigError, load_config, migrate
from core.meter import Meter
from core.router import Router

HOME = "http://192.168.1.20:11434"


def example_cfg():
    with open(REPO_DIR / "config.example.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def home_on(cfg, tags=("public", "personal"), host=HOME):
    cfg["brains"]["home"].update(enabled=True, host=host, model="qwen3.5:27b", allowed_tags=list(tags))
    return cfg


class Sender:
    def __init__(self):
        self.calls = []

    def __call__(self, brain, messages, **kw):
        self.calls.append(brain.name)
        return Receipt(text="ok", brain=brain.name, model=f"{brain.model}-reply", tokens_in=1, tokens_out=1,
                       cost_usd=0.0, cost_eur=0.0, seconds=0.1)


def router_for(tmp_path, shelf, limit=10.0):
    sender = Sender()
    statuses = {n: LiveStatus(ok=True) for n in shelf.brains}
    return Router(shelf, statuses, Meter(tmp_path / "meter.json", limit), sender=sender), sender


def forged_home(**kw):
    """A home brain built straight in code, skipping every config check: what a hand-edited
    config.yaml would produce if the loader missed it."""
    base = dict(name="home", provider="ollama", model="qwen3.5:27b",
                allowed_tags=frozenset({"public", "personal", "work"}), tools_allowed=True,
                price_in=0, price_out=0, base_url=HOME)
    base.update(kw)
    return Brain(**base)


# ---------------------------------------------------------------- config version 4


def test_v3_config_upgrades_to_v4_keeping_the_model():
    v3 = {"config_version": 3, "data_dir": "x", "boot_brain": "local", "brains": {
        "local": {"provider": "ollama", "model": "gemma4:12b", "num_batch": 128,
                  "allowed_tags": ["public", "personal", "work"]},
        "lan": {"provider": "ollama", "model": "m", "base_url": HOME, "allowed_tags": ["public"]},
        "cloud": {"provider": "anthropic", "model": "c", "key_name": "k", "allowed_tags": ["public"]},
    }}
    cfg, start = migrate(v3)
    assert start == 3 and cfg["config_version"] == 4
    local, lan, cloud = (cfg["brains"][n] for n in ("local", "lan", "cloud"))
    assert local["model"] == "gemma4:12b"  # a migration never changes which model answers (law 3)
    assert local["options"] == {"num_batch": 128} and "num_batch" not in local
    assert lan["host"] == HOME and "base_url" not in lan
    assert cloud == v3["brains"]["cloud"]
    shelf = load_shelf(cfg)
    assert shelf.get("local").num_batch == 128 and not shelf.get("lan").is_local


def test_toms_config_file_loads_whatever_version_it_is():
    cfg = load_config(REPO_DIR / "config.yaml") if (REPO_DIR / "config.yaml").exists() else example_cfg()
    assert load_shelf(cfg).boot.is_local


def test_example_config_is_version_4():
    assert example_cfg()["config_version"] == 4


# ---------------------------------------------------------------- options


def test_example_shelf_local_and_qwen_are_cpu_only():
    shelf = load_shelf(example_cfg())
    for name, model in (("local", "gemma4:e2b"), ("local_qwen", "qwen3.5:4b")):
        b = shelf.get(name)
        assert b.model == model and b.is_local and dict(b.options) == {"num_gpu": 0, "num_ctx": 4096}
    assert shelf.find("qwen").name == "local_qwen"


def test_options_go_to_chat_and_warm_up_alike():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        if req.url.path == "/api/generate":
            return httpx.Response(200, json={"model": body["model"], "done": True})
        return httpx.Response(200, json={"model": body["model"], "message": {"content": "hi"},
                                          "prompt_eval_count": 1, "eval_count": 1})

    brain = load_shelf(example_cfg()).get("local")
    http = httpx.Client(transport=httpx.MockTransport(handler))
    warm_up(brain, LiveStatus(ok=True), http=http)
    send(brain, [{"role": "user", "content": "hi"}], status=LiveStatus(ok=True), http=http)
    assert [b["options"] for b in seen] == [{"num_gpu": 0, "num_ctx": 4096}] * 2


@pytest.mark.parametrize("options, words", [
    ({"num_gpu": -1}, "num_gpu must be a whole number of at least 0"),
    ({"num_ctx": 100}, "num_ctx must be a whole number of at least 512"),
    ({"num_ctx": "4096"}, "num_ctx must be a whole number"),
    ({"num_gpu": True}, "num_gpu must be a whole number"),
    ({"num_thread": 4}, "num_thread isn't supported"),
    ({"num_ctx": 1024, "num_batch": 2048}, "num_batch can't be bigger than num_ctx"),
    ([0, 4096], "must be a mapping"),
])
def test_bad_options_are_config_errors(options, words):
    with pytest.raises(ConfigError, match=words):
        _brain_from_entry("local", {"provider": "ollama", "model": "m", "options": options})


@pytest.mark.parametrize("key", ["host", "options"])
def test_host_and_options_are_ollama_only(key):
    with pytest.raises(ConfigError, match="only supported for ollama"):
        _brain_from_entry("c", {"provider": "anthropic", "model": "m", key: {} if key == "options" else HOME})


def test_old_spellings_are_explained_not_ignored():
    with pytest.raises(ConfigError, match="host, not base_url"):
        _brain_from_entry("l", {"provider": "ollama", "model": "m", "base_url": HOME})
    with pytest.raises(ConfigError, match="under options"):
        _brain_from_entry("l", {"provider": "ollama", "model": "m", "num_batch": 128})


@pytest.mark.parametrize("host", ["192.168.1.20:11434", "ftp://192.168.1.20", "http://", "http://h:port"])
def test_malformed_host_is_a_config_error(host):
    with pytest.raises(ConfigError, match="host must look like"):
        _brain_from_entry("l", {"provider": "ollama", "model": "m", "host": host})


# ---------------------------------------------------------------- preflight: options checked, model not loaded


def _show(seen, context=131072, status=200):
    def handler(req):
        seen.append((req.method, req.url.path, json.loads(req.content or b"{}")))
        if status != 200:
            return httpx.Response(status, json={"error": "model not found"})
        return httpx.Response(200, json={"model_info": {"general.architecture": "gemma4",
                                                        "gemma4.context_length": context,
                                                        "gemma4.block_count": 35}})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_check_options_reads_details_and_never_loads():
    seen = []
    ok, msg = check_options(load_shelf(example_cfg()).get("local"), http=_show(seen))
    assert ok and msg == "local: gemma4:e2b options valid (num_ctx 4096, num_gpu 0), not loaded"
    assert [(m, p) for m, p, _ in seen] == [("POST", "/api/show")]  # never /api/generate or /api/chat


def test_check_options_fails_when_context_is_too_long_or_model_missing():
    brain = load_shelf(example_cfg()).get("local")
    ok, msg = check_options(brain, http=_show([], context=2048))
    assert not ok and "num_ctx 4096 is more than gemma4:e2b was trained for (2048)" in msg
    ok, msg = check_options(brain, http=_show([], status=404))
    assert not ok and "no details for gemma4:e2b" in msg


# ---------------------------------------------------------------- the switched-off home brain


def test_home_brain_ships_switched_off_with_a_blank_host():
    shelf = load_shelf(example_cfg())
    assert "home" not in shelf.brains and "home" in shelf.disabled
    home = shelf.disabled["home"]
    assert home.base_url == "" and not home.is_local and "work" not in home.allowed_tags


def test_a_switched_off_brain_is_never_checked(tmp_path):
    asked = []
    http = httpx.Client(transport=httpx.MockTransport(
        lambda req: asked.append(str(req.url)) or httpx.Response(200, json={"models": []})))
    statuses = verify_shelf(load_shelf(example_cfg()), http=http, secret_getter=lambda k: "x" * 40)
    assert "home" not in statuses and not any("192.168" in u for u in asked)


def test_asking_for_the_home_brain_while_it_is_off_is_refused(tmp_path):
    router, sender = router_for(tmp_path, load_shelf(example_cfg()))
    ans = router.ask("use the home brain: hello", "public")
    assert ans.receipt is None and ans.refusal == "Refused: the home brain is switched off in config.yaml."
    assert sender.calls == []


def test_switching_home_on_needs_a_host():
    cfg = example_cfg()
    cfg["brains"]["home"].update(enabled=True, model="qwen3.5:27b")
    with pytest.raises(ConfigError, match="host is blank"):
        load_shelf(cfg)


def test_switching_home_on_needs_no_code_changes(tmp_path):
    shelf = load_shelf(home_on(example_cfg()))
    home = shelf.get("home")
    assert home.base_url == HOME and not home.is_local and shelf.find("home") is home
    router, sender = router_for(tmp_path, shelf)
    assert router.ask("use the home brain: what's a heat pump?", "public").receipt.brain == "home"


def test_boot_brain_cannot_be_switched_off():
    cfg = example_cfg()
    cfg["brains"]["local"]["enabled"] = False
    with pytest.raises(ConfigError, match="switched off"):
        load_shelf(cfg)


def test_boot_brain_cannot_be_on_another_host():
    cfg = home_on(example_cfg())
    cfg["boot_brain"] = "home"
    with pytest.raises(ConfigError, match="must be a local brain"):
        load_shelf(cfg)


def test_only_the_boot_brain_loads_at_startup():
    from core.server import startup_brains
    shelf = load_shelf(home_on(example_cfg()))
    local, warm = startup_brains(shelf, {n: LiveStatus(ok=True) for n in shelf.brains})
    assert [b.name for b in local] == ["local", "local_qwen"]  # both released on Quit
    assert [b.name for b in warm] == ["local"]  # qwen and home are never loaded at startup


# ---------------------------------------------------------------- law 8: other hosts are off the laptop


@pytest.mark.parametrize("host", [
    HOME, "http://10.0.0.5:11434", "http://lenny.local:11434", "http://lenny:11434",
    "http://localhost.example.net:11434",      # starts with localhost, isn't it
    "http://127.0.0.1.nip.io:11434",          # resolves anywhere
    "http://127.0.0.1:11434@203.0.113.9:11434",  # the real host is after the @
    "http://0.0.0.0:11434", "https://ollama.example.com",
])
def test_any_other_host_is_off_the_laptop(host):
    brain = _brain_from_entry("home", {"provider": "ollama", "model": "m", "host": host, "allowed_tags": ["public"]})
    assert not brain.is_local


@pytest.mark.parametrize("host", ["http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"])
def test_only_this_laptop_is_local(host):
    assert _brain_from_entry("l", {"provider": "ollama", "model": "m", "host": host}).is_local


@pytest.mark.parametrize("enabled", [True, False])
def test_config_giving_another_host_work_is_refused(enabled):
    cfg = home_on(example_cfg(), tags=("public", "personal", "work"))
    cfg["brains"]["home"]["enabled"] = enabled
    with pytest.raises(ConfigError, match="work content is local-only \\(law 8\\).*isn't on this laptop"):
        load_shelf(cfg)


def test_blank_host_with_work_is_refused_even_switched_off():
    cfg = example_cfg()
    cfg["brains"]["home"]["allowed_tags"] = ["public", "work"]
    with pytest.raises(ConfigError, match="law 8"):
        load_shelf(cfg)


def test_hand_edited_config_yaml_cannot_send_work_home(tmp_path):
    """Someone edits config.yaml on disk to give the home box work content: Jarvis won't start."""
    cfg = home_on(example_cfg(), tags=("public", "personal", "work"))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="law 8"):
        load_shelf(load_config(path))


@pytest.mark.parametrize("how", ["phrase", "flag", "alias"])
def test_work_chat_is_never_routed_to_another_host(tmp_path, how):
    router, sender = router_for(tmp_path, load_shelf(home_on(example_cfg())))
    text, explicit = {"phrase": ("use the home brain: summarise this contract", None),
                      "flag": ("summarise this contract", "home"),
                      "alias": ("summarise this contract", "Home")}[how]
    ans = router.ask(text, "work", explicit=explicit)
    assert ans.receipt is None and "work content never leaves this machine" in ans.refusal
    assert sender.calls == []


def test_work_is_refused_even_for_a_forged_home_brain_that_lists_work(tmp_path):
    """Belt and braces: if a brain on another host somehow reached the shelf with work in its
    allowed_tags, the router still refuses, because it checks where the brain lives first."""
    shelf = load_shelf(example_cfg())
    shelf.brains["home"] = forged_home()
    router, sender = router_for(tmp_path, shelf)
    for host in (HOME, "", "http://localhost.example.net:11434"):
        shelf.brains["home"] = forged_home(base_url=host)
        ans = router.ask("summarise this contract", "work", explicit="home")
        assert ans.receipt is None and "law 8" in ans.refusal
    assert sender.calls == []


def test_work_is_refused_even_if_another_host_became_the_boot_brain(tmp_path):
    shelf = load_shelf(example_cfg())
    shelf.brains["local"] = forged_home(name="local")
    router, sender = router_for(tmp_path, shelf)
    ans = router.ask("summarise this contract", "work")
    assert ans.receipt is None and "law 8" in ans.refusal and sender.calls == []


def test_another_host_never_gets_work_notes_from_memory(tmp_path):
    seen = []

    def recall(question, tag, allowed):
        seen.append(allowed)
        return None, []

    shelf = load_shelf(home_on(example_cfg()))
    router, _ = router_for(tmp_path, shelf)
    router.recall = recall
    router.ask("hello", "public", explicit="home")
    assert seen == [frozenset({"public"})]  # personal isn't allowed either until the privacy list says so


# ---------------------------------------------------------------- personal: only if config allows


def test_personal_to_another_host_needs_the_privacy_list(tmp_path):
    cfg = home_on(example_cfg())
    router, sender = router_for(tmp_path, load_shelf(cfg))
    ans = router.ask("plan my week", "personal", explicit="home")
    assert ans.receipt is None and "privacy.personal_allowed_cloud_brains" in ans.refusal

    cfg["privacy"]["personal_allowed_cloud_brains"] = ["home"]
    router, sender = router_for(tmp_path, load_shelf(cfg))
    assert router.ask("plan my week", "personal", explicit="home").receipt.brain == "home"


def test_personal_needs_the_brains_own_tags_too(tmp_path):
    cfg = home_on(example_cfg(), tags=("public",))
    cfg["privacy"]["personal_allowed_cloud_brains"] = ["home"]
    router, _ = router_for(tmp_path, load_shelf(cfg))
    ans = router.ask("plan my week", "personal", explicit="home")
    assert ans.receipt is None and "isn't allowed personal content" in ans.refusal


def test_the_spend_limit_never_blocks_a_free_brain_at_home(tmp_path):
    shelf = load_shelf(home_on(example_cfg()))
    router, _ = router_for(tmp_path, shelf, limit=0.0)  # limit reached
    assert router.route("public", "hi", explicit="cloud_fast").brain.name == "local"  # cloud refused
    r = router.route("public", "hi", explicit="home")
    assert r.brain.name == "home" and r.notes == []
