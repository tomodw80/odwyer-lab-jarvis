"""Jarvis preflight checks.

Prints a tick or cross per check, ending with "N pass, N fail".
"""

import os
import sys
import subprocess
import datetime
from pathlib import Path


def check(label, ok, warn_only=False):
    """Record a check result. Returns (pass, fail, warn) counts tuple."""
    if ok:
        print(f"  [PASS] {label}")
        return (1, 0, 0)
    elif warn_only:
        print(f"  [WARN] {label}")
        return (0, 0, 1)
    else:
        print(f"  [FAIL] {label}")
        return (0, 1, 0)


def main():
    passed = 0
    failed = 0
    warned = 0

    repo_dir = Path(__file__).resolve().parent

    # 1. venv is Python 3.12
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    p, f, w = check(f"Python {version} in venv", version == "3.12")
    passed += p; failed += f; warned += w

    # 2. config.yaml loads
    config = None
    try:
        import yaml
        config_path = repo_dir / "config.yaml"
        with open(config_path) as fh:
            config = yaml.safe_load(fh)
        ok = config is not None and isinstance(config, dict)
    except Exception:
        ok = False
    p, f, w = check("config.yaml loads", ok)
    passed += p; failed += f; warned += w

    # 3. data_dir exists and is outside the repo
    data_dir_ok = False
    if config and "data_dir" in config:
        raw = config["data_dir"]
        expanded = Path(os.path.expandvars(raw)).resolve()
        if not expanded.exists():
            try:
                expanded.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
        # Check it exists and is outside the repo
        try:
            expanded.relative_to(repo_dir)
            data_dir_ok = False  # it's inside the repo — bad
        except ValueError:
            data_dir_ok = expanded.exists()  # outside repo — good if it exists
    p, f, w = check("data_dir exists and is outside repo", data_dir_ok)
    passed += p; failed += f; warned += w

    # 4. All .ps1 files are ASCII-only (Rule 18)
    ps1_ok = True
    for ps1 in repo_dir.glob("**/*.ps1"):
        try:
            raw = ps1.read_bytes()
            for i, byte in enumerate(raw):
                if byte > 127:
                    line_num = raw[:i].count(b"\n") + 1
                    print(f"       non-ASCII byte 0x{byte:02x} in {ps1.relative_to(repo_dir)}:{line_num}")
                    ps1_ok = False
                    break
        except Exception:
            ps1_ok = False
    p, f, w = check("All .ps1 files are ASCII-only", ps1_ok)
    passed += p; failed += f; warned += w

    # 5. gitleaks finds nothing in tracked files
    gitleaks_ok = False
    # Check if there are any commits yet
    has_commits = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True, timeout=5,
    ).returncode == 0
    if not has_commits:
        gitleaks_ok = True  # nothing to scan yet
    else:
        for cmd in [
            ["gitleaks", "git", "-s", str(repo_dir), "--no-banner"],
            [sys.executable, "-m", "pre_commit", "run", "gitleaks", "--all-files"],
        ]:
            try:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=60,
                    cwd=str(repo_dir),
                )
                gitleaks_ok = result.returncode == 0
                break
            except (FileNotFoundError, Exception):
                continue
    p, f, w = check("gitleaks finds no secrets in tracked files", gitleaks_ok)
    passed += p; failed += f; warned += w

    # 5. Ollama answers on localhost with at least one model
    ollama_ok = False
    try:
        import httpx
        resp = httpx.get("http://127.0.0.1:11434/api/tags", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            models = data.get("models", [])
            ollama_ok = len(models) > 0
    except Exception:
        pass
    p, f, w = check("Ollama running with at least one model", ollama_ok)
    passed += p; failed += f; warned += w

    # 5b. Every brain on the shelf answers: provider reachable, key accepted, model id live
    #     (law 3). Free: lists models, sends no prompt.
    try:
        sys.path.insert(0, str(repo_dir))
        from core.config import load_config
        from core.brains import check_options, load_shelf, verify_shelf, ping
        cfg = load_config(repo_dir / "config.yaml")
        if cfg.get("_migrated_from"):
            check(f"config.yaml is shape v{cfg['_migrated_from']}, migrated in memory; "
                  "update it from config.example.yaml", False, warn_only=True)
            warned += 1
        shelf = load_shelf(cfg)
        statuses = verify_shelf(shelf)
        for name, brain in shelf.brains.items():
            ok, msg = ping(brain, statuses[name])
            p, f, w = check(f"Brain {msg}", ok)
            passed += p; failed += f; warned += w
        # 5c. The local (boot) brain's load options suit its model. Reads the model's details
        #     with /api/show; nothing is loaded and nothing is asked.
        boot = shelf.boot
        if statuses[boot.name].ok:
            ok, msg = check_options(boot)
        else:
            ok, msg = False, f"{boot.name}: options not checked, the model isn't live"
        p, f, w = check(f"Brain options {msg}", ok)
        passed += p; failed += f; warned += w
        for name in shelf.disabled:
            print(f"  [OFF]  Brain {name}: switched off in config.yaml, not checked")
    except Exception as exc:
        p, f, w = check(f"Brain shelf loads ({type(exc).__name__}: {exc})", False)
        passed += p; failed += f; warned += w

    # 5c. The brakes: gate loaded, audit folder writable, kill switch hotkey registered (laws 5, 6, 12)
    audit = None
    try:
        sys.path.insert(0, str(repo_dir))
        from core.audit import AuditLog
        from core.config import data_dir as resolve_data_dir, load_config
        from core.gate import TIER_TABLE, Gate, Tier
        from core.killswitch import HOTKEY_LABEL, HotkeyListener, KillSwitch

        audit = AuditLog(resolve_data_dir(load_config(repo_dir / "config.yaml")) / "audit")
        gate = Gate(audit, switch=KillSwitch(releaser=lambda skip=frozenset(): 0))
        samples = ["payments.send", "files.delete_permanent", "windows.security_settings",
                   "browser.enter_password"]
        never_ok = all(gate.tier_of(s) is Tier.NEVER for s in samples)
        p, f, w = check(f"Gate loaded: {len(TIER_TABLE)} tool(s) in the tier table, NEVER rules active", never_ok)
    except Exception as exc:
        p, f, w = check(f"Gate loaded ({type(exc).__name__}: {exc})", False)
    passed += p; failed += f; warned += w

    audit_ok, audit_msg = False, "no data_dir"
    if audit is not None:
        try:
            audit.probe()
            audit_ok, audit_msg = True, str(audit.folder)
        except Exception as exc:
            audit_msg = str(exc)
    p, f, w = check(f"Audit folder writable ({audit_msg})", audit_ok)
    passed += p; failed += f; warned += w
    if audit_ok:
        chain_ok, chain_msg = audit.verify_day(datetime.date.today())
        p, f, w = check(f"Today's audit log hash chain: {chain_msg}", chain_ok, warn_only=True)
        passed += p; failed += f; warned += w

    try:
        listener = HotkeyListener(KillSwitch(releaser=lambda skip=frozenset(): 0))
        hk_ok = listener.start()
        listener.stop()
        hk_msg = f"Kill switch hotkey {HOTKEY_LABEL} registered" if hk_ok else f"Kill switch hotkey: {listener.error}"
    except Exception as exc:
        hk_ok, hk_msg = False, f"Kill switch hotkey ({type(exc).__name__}: {exc})"
    p, f, w = check(hk_msg, hk_ok)
    passed += p; failed += f; warned += w

    # Desktop app loads, and the core's websocket binds 127.0.0.1 and nothing else
    try:
        import asyncio
        import app.controller, app.link, app.tray, app.window  # noqa: F401
        from core.server import HOST, Server

        class _NoCore:
            def note(self, *a, **k):
                pass

        async def _bind():
            server = Server(_NoCore(), "p" * 43)
            await server.start()
            addrs = server.addresses
            await server.close()
            return addrs

        addrs = asyncio.run(_bind())
        ws_ok = bool(addrs) and all(a[0] == HOST for a in addrs)
        script_ok = (repo_dir / "scripts" / "run-jarvis.ps1").exists()
        ws_msg = (f"App loads, core websocket binds {HOST} only, scripts/run-jarvis.ps1 present"
                  if ws_ok and script_ok else f"App/websocket check: bound {addrs}, script {script_ok}")
        ws_ok = ws_ok and script_ok
    except Exception as exc:
        ws_ok, ws_msg = False, f"App/websocket check ({type(exc).__name__}: {exc})"
    p, f, w = check(ws_msg, ws_ok)
    passed += p; failed += f; warned += w

    # Memory: memory.db opens, the embedding model is on disk, and a capture round trip works
    # (written, found by the next search, forgotten, then not found). The round trip runs in a
    # throwaway folder with the real model, so Tom's notes are never touched.
    try:
        import tempfile
        from core import memory
        from core.config import data_dir as resolve_data_dir, load_config as _load
        cfg = _load(repo_dir / "config.yaml")
        vault = memory.from_config(cfg)
        notes, chunks = vault.counts()  # first open also moves any work rows into work/memory.db
        for db in (vault.db(), vault.work_db()):
            if db.execute("PRAGMA secure_delete").fetchone() != (1,):
                raise RuntimeError("secure_delete is off")
        vault.close()
        p, f, w = check(f"memory.db and work/memory.db open, secure_delete on ({notes} note(s), "
                        f"{chunks} chunk(s) indexed)", True)
    except Exception as exc:
        vault = None
        p, f, w = check(f"memory.db opens ({type(exc).__name__}: {exc})", False)
    passed += p; failed += f; warned += w

    model_ok = vault is not None and vault.embedder.present()
    model_name = vault.embedder.model_name if vault is not None else "?"
    p, f, w = check(f"Embedding model {model_name} present in data_dir/models (CPU, in-process)"
                    if model_ok else f"Embedding model {model_name} missing: run python -m core.memory download",
                    model_ok)
    passed += p; failed += f; warned += w

    trip_ok, trip_msg = False, "skipped: no embedding model"
    if model_ok:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                v = memory.Vault(tmp, vault.embedder, min_score=vault.min_score,
                                 recycler=lambda path: Path(path).unlink())
                fact = "the preflight parrot is called Polly"
                got = v.capture(fact, "personal")
                found = [h.note_id for h in v.search("what is the preflight parrot called", ["personal"])]
                v.forget(got.note_id, got.sha)
                after = [h.note_id for h in v.search("what is the preflight parrot called", ["personal"])]
                v.close()
                trip_ok = got.note_id in found and got.note_id not in after
                trip_msg = "remember, recall, forget, gone" if trip_ok else f"found {found}, after forget {after}"
        except Exception as exc:
            trip_msg = f"{type(exc).__name__}: {exc}"
    p, f, w = check(f"Memory capture round trip: {trip_msg}", trip_ok)
    passed += p; failed += f; warned += w

    # Galaxy: the star list for a personal chat builds from the real index (without saving),
    # every star has a place, no work star is in it, and no note text rides along.
    gal_ok, gal_msg = False, "no index"
    try:
        import json as _json
        from core import galaxy
        from core.memory import from_config as _vault
        gv = _vault(_load(repo_dir / "config.yaml"))
        msg = galaxy.galaxy_message(gv, "personal", persist=False)
        raw = _json.dumps(msg)
        texts = [t for (t,) in gv.db().execute("SELECT text FROM chunks")]
        leaks = sum(1 for t in texts if len(t) > 30 and t[:30] in raw)
        placed = all(isinstance(s["x"], float) and isinstance(s["y"], float) for s in msg["stars"])
        work = sum(1 for s in msg["stars"] if s["tag"] == "work")
        links = sum(1 for s in msg["stars"] if s["link"] is not None)
        gal_ok = placed and not leaks and not work and len(msg["stars"]) == gv.counts()[0] - \
            gv.work_db().execute("SELECT COUNT(*) FROM notes").fetchone()[0]
        gal_msg = (f"{len(msg['stars'])} star(s), {links} constellation line(s), no note text, no work stars"
                   if gal_ok else f"placed {placed}, text leaks {leaks}, work stars {work}")
        gv.close()
    except Exception as exc:
        gal_msg = f"{type(exc).__name__}: {exc}"
    p, f, w = check(f"Galaxy: {gal_msg}", gal_ok)
    passed += p; failed += f; warned += w

    # 6. keyring has an "anthropic" entry (warning only)
    keyring_ok = False
    try:
        import keyring as kr
        val = kr.get_password("jarvis", "anthropic")
        keyring_ok = val is not None
    except Exception:
        pass
    p, f, w = check("keyring has 'anthropic' entry", keyring_ok, warn_only=True)
    passed += p; failed += f; warned += w

    # 7. Anthropic key expiry within 7 days (warning only)
    expiry_ok = True
    if config and "anthropic_key_expires" in config:
        try:
            expiry = datetime.date.fromisoformat(str(config["anthropic_key_expires"]))
            days_left = (expiry - datetime.date.today()).days
            if days_left < 7:
                expiry_ok = False
        except Exception:
            expiry_ok = False
    p, f, w = check("Anthropic key not expiring within 7 days", expiry_ok, warn_only=True)
    passed += p; failed += f; warned += w

    print()
    print(f"{passed} pass, {failed} fail" + (f", {warned} warn" if warned else ""))
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
