from __future__ import annotations
import argparse
import grp
import pwd
import json
import os
import shutil
import subprocess
import time
import sys
from dataclasses import fields
from pathlib import Path
from . import __version__
from .config import Config
from .models import (
    all_models,
    info as model_info,
    installed as model_installed,
    install as model_install,
    remove as model_remove,
    path_for,
    register_custom,
    set_advanced,
    unregister_custom,
)
from .runtime import (
    installed as runtime_installed, install as runtime_install, binary as runtime_binary,
    lid_binary as runtime_lid_binary, ensure_lid_helper, cpu_acceleration_installed,
    cuda_build_valid, _compiled_backends,
)
from .paths import DATA_HOME, MODELS_DIR, CONFIG_FILE, ensure_dirs
from . import services
from . import tinyasr_runtime
from .state import read_state

LEGACY_USER_UNITS = Path.home() / ".config/systemd/user"
LEGACY_LOCAL_BIN = Path.home() / ".local/bin"


def migrate_legacy() -> None:
    ensure_dirs()
    was_running = services.active("voice-input.service")
    legacy_names = ("voice-input.service", "voice-input-asr.service", "voice-input-ydotool.service", "voice-input-llm.service")
    subprocess.run(["systemctl", "--user", "disable", "--now", *legacy_names], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for name in legacy_names:
        p = LEGACY_USER_UNITS / name
        if p.exists() or p.is_symlink():
            p.unlink(missing_ok=True)
            print(f"Removed legacy user unit: {p}")
        wants = LEGACY_USER_UNITS / "default.target.wants" / name
        if wants.is_symlink() or wants.exists():
            wants.unlink(missing_ok=True)

    for name in ("voice-input", "voice-input-cleanup"):
        p = LEGACY_LOCAL_BIN / name
        remove = False
        if p.is_symlink():
            try:
                target = p.resolve(strict=False)
            except OSError:
                target = None
            remove = bool(target and str(target).startswith(str(DATA_HOME)))
        elif p.is_file():
            try:
                head = p.read_text(encoding="utf-8", errors="ignore")[:8192]
            except OSError:
                head = ""
            remove = ("voice-input.py" in head or "Voice Input v8." in head or "voice-input-cleanup" in head)
        if remove:
            p.unlink(missing_ok=True)
            if name == "voice-input" and Path("/usr/bin/voice-inputctl").exists():
                p.symlink_to("/usr/bin/voice-inputctl")
                print(f"Replaced legacy launcher with RPM compatibility shim: {p}")
            else:
                print(f"Removed legacy launcher: {p}")

    services.daemon_reload()
    cfg = Config.load()
    if was_running and model_installed(cfg.model) and runtime_installed(cfg.backend):
        services.enable_start()
        print("Started RPM services using the migrated model/runtime.")


def in_input_group() -> bool:
    try:
        gid = grp.getgrnam("input").gr_gid
    except KeyError:
        return False
    return gid in os.getgroups() or os.getgid() == gid


def print_status(as_json=False):
    cfg = Config.load()
    try:
        mi = model_info(cfg.model)
        model_title = mi.title
        model_path = str(path_for(cfg.model))
        model_ok = model_installed(cfg.model)
    except ValueError:
        model_title = cfg.model or "No model selected"
        model_path = ""
        model_ok = False
    _runtime_ok = runtime_installed(cfg.backend)
    _runtime_path = str(runtime_binary(cfg.backend) or "")
    try:
        if getattr(model_info(cfg.model), "engine", "crispasr") == "tinyasr":
            _runtime_ok = tinyasr_runtime.installed()
            _runtime_path = str(tinyasr_runtime.shim_path()) if _runtime_ok else ""
    except ValueError:
        pass
    obj = {
        "version": __version__,
        "backend": cfg.backend,
        "model": cfg.model,
        "model_title": model_title,
        "model_installed": model_ok,
        "model_path": model_path,
        "runtime_installed": _runtime_ok,
        "runtime_path": _runtime_path,
        "threads": cfg.threads,
        "language": cfg.language,
        "hotkey": cfg.hotkey,
        "config": str(CONFIG_FILE),
        "input_group": in_input_group(),
        "services": {s: services.active(s) for s in services.SERVICES},
    }
    if as_json:
        print(json.dumps(obj, ensure_ascii=False, indent=2))
        return
    print(f"Voice Input {__version__}")
    print(f"Backend: {cfg.backend} ({'ready' if obj['runtime_installed'] else 'runtime missing'})")
    print(f"Model:   {model_title} ({'installed' if model_ok else 'not installed'})")
    print(f"Threads: {cfg.threads}; language={cfg.language}; hotkey={cfg.hotkey}")
    print("Services:")
    for s, active in obj["services"].items():
        print(f"  {'●' if active else '○'} {s}")
    if not obj["input_group"]:
        print("WARNING: current session is not in the 'input' group.")


def cmd_setup(args):
    ensure_dirs()
    migrate_legacy()
    cfg = Config.load()
    if args.backend:
        cfg.backend = args.backend
    if args.model:
        model_info(args.model)
        cfg.model = args.model
    if args.threads:
        cfg.threads = args.threads
    cfg.save()
    if args.model:
        try:
            if getattr(model_info(args.model), "engine", "crispasr") == "tinyasr":
                tinyasr_runtime.install()
            else:
                runtime_install(cfg.backend, jobs=args.jobs)
        except ValueError:
            runtime_install(cfg.backend, jobs=args.jobs)
    else:
        runtime_install(cfg.backend, jobs=args.jobs)
    if args.model:
        model_install(cfg.model)
    if not in_input_group():
        print("\nKeyboard access requires membership in the input group.")
        user = os.environ.get('USER') or pwd.getpwuid(os.getuid()).pw_name
        print(f"Run once: sudo usermod -aG input {user}")
        print("Then log out and log back in. The rest of setup will continue now.")
    services.enable_start()
    if services.ready():
        print(f"\nReady. Hold {cfg.hotkey} to record.")
    else:
        print("\nSetup incomplete: import, install and select a model in Voice Input.")
    print_status()


def cmd_backend(args):
    cfg = Config.load()
    if args.backend is None:
        print(cfg.backend); return
    if not runtime_installed(args.backend):
        if args.no_build:
            raise SystemExit(f"Runtime '{args.backend}' is not installed")
        runtime_install(args.backend, jobs=args.jobs)
    cfg.backend = args.backend
    cfg.save()
    services.restart()
    print(f"Backend switched to {args.backend}")


def cmd_model(args):
    cfg = Config.load()
    models = all_models()
    if args.action == "list":
        if not models:
            print("No models registered. Add a model from a Hugging Face or direct file URL.")
        for mid, m in models.items():
            flags = []
            if model_installed(mid): flags.append("installed")
            if cfg.model == mid: flags.append("selected")
            if m.custom: flags.append("custom")
            print(f"{mid:36} {m.approx_size:13} {m.title} {'[' + ', '.join(flags) + ']' if flags else ''}")
    elif args.action == "add":
        m = register_custom(
            args.url,
            title=args.name or "",
            repo_file=args.file or "",
            backend=args.model_backend or "auto",
            extra_args=args.extra_args or "",
            sha256=args.sha256 or "",
            engine=args.engine or "auto",
        )
        if args.json:
            print(json.dumps({"id": m.id, "title": m.title, "url": m.url, "size_bytes": m.size_bytes}, ensure_ascii=False))
        else:
            print(m.id)
    elif args.action == "configure":
        m = set_advanced(args.model_id, backend=args.model_backend or "auto", extra_args=args.extra_args or "")
        # Restart only when the changed model is the selected one AND the
        # service is actually running, not merely installed on disk.
        if cfg.model == args.model_id and services.active("voice-input.service"):
            services.restart()
        print(f"Updated {m.id}: backend={m.backend}; extra_args={m.extra_args or '(none)'}")
    elif args.action == "unregister":
        if cfg.model == args.model_id:
            raise SystemExit("Cannot unregister the selected model; select another model first")
        if model_installed(args.model_id) and not args.keep_file:
            model_remove(args.model_id)
        unregister_custom(args.model_id)
        print(f"Unregistered custom model: {args.model_id}")
    elif args.action == "install":
        model_info(args.model_id)
        model_install(args.model_id)
    elif args.action == "use":
        meta = model_info(args.model_id)
        if not model_installed(args.model_id):
            if args.no_download:
                raise SystemExit("Model is not installed")
            model_install(args.model_id)
        if getattr(meta, "engine", "crispasr") == "tinyasr" and not tinyasr_runtime.installed():
            tinyasr_runtime.install()
        cfg.model = args.model_id
        cfg.save()
        if services.ready():
            services.enable_start()
        else:
            services.stop()
            print("Selected model saved. Build the selected runtime before starting Voice Input.")
        print(f"Active model: {args.model_id}")
    elif args.action == "remove":
        model_info(args.model_id)
        if cfg.model == args.model_id and not args.force:
            raise SystemExit("Refusing to remove active model; switch models first or use --force")
        if cfg.model == args.model_id:
            services.stop()
            cfg.model = ""
            cfg.save()
        model_remove(args.model_id)


def cmd_runtime(args):
    if args.action == "ensure-lid":
        cfg = Config.load()
        backend = args.backend or cfg.backend
        p = ensure_lid_helper(backend, jobs=args.jobs)
        if not p:
            raise RuntimeError(f"crispasr-lid was not produced for {backend}")
        # Pre-warm the tiny Apache-2.0 CLD3 model (~440 KB) so the first PTT
        # request does not pay a network/download penalty.
        subprocess.run([str(p), "-m", "auto:cld3", "--quiet", "--text", "Привет мир"],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        print(f"Text-LID helper ready: {p}")
        return
    if args.action == "list":
        for b in ("cpu", "cuda"):
            print(f"{b:5} {'installed' if runtime_installed(b) else 'not installed'} {runtime_binary(b) or ''}")
        print(f"{'tinyasr':5} {'installed' if tinyasr_runtime.installed() else 'not installed'} {tinyasr_runtime.shim_path() if tinyasr_runtime.installed() else ''}")
    elif args.action == "install":
        if args.backend == "tinyasr":
            tinyasr_runtime.install(rebuild=args.rebuild)
            return
        cfg = Config.load()
        if args.backend == "cpu" and getattr(args, "cpu_acceleration", None):
            cfg.cpu_acceleration = args.cpu_acceleration
            cfg.save()
        was_active = args.backend == cfg.backend and (services.active("voice-input.service") or services.active("voice-input-asr.service"))
        runtime_install(args.backend, jobs=args.jobs, rebuild=args.rebuild)
        # If we replaced the runtime currently in use, restart the services so the
        # freshly built executable is loaded instead of the old mapped process.
        if args.rebuild and was_active:
            services.restart()
            print(f"Restarted Voice Input with rebuilt {args.backend} runtime")


def _parse_bool_value(key: str, value: str) -> bool:
    low = value.strip().lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    raise SystemExit(f"Invalid boolean for {key}: {value!r} (use true/false, 1/0, yes/no or on/off)")


def cmd_config(args):
    cfg = Config.load()
    if args.action == "show":
        print(CONFIG_FILE.read_text(encoding="utf-8")); return
    # Only dataclass fields are valid keys; hasattr() would also accept
    # methods such as save/load.
    if args.key not in {f.name for f in fields(cfg)}:
        raise SystemExit(f"Unknown config key: {args.key}")
    cur = getattr(cfg, args.key)
    val = args.value
    # bool must be checked before int: bool is a subclass of int.
    if isinstance(cur, bool):
        val = _parse_bool_value(args.key, val)
    elif isinstance(cur, int):
        try:
            val = int(val)
        except ValueError:
            raise SystemExit(f"Invalid integer for {args.key}: {val!r}")
    elif isinstance(cur, float):
        try:
            val = float(val)
        except ValueError:
            raise SystemExit(f"Invalid number for {args.key}: {val!r}")
    if args.key == "threads":
        lo, hi = 1, max(64, os.cpu_count() or 8)
        if not lo <= val <= hi:
            raise SystemExit(f"threads must be between {lo} and {hi}, got {val}")
    setattr(cfg, args.key, val)
    cfg.save()
    if args.restart:
        services.restart()
    print(f"{args.key} = {val}")


def _doctor_report() -> dict:
    cfg = Config.load()
    checks = []

    def add(check_id: str, title: str, status: str, detail: str = ""):
        checks.append({"id": check_id, "title": title, "status": status, "detail": detail})

    for exe in ("ffmpeg", "curl", "wl-copy", "ydotool", "notify-send", "systemctl"):
        path = shutil.which(exe)
        add(f"exe:{exe}", exe, "ok" if path else "error", path or "Executable not found")

    try:
        mi = model_info(cfg.model)
        mp = path_for(cfg.model)
        ok = model_installed(cfg.model)
        detail = f"{mi.title} · {mp}" if ok else f"{mi.title} is not downloaded"
    except ValueError:
        ok = False
        detail = f"Unknown model id: {cfg.model}" if cfg.model else "No model selected"
    add("model", "Selected model", "ok" if ok else ("error" if cfg.model else "warning"), detail)

    rb = runtime_binary(cfg.backend)
    runtime_ok = runtime_installed(cfg.backend)
    add("runtime", f"{cfg.backend.upper()} runtime", "ok" if runtime_ok else "error", str(rb or "Runtime not built"))
    if cfg.backend == "cuda":
        compiled = _compiled_backends(rb) if rb else set()
        add("active-runtime", "Active runtime", "ok" if runtime_ok else "error", "NVIDIA CUDA requested")
        add("compiled-backends", "Compiled backends", "ok" if "cuda" in compiled else "error", ", ".join(sorted(compiled)) or "unknown")
        add("cuda-backend", "CUDA backend", "ok" if "cuda" in compiled else "error", "available" if "cuda" in compiled else "missing from CrispASR binary")
    if not runtime_installed("cuda"):
        cuda_log = DATA_HOME / "runtime" / "build-cuda.log"
        if cuda_log.exists():
            try:
                tail = [x.strip() for x in cuda_log.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
                if tail:
                    add("cuda-build", "Last CUDA build", "warning", " | ".join(tail[-4:])[:900])
            except OSError:
                pass
    if cfg.backend == "cpu" and runtime_installed("cpu"):
        built_mode = cpu_acceleration_installed()
        wanted = cfg.cpu_acceleration
        detail = f"configured={wanted}; built={built_mode or 'unknown'}"
        add("cpu-acceleration", "CPU acceleration", "ok" if built_mode == wanted else "warning", detail)
    add("input-group", "Keyboard access", "ok" if in_input_group() else "warning", "Current session is in the input group" if in_input_group() else "Log out/in after: sudo usermod -aG input $USER")

    for unit in services.CORE_SERVICES:
        active = services.active(unit)
        add(f"service:{unit}", unit, "ok" if active else "warning", "running" if active else "not running")

    tray_active = services.active(services.TRAY_SERVICE)
    tray_detail = ("running" if tray_active else "not running") + (" · visible" if cfg.tray_visible else " · hidden by user")
    add("tray-service", services.TRAY_SERVICE, "ok" if tray_active else "warning", tray_detail)

    state = read_state()
    state_name = str(state.get("status") or "unknown")
    state_detail = str(state.get("detail") or "")
    state_error = str(state.get("error") or "")
    add("voice-state", "Voice input state", "error" if state_name == "error" else "ok", state_error or f"{state_name} · {state_detail}".strip(" ·"))
    last_error = str(state.get("last_error") or "").strip()
    if last_error:
        try:
            age = max(0, int(time.time() - float(state.get("last_error_at") or 0)))
            age_text = f"{age}s ago" if age < 120 else f"{age // 60}m ago"
        except Exception:
            age_text = "recently"
        add("last-error", "Last recognition error", "warning", f"{last_error} · {age_text}")

    # CrispASR exposes a local health endpoint while the resident server is up.
    health = subprocess.run(
        ["curl", "--silent", "--fail", "--max-time", "2", f"http://127.0.0.1:{cfg.asr_port}/health"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
    )
    add("asr-health", "ASR server health", "ok" if health.returncode == 0 else "warning", (health.stdout or health.stderr or "No response").strip()[:300])

    appindicator = False
    if shutil.which("gnome-extensions"):
        ext = subprocess.run(["gnome-extensions", "list", "--enabled"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False)
        text = (ext.stdout or "").lower()
        appindicator = "appindicator" in text or "statusnotifier" in text
    add("appindicator", "GNOME tray support", "ok" if appindicator else "warning", "AppIndicator/KStatusNotifier extension enabled" if appindicator else "Tray service can run, but GNOME needs an AppIndicator/KStatusNotifier extension to display it")

    j = subprocess.run(
        ["journalctl", "--user", "-u", "voice-input.service", "-u", "voice-input-asr.service", "--since", "-15 min", "-n", "60", "--no-pager", "-p", "warning"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
    )
    recent = [line for line in (j.stdout or "").splitlines() if line.strip() and "-- No entries --" not in line]
    errors = sum(1 for c in checks if c["status"] == "error")
    warnings = sum(1 for c in checks if c["status"] == "warning")
    return {
        "version": __version__,
        "summary": {"errors": errors, "warnings": warnings, "ok": len(checks) - errors - warnings},
        "checks": checks,
        "recent_logs": recent[-12:],
    }


def cmd_doctor(args):
    report = _doctor_report()
    if getattr(args, "json", False):
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for c in report["checks"]:
            prefix = {"ok": "OK  ", "warning": "WARN", "error": "ERR "}[c["status"]]
            print(f"{prefix} {c['title']}: {c['detail']}")
        if report["recent_logs"]:
            print("\nRecent warnings/errors:")
            for line in report["recent_logs"]:
                print("  " + line)
    return 1 if report["summary"]["errors"] else 0


def cmd_cleanup(args):
    old_whisper = [DATA_HOME / "whisper.cpp", MODELS_DIR / "ggml-large-v3-turbo.bin", MODELS_DIR / "ggml-large-v3.bin"]
    if args.target == "status":
        subprocess.run(["du", "-sh", str(DATA_HOME)], check=False)
        for p in old_whisper:
            if p.exists(): subprocess.run(["du", "-sh", str(p)], check=False)
        return
    if args.target == "old-whisper":
        for p in old_whisper:
            if p.is_dir(): shutil.rmtree(p)
            else: p.unlink(missing_ok=True)
        print("Old Voice Input Whisper files removed.")
    elif args.target == "runtime-cpu":
        p = DATA_HOME / "CrispASR/build-cpu"
        shutil.rmtree(p, ignore_errors=True); print(f"Removed {p}")
    elif args.target == "runtime-cuda":
        p = DATA_HOME / "CrispASR/build-cuda"
        shutil.rmtree(p, ignore_errors=True); print(f"Removed {p}")


def cmd_logs(args):
    unit = "voice-input-asr.service" if args.asr else "voice-input.service"
    os.execvp("journalctl", ["journalctl", "--user", "-u", unit, "-f"])


def build_parser():
    p = argparse.ArgumentParser(prog="voice-input", description="GNOME voice input with local ASR models")
    p.add_argument("--version", action="version", version=__version__)
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("setup"); s.add_argument("--backend", choices=["cpu","cuda"]); s.add_argument("--model"); s.add_argument("--threads", type=int); s.add_argument("--jobs", type=int); s.set_defaults(func=cmd_setup)
    s = sp.add_parser("status"); s.add_argument("--json", action="store_true"); s.set_defaults(func=lambda a: print_status(a.json))
    s = sp.add_parser("backend"); s.add_argument("backend", nargs="?", choices=["cpu","cuda"]); s.add_argument("--no-build", action="store_true"); s.add_argument("--jobs", type=int); s.set_defaults(func=cmd_backend)

    s = sp.add_parser("model"); msp=s.add_subparsers(dest="action", required=True)
    x=msp.add_parser("list"); x.set_defaults(func=cmd_model)
    x=msp.add_parser("add"); x.add_argument("url"); x.add_argument("--name"); x.add_argument("--file"); x.add_argument("--backend", dest="model_backend", default="auto"); x.add_argument("--extra-args", default=""); x.add_argument("--sha256"); x.add_argument("--engine", choices=["auto", "crispasr", "tinyasr"], default="auto"); x.add_argument("--json", action="store_true"); x.set_defaults(func=cmd_model)
    x=msp.add_parser("configure"); x.add_argument("model_id"); x.add_argument("--backend", dest="model_backend", default="auto"); x.add_argument("--extra-args", default=""); x.set_defaults(func=cmd_model)
    x=msp.add_parser("unregister"); x.add_argument("model_id"); x.add_argument("--keep-file", action="store_true"); x.set_defaults(func=cmd_model)
    x=msp.add_parser("install"); x.add_argument("model_id"); x.set_defaults(func=cmd_model)
    x=msp.add_parser("use"); x.add_argument("model_id"); x.add_argument("--no-download", action="store_true"); x.set_defaults(func=cmd_model)
    x=msp.add_parser("remove"); x.add_argument("model_id"); x.add_argument("--force", action="store_true"); x.set_defaults(func=cmd_model)

    s=sp.add_parser("runtime"); rsp=s.add_subparsers(dest="action", required=True)
    x=rsp.add_parser("list"); x.set_defaults(func=cmd_runtime)
    x=rsp.add_parser("install"); x.add_argument("backend", choices=["cpu","cuda","tinyasr"]); x.add_argument("--jobs", type=int); x.add_argument("--rebuild", action="store_true"); x.add_argument("--cpu-acceleration", choices=["native","openblas"]); x.set_defaults(func=cmd_runtime)
    x=rsp.add_parser("ensure-lid"); x.add_argument("backend", nargs="?", choices=["cpu","cuda"]); x.add_argument("--jobs", type=int); x.set_defaults(func=cmd_runtime)

    s=sp.add_parser("config"); csp=s.add_subparsers(dest="action", required=True)
    x=csp.add_parser("show"); x.set_defaults(func=cmd_config)
    x=csp.add_parser("set"); x.add_argument("key"); x.add_argument("value"); x.add_argument("--no-restart", dest="restart", action="store_false", default=True); x.set_defaults(func=cmd_config)

    for name, fn in (("start", lambda a: services.start()), ("stop", lambda a: services.stop()), ("restart", lambda a: services.restart())):
        s=sp.add_parser(name); s.set_defaults(func=fn)
    s=sp.add_parser("quit")
    def _quit(_a):
        cfg = Config.load(); cfg.tray_visible = False; cfg.save()
        services.quit_all(); services.stop_tray()
    s.set_defaults(func=_quit)
    s=sp.add_parser("doctor"); s.add_argument("--json", action="store_true"); s.set_defaults(func=cmd_doctor)
    s=sp.add_parser("logs"); s.add_argument("--asr", action="store_true"); s.set_defaults(func=cmd_logs)
    s=sp.add_parser("cleanup"); s.add_argument("target", nargs="?", default="status", choices=["status","old-whisper","runtime-cpu","runtime-cuda"]); s.set_defaults(func=cmd_cleanup)
    s=sp.add_parser("migrate-legacy"); s.set_defaults(func=lambda a: migrate_legacy())
    return p


def main() -> int:
    args = build_parser().parse_args()
    try:
        rv = args.func(args)
        return int(rv or 0)
    except subprocess.CalledProcessError as e:
        print(f"Command failed ({e.returncode}): {e.cmd}", file=sys.stderr)
        return e.returncode or 1
    except Exception as e:
        print(f"voice-input: {e}", file=sys.stderr)
        return 1
