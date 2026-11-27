from __future__ import annotations
import subprocess

CORE_SERVICES = ["voice-input-ydotool.service", "voice-input-asr.service", "voice-input.service"]
TRAY_SERVICE = "voice-input-tray.service"
SERVICES = CORE_SERVICES


def run_systemctl(*args, check=True):
    return subprocess.run(["systemctl", "--user", *args], check=check, text=True, capture_output=not check)


def daemon_reload():
    run_systemctl("daemon-reload")


def enable_start():
    daemon_reload()
    run_systemctl("enable", *CORE_SERVICES)
    run_systemctl("enable", TRAY_SERVICE, check=False)
    for s in CORE_SERVICES:
        run_systemctl("restart", s)
    run_systemctl("restart", TRAY_SERVICE, check=False)


def start():
    for s in CORE_SERVICES:
        run_systemctl("start", s)


def stop():
    # Keep the tray alive so the user can start Voice Input again from the panel.
    for s in reversed(CORE_SERVICES):
        run_systemctl("stop", s, check=False)


def start_tray():
    run_systemctl("start", TRAY_SERVICE, check=False)


def restart_tray():
    run_systemctl("restart", TRAY_SERVICE, check=False)


def stop_tray():
    run_systemctl("stop", TRAY_SERVICE, check=False)


def quit_all():
    for s in reversed(CORE_SERVICES):
        run_systemctl("stop", s, check=False)


def restart():
    for s in CORE_SERVICES:
        run_systemctl("restart", s)


def active(service: str) -> bool:
    p = run_systemctl("is-active", "--quiet", service, check=False)
    return p.returncode == 0
