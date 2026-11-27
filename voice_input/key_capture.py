from __future__ import annotations

import select
import time
from evdev import InputDevice, ecodes, list_devices


def _name(code: int) -> str:
    value = ecodes.KEY.get(code, f"KEY_{code}")
    if isinstance(value, (list, tuple)):
        value = value[0]
    return str(value)


def capture_key(timeout: float = 12.0) -> str | None:
    devices: list[InputDevice] = []
    try:
        for path in list_devices():
            try:
                dev = InputDevice(path)
                if "ydotool" in (dev.name or "").lower():
                    dev.close()
                    continue
                caps = set(dev.capabilities().get(ecodes.EV_KEY, []))
                if {ecodes.KEY_A, ecodes.KEY_ENTER, ecodes.KEY_SPACE} & caps:
                    devices.append(dev)
                else:
                    dev.close()
            except OSError:
                continue
        if not devices:
            return None
        deadline = time.monotonic() + timeout
        by_fd = {d.fd: d for d in devices}
        while time.monotonic() < deadline:
            wait = max(0.05, min(0.5, deadline - time.monotonic()))
            ready, _, _ = select.select(list(by_fd), [], [], wait)
            for fd in ready:
                dev = by_fd[fd]
                try:
                    for ev in dev.read():
                        if ev.type == ecodes.EV_KEY and ev.value == 1:
                            return _name(ev.code)
                except OSError:
                    continue
        return None
    finally:
        for dev in devices:
            try:
                dev.close()
            except OSError:
                pass
