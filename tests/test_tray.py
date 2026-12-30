import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    from voice_input import tray as tray_mod
    TRAY_IMPORT_ERROR = None
except ValueError as exc:
    # gi pins one Gtk version per process: when test_gui_helpers (or another
    # module) already loaded Gtk 4.0, tray.py's Gtk 3.0 require_version fails.
    tray_mod = None
    TRAY_IMPORT_ERROR = str(exc)

_SUBPROCESS_CACHE: tuple[int, str] | None = None


def _run_tray_suite_in_clean_interpreter() -> tuple[int, str]:
    """Re-run this module in a fresh interpreter and cache the result.

    Under a combined ``unittest discover`` run the Gtk namespace is already
    pinned by another test module, so the tray tests cannot import tray.py
    in-process. Running them in a clean interpreter keeps the combined run a
    real verification instead of a silent skip.
    """
    global _SUBPROCESS_CACHE
    if _SUBPROCESS_CACHE is None:
        # Mark the child so a still-unimportable tray (e.g. no Gtk 3.0
        # typelib in a headless container) skips instead of recursing.
        env = dict(os.environ)
        env["VOICE_INPUT_TRAY_CLEAN"] = "1"
        p = subprocess.run(
            [sys.executable, "-m", "unittest", "tests.test_tray", "-q"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env=env,
        )
        _SUBPROCESS_CACHE = (p.returncode, p.stdout or "")
    return _SUBPROCESS_CACHE


class TrayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        for p in (patch("voice_input.config.CONFIG_FILE", root / "config.toml"),
                  patch("voice_input.config.ensure_dirs")):
            p.start()
            self.addCleanup(p.stop)

    def make_tray(self):
        if tray_mod is None:
            if os.environ.get("VOICE_INPUT_TRAY_CLEAN"):
                self.skipTest(f"tray module unavailable in clean interpreter: {TRAY_IMPORT_ERROR}")
            rc, out = _run_tray_suite_in_clean_interpreter()
            self.assertEqual(rc, 0, f"tray suite failed in clean interpreter:\n{out}")
            self.skipTest(f"tray module unavailable in-process (Gtk namespace pinned): {TRAY_IMPORT_ERROR}")
        try:
            return tray_mod.Tray()
        except Exception as exc:  # no display / missing AppIndicator
            self.skipTest(f"GTK/AppIndicator unavailable: {exc}")

    def test_service_active_false_before_first_tick(self):
        tray = self.make_tray()
        # Unknown until the first tick confirms it; the old default True made
        # the first menu click stop an already-stopped service.
        self.assertFalse(tray._service_active)

    def test_open_gui_missing_binary_shows_status_message(self):
        tray = self.make_tray()
        with patch.object(tray_mod.subprocess, "Popen", side_effect=FileNotFoundError):
            tray.open_gui()
        # Neither crashes nor stays silent.
        self.assertIsNotNone(tray._status_message)
        self.assertIn("not found", tray.status_item.get_label())
        # The message survives the next tick instead of being overwritten.
        with patch.object(tray_mod.services, "active", return_value=False), \
             patch.object(tray_mod, "read_state", return_value={}):
            tray.tick()
        self.assertEqual(tray.status_item.get_label(), tray._status_message)

    def test_open_gui_generic_oserror_shows_message(self):
        tray = self.make_tray()
        with patch.object(tray_mod.subprocess, "Popen", side_effect=OSError("boom")):
            tray.open_gui()
        self.assertIn("boom", tray.status_item.get_label())

    def test_open_gui_success_sets_no_message(self):
        tray = self.make_tray()
        with patch.object(tray_mod.subprocess, "Popen") as popen:
            tray.open_gui()
        popen.assert_called_once_with(["voice-input-gui"])
        self.assertIsNone(tray._status_message)

    def test_status_message_expires_after_tick(self):
        tray = self.make_tray()
        tray._show_status_message("hello", seconds=5.0)
        tray._status_message_until = time.monotonic() - 1.0
        with patch.object(tray_mod.services, "active", return_value=True), \
             patch.object(tray_mod, "read_state", return_value={"status": "idle"}):
            tray.tick()
        self.assertIsNone(tray._status_message)
        self.assertEqual(tray.status_item.get_label(), "Voice Input: ready")

    # --- конечный автомат tick -------------------------------------------

    def tick_capturing(self, tray, active, state, ticks=1):
        """Прогнать tick() с подменёнными services.active/read_state.

        Возвращает список (icon, tip) — всё, что автомат передал
        indicator.set_icon_full. Реальный таймер не используется.
        """
        calls = []
        tray.indicator.set_icon_full = lambda icon, tip: calls.append((icon, tip))
        with patch.object(tray_mod.services, "active", return_value=active), \
             patch.object(tray_mod, "read_state", return_value=state):
            for _ in range(ticks):
                tray.tick()
        return calls

    def test_tick_stopped_when_service_inactive(self):
        tray = self.make_tray()
        icon, tip = self.tick_capturing(tray, active=False, state={})[0]
        self.assertEqual(icon, tray_mod.ICONS["stopped"])
        self.assertEqual(tip, "Voice Input: stopped")
        self.assertEqual(tray.toggle_item.get_label(), "Start voice input")

    def test_tick_recording_alternates_frames(self):
        tray = self.make_tray()
        calls = self.tick_capturing(tray, active=True,
                                    state={"status": "recording"}, ticks=2)
        # Два тика подряд чередуют кадры recording2/recording.
        self.assertEqual([icon for icon, _ in calls],
                         [tray_mod.ICONS["recording2"], tray_mod.ICONS["recording"]])
        self.assertEqual([tip for _, tip in calls],
                         ["Voice Input: recording", "Voice Input: recording"])
        self.assertEqual(tray.toggle_item.get_label(), "Stop voice input")

    def test_tick_processing_shows_transcribing(self):
        tray = self.make_tray()
        icon, tip = self.tick_capturing(tray, active=True,
                                        state={"status": "processing"})[0]
        self.assertEqual(icon, tray_mod.ICONS["processing"])
        self.assertEqual(tip, "Voice Input: transcribing")

    def test_tick_error_shows_error(self):
        tray = self.make_tray()
        icon, tip = self.tick_capturing(tray, active=True,
                                        state={"status": "error"})[0]
        self.assertEqual(icon, tray_mod.ICONS["error"])
        self.assertEqual(tip, "Voice Input: error")

    def test_tick_idle_and_missing_status_show_ready(self):
        tray = self.make_tray()
        icon, tip = self.tick_capturing(tray, active=True,
                                        state={"status": "idle"})[0]
        self.assertEqual(icon, tray_mod.ICONS["idle"])
        self.assertEqual(tip, "Voice Input: ready")
        # Состояние без ключа status тоже трактуется как idle.
        tray2 = self.make_tray()
        icon, tip = self.tick_capturing(tray2, active=True, state={})[0]
        self.assertEqual(icon, tray_mod.ICONS["idle"])
        self.assertEqual(tip, "Voice Input: ready")

    def test_status_message_holds_five_seconds_then_expires(self):
        tray = self.make_tray()
        # Monotonic-время подменено: ни реального таймера, ни ожидания.
        now = [100.0]
        with patch.object(tray_mod, "time",
                          SimpleNamespace(monotonic=lambda: now[0])), \
             patch.object(tray_mod.services, "active", return_value=True), \
             patch.object(tray_mod, "read_state", return_value={"status": "idle"}):
            tray._show_status_message("boom")
            # Сообщение живёт ~5 секунд с момента показа.
            self.assertAlmostEqual(tray._status_message_until - now[0], 5.0)
            tray.tick()
            self.assertEqual(tray.status_item.get_label(), "boom")
            now[0] += 5.0
            tray.tick()
            self.assertIsNone(tray._status_message)
            self.assertEqual(tray.status_item.get_label(), "Voice Input: ready")

    def test_toggle_service_runtime_error_opens_gui(self):
        tray = self.make_tray()
        with patch.object(tray_mod.services, "start", side_effect=RuntimeError("not ready")), \
             patch.object(tray_mod.services, "active", return_value=False), \
             patch.object(tray_mod, "read_state", return_value={}), \
             patch.object(tray_mod.subprocess, "Popen", side_effect=FileNotFoundError):
            tray.toggle_item.activate()
        self.assertIsNotNone(tray._status_message)
        self.assertIn("not found", tray.status_item.get_label())


if __name__ == "__main__":
    unittest.main()
