import contextlib
import io
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from evdev import ecodes

from voice_input import daemon as daemon_mod
from voice_input.daemon import VoiceDaemon


class DaemonRobustnessTests(unittest.TestCase):
    """Plan item 2.1: a failing event must not kill the watch thread, and a
    fresh daemon must clean up after a crashed predecessor."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.audio_dir = root / "audio"
        self.audio_dir.mkdir()
        self.config_file = root / "config.toml"
        for p in (patch.object(daemon_mod, "AUDIO_DIR", self.audio_dir),
                  patch("voice_input.config.CONFIG_FILE", self.config_file),
                  patch("voice_input.config.ensure_dirs"),
                  patch.object(daemon_mod, "write_state")):
            p.start()
            self.addCleanup(p.stop)
        self.write_state = daemon_mod.write_state
        self.captured_paths: list[str] = []
        self.pipeline_log: list[str] = []

    def make_daemon(self) -> VoiceDaemon:
        d = VoiceDaemon()
        d.notify = MagicMock()
        d.wav_duration = MagicMock(return_value=1.0)

        def fake_start(path):
            self.captured_paths.append(path)
            return MagicMock()

        d.start_capture = MagicMock(side_effect=fake_start)

        def fake_transcribe(path):
            # Mirror the real pipeline tail: finish in idle, then log, so a
            # completed clip is only visible in the log after its idle write.
            self.write_state("idle", detail="ready", clear_last_error=True)
            self.pipeline_log.append(path)

        d.transcribe_and_paste = fake_transcribe
        return d

    def wait_for_pipeline(self, count: int, timeout: float = 3.0) -> list[str]:
        deadline = time.monotonic() + timeout
        while len(self.pipeline_log) < count and time.monotonic() < deadline:
            time.sleep(0.01)
        return list(self.pipeline_log)

    def test_notify_failure_keeps_recording_and_next_cycle(self):
        d = self.make_daemon()
        d.notify = MagicMock(side_effect=OSError("notify-send: missing"))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            d.on_down()  # must not raise even though notify failed
        self.assertTrue(d.recording)
        self.assertEqual(len(self.captured_paths), 1)
        self.assertIn("notify-send: missing", err.getvalue())
        d.on_up()
        self.assertFalse(d.recording)
        # The next press still works and its clip finishes in idle.
        d.on_down()
        self.assertTrue(d.recording)
        self.assertEqual(len(self.captured_paths), 2)
        d.on_up()
        self.assertFalse(d.recording)
        self.assertEqual(self.wait_for_pipeline(2), self.captured_paths)
        last = self.write_state.call_args_list[-1]
        self.assertEqual(last.args[0], "idle")

    def test_init_removes_orphan_wavs_and_resets_processing(self):
        (self.audio_dir / "voice-input-aaa.wav").write_bytes(b"RIFF")
        (self.audio_dir / "other.wav").write_bytes(b"keep me")
        VoiceDaemon()
        self.assertFalse((self.audio_dir / "voice-input-aaa.wav").exists())
        self.assertTrue((self.audio_dir / "other.wav").exists())
        # The unconditional idle write also resets a state stuck at "processing".
        self.write_state.assert_any_call("idle", detail="ready")

    def test_start_capture_failure_survives_watch_cycle(self):
        d = self.make_daemon()
        d.start_capture = MagicMock(side_effect=OSError("ffmpeg: missing"))
        down = SimpleNamespace(type=ecodes.EV_KEY, code=d.trigger, value=1)
        up = SimpleNamespace(type=ecodes.EV_KEY, code=d.trigger, value=0)
        device = MagicMock()
        device.name = "Test Keyboard"
        device.capabilities.return_value = {ecodes.EV_KEY: [d.trigger]}
        device.read_loop.return_value = iter([down, up])
        err = io.StringIO()
        with patch.object(daemon_mod, "InputDevice", return_value=device), \
                contextlib.redirect_stderr(err):
            d.watch("/dev/input/test-kbd")  # must not raise
        self.assertFalse(d.recording)
        self.assertIsNone(d.capture_path)
        d.start_capture.assert_called_once()
        # The half-created WAV was removed, and the failing event was logged.
        self.assertEqual(list(self.audio_dir.glob("voice-input-*.wav")), [])
        self.assertIn("ffmpeg: missing", err.getvalue())


if __name__ == "__main__":
    unittest.main()
