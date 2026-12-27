import contextlib
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from voice_input import daemon as daemon_mod
from voice_input.daemon import MIN_CLIP_SECONDS, VoiceDaemon, main


class DaemonStateTests(unittest.TestCase):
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

    def make_daemon(self, duration: float = 1.0) -> VoiceDaemon:
        d = VoiceDaemon()
        d.notify = MagicMock()
        d.wav_duration = MagicMock(return_value=duration)

        def fake_start(path):
            self.captured_paths.append(path)
            return MagicMock()

        d.start_capture = MagicMock(side_effect=fake_start)

        calls = {"n": 0}

        def fake_transcribe(path):
            # The first clip is deliberately slow: if the pipeline were not
            # serialized, the second clip would overtake it in the log.
            calls["n"] += 1
            time.sleep(0.15 if calls["n"] == 1 else 0.01)
            self.pipeline_log.append(path)

        d.transcribe_and_paste = fake_transcribe
        return d

    def wait_for_pipeline(self, count: int, timeout: float = 3.0) -> list[str]:
        deadline = time.monotonic() + timeout
        while len(self.pipeline_log) < count and time.monotonic() < deadline:
            time.sleep(0.01)
        return list(self.pipeline_log)

    def test_short_press_unlinks_wav_and_resets_idle(self):
        d = self.make_daemon(duration=MIN_CLIP_SECONDS - 0.05)
        d.on_down()
        self.assertTrue(d.recording)
        path = d.capture_path
        self.assertTrue(Path(path).exists())
        d.on_up()
        self.assertFalse(d.recording)
        self.assertFalse(Path(path).exists())
        self.write_state.assert_any_call("idle", detail="ready")

    def test_two_trigger_devices_single_capture(self):
        d = self.make_daemon()
        self.assertTrue(d.begin("hold"))
        self.assertFalse(d.begin("hold"))  # second begin while recording
        d.on_down()  # second trigger device while already recording
        d.start_capture.assert_called_once()
        self.assertEqual(len(self.captured_paths), 1)
        d.on_up()  # first device up → finish
        self.assertFalse(d.recording)
        self.assertEqual(self.wait_for_pipeline(1), [self.captured_paths[0]])
        calls_before = self.write_state.call_count
        d.on_up()  # second device up → no-op
        self.assertFalse(d.recording)
        d.start_capture.assert_called_once()
        self.assertEqual(self.write_state.call_count, calls_before)

    def test_two_presses_processed_sequentially(self):
        d = self.make_daemon()
        d.on_down()
        d.on_up()
        d.on_down()
        d.on_up()
        self.assertEqual(len(self.captured_paths), 2)
        first, second = self.captured_paths
        self.assertEqual(self.wait_for_pipeline(2), [first, second])

    def test_unknown_hotkey_main_returns_zero(self):
        self.config_file.write_text('hotkey = "KEY_NOPE"\n', encoding="utf-8")
        out = io.StringIO()
        with patch.object(daemon_mod, "model_installed", return_value=True), \
                contextlib.redirect_stdout(out):
            rc = main()
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("KEY_NOPE", text)
        self.assertIn("hotkey", text)

    def test_unknown_hotkey_init_raises_value_error(self):
        self.config_file.write_text('hotkey = "KEY_NOPE"\n', encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            VoiceDaemon()
        self.assertIn("KEY_NOPE", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
