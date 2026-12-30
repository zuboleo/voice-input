import gzip
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from voice_input import models
from voice_input.daemon import VoiceDaemon
from voice_input.tinyasr_server import parse_multipart, wav_to_pcm


class TinyAsrRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.registry = root / "models.json"
        self.model_dir = root / "models"
        self.model_dir.mkdir()
        for p in (patch.object(models, "MODEL_REGISTRY_FILE", self.registry),
                  patch.object(models, "MODELS_DIR", self.model_dir),
                  patch.object(models, "ensure_dirs"),
                  patch.object(models, "_probe_size", return_value=33_400_000)):
            p.start()
            self.addCleanup(p.stop)

    def test_register_tinyasr_pack_from_repo_file(self):
        m = models.register_custom(
            "https://huggingface.co/TelegramMessenger/TinyASR",
            repo_file="models/en-ru-uk.tzf.gz")
        self.assertEqual(m.engine, "tinyasr")
        self.assertEqual(m.backend, "tinyasr")
        self.assertEqual(m.installer, "tinyasr-hf")
        self.assertEqual(m.filename, f"{m.id}.tzf")
        self.assertIn("models/en-ru-uk.tzf.gz", m.url)
        self.assertEqual(models.info(m.id).engine, "tinyasr")

    def test_register_tinyasr_repo_without_file_raises(self):
        with self.assertRaises(ValueError):
            models.register_custom("https://huggingface.co/TelegramMessenger/TinyASR")

    def test_register_tinyasr_direct_blob_url(self):
        m = models.register_custom(
            "https://huggingface.co/TelegramMessenger/TinyASR/blob/main/models/en-ru-uk.tzf.gz")
        self.assertEqual(m.engine, "tinyasr")
        self.assertIn("resolve/main/models/en-ru-uk.tzf.gz", m.url)

    def test_installed_requires_vad_companion(self):
        m = models.register_custom(
            "https://huggingface.co/TelegramMessenger/TinyASR",
            repo_file="models/en-ru-uk.tzf.gz")
        (self.model_dir / m.filename).write_bytes(b"\0" * (models.MIN_MODEL_BYTES + 1))
        self.assertFalse(models.installed(m.id))
        models.tinyasr_vad_path(m.id).write_bytes(b"\0" * 2048)
        self.assertTrue(models.installed(m.id))

    def test_set_advanced_forces_tinyasr_backend(self):
        m = models.register_custom(
            "https://huggingface.co/TelegramMessenger/TinyASR",
            repo_file="models/en-ru-uk.tzf.gz")
        updated = models.set_advanced(m.id, backend="whisper", extra_args="--x 1")
        self.assertEqual(updated.backend, "tinyasr")
        self.assertEqual(updated.extra_args, "")


class DiscoverTinyAsrFilesTests(unittest.TestCase):
    def test_filters_tzf_packs(self):
        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return json.dumps({"siblings": [
                    {"rfilename": "models/en-ru-uk.tzf.gz"},
                    {"rfilename": "models/silero_vad.onnx.gz"},
                    {"rfilename": "models/zh.tzf.gz"},
                    {"rfilename": "checkpoints/float32/zh/model.safetensors"},
                ]}).encode()

        with patch("urllib.request.urlopen", return_value=FakeResp()):
            files = models.discover_tinyasr_files("TelegramMessenger", "TinyASR")
        self.assertEqual(files, ["models/en-ru-uk.tzf.gz", "models/zh.tzf.gz"])

    def test_no_packs_raises(self):
        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return json.dumps({"siblings": [{"rfilename": "README.md"}]}).encode()

        with patch("urllib.request.urlopen", return_value=FakeResp()):
            with self.assertRaises(ValueError):
                models.discover_tinyasr_files("owner", "repo")


class TinyAsrInstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.registry = root / "models.json"
        self.model_dir = root / "models"
        self.model_dir.mkdir()
        for p in (patch.object(models, "MODEL_REGISTRY_FILE", self.registry),
                  patch.object(models, "MODELS_DIR", self.model_dir),
                  patch.object(models, "ensure_dirs"),
                  patch.object(models, "_probe_size", return_value=33_400_000)):
            p.start()
            self.addCleanup(p.stop)

    def test_install_downloads_and_decompresses_pack_and_vad(self):
        m = models.register_custom(
            "https://huggingface.co/TelegramMessenger/TinyASR",
            repo_file="models/en-ru-uk.tzf.gz")
        calls = []

        def fake_download_gz(url, dest, *, sha256=None):
            calls.append((url, dest))
            dest.write_bytes(b"\0" * (models.MIN_MODEL_BYTES + 1))
            return dest

        with patch.object(models, "_download_gz", side_effect=fake_download_gz):
            dest = models.install(m.id)
        self.assertEqual(dest, self.model_dir / m.filename)
        self.assertEqual(len(calls), 2)
        self.assertIn("models/en-ru-uk.tzf.gz", calls[0][0])
        self.assertIn("models/silero_vad.onnx.gz", calls[1][0])
        self.assertEqual(calls[1][1], models.tinyasr_vad_path(m.id))
        self.assertTrue(models.installed(m.id))

    def test_download_gz_decompresses(self):
        dest = Path(self.tmp.name) / "out.tzf"
        src = Path(self.tmp.name) / "in.tzf.gz"
        src.write_bytes(gzip.compress(b"hello tinyasr"))
        with patch("subprocess.run") as run:
            def fake_run(cmd, check=True):
                # Pretend curl wrote the .part.gz file.
                Path(cmd[cmd.index("-o") + 1]).write_bytes(gzip.compress(b"hello tinyasr"))
            run.side_effect = fake_run
            models._download_gz("https://example.com/x.tzf.gz", dest)
        self.assertEqual(dest.read_bytes(), b"hello tinyasr")


class TinyAsrLanguageTests(unittest.TestCase):
    def test_daemon_sends_single_language(self):
        self.assertEqual(VoiceDaemon._language_request_fields("ru", "tinyasr"),
                         [("language", "ru")])
        self.assertEqual(VoiceDaemon._language_request_fields("en", "tinyasr"),
                         [("language", "en")])
        self.assertEqual(VoiceDaemon._language_request_fields("ru-en", "tinyasr"),
                         [("language", "ru")])


class TinyAsrServerHelpersTests(unittest.TestCase):
    def test_parse_multipart(self):
        body = (
            b"--BOUND\r\n"
            b'Content-Disposition: form-data; name="language"\r\n\r\n'
            b"ru\r\n"
            b"--BOUND\r\n"
            b'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            b"Content-Type: audio/wav\r\n\r\n"
            b"WAVDATA\r\n"
            b"--BOUND--\r\n"
        )
        fields, file_bytes = parse_multipart(body, "BOUND")
        self.assertEqual(fields, {"language": "ru"})
        self.assertEqual(file_bytes, b"WAVDATA")

    def test_wav_to_pcm(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((32767).to_bytes(2, "little", signed=True))
        samples = wav_to_pcm(buf.getvalue())
        self.assertEqual(len(samples), 1)
        self.assertAlmostEqual(samples[0], 32767 / 32768.0)


if __name__ == "__main__":
    unittest.main()
