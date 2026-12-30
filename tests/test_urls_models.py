import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voice_input import models
from voice_input.daemon import VoiceDaemon


class ResolveSourceUrlTests(unittest.TestCase):
    def test_hf_blob_link_becomes_direct_resolve_url(self):
        url, name, source = models.resolve_source_url(
            "https://huggingface.co/cstr/qwen3-asr-0.6b-GGUF/blob/main/qwen3-asr-0.6b-q4_k.gguf")
        self.assertEqual(
            url,
            "https://huggingface.co/cstr/qwen3-asr-0.6b-GGUF/resolve/main/"
            "qwen3-asr-0.6b-q4_k.gguf?download=true")
        self.assertEqual(name, "qwen3-asr-0.6b-q4_k.gguf")
        self.assertEqual(source, "https://huggingface.co/cstr/qwen3-asr-0.6b-GGUF")

    def test_hf_blob_link_with_nested_path_keeps_basename(self):
        url, name, source = models.resolve_source_url(
            "https://huggingface.co/owner/repo/blob/main/sub/dir/model-q8.gguf")
        self.assertEqual(
            url,
            "https://huggingface.co/owner/repo/resolve/main/sub/dir/model-q8.gguf?download=true")
        self.assertEqual(name, "model-q8.gguf")
        self.assertEqual(source, "https://huggingface.co/owner/repo")

    def test_hf_resolve_link_is_normalized_to_download_url(self):
        url, name, _ = models.resolve_source_url(
            "https://huggingface.co/owner/repo/resolve/main/model.gguf")
        self.assertEqual(url, "https://huggingface.co/owner/repo/resolve/main/model.gguf?download=true")
        self.assertEqual(name, "model.gguf")

    def test_hf_repo_link_with_repo_file_points_at_the_file(self):
        url, name, source = models.resolve_source_url(
            "https://huggingface.co/ggerganov/whisper.cpp", repo_file="models/ggml-tiny.bin")
        self.assertEqual(
            url,
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/models/ggml-tiny.bin?download=true")
        self.assertEqual(name, "ggml-tiny.bin")
        self.assertEqual(source, "https://huggingface.co/ggerganov/whisper.cpp")

    def test_non_hf_direct_url_returned_as_is(self):
        url, name, source = models.resolve_source_url("https://example.com/models/custom-q4.gguf")
        self.assertEqual(url, "https://example.com/models/custom-q4.gguf")
        self.assertEqual(name, "custom-q4.gguf")
        self.assertEqual(source, "https://example.com/models/custom-q4.gguf")

    def test_empty_url_raises(self):
        for bad in ("", "   "):
            with self.assertRaises(ValueError):
                models.resolve_source_url(bad)

    def test_non_http_scheme_raises(self):
        for bad in ("ftp://example.com/model.gguf", "file:///tmp/model.gguf"):
            with self.assertRaises(ValueError):
                models.resolve_source_url(bad)


class HfRepoPartsTests(unittest.TestCase):
    def test_huggingface_co_host(self):
        self.assertEqual(models._hf_repo_parts("https://huggingface.co/owner/repo"), ("owner", "repo"))

    def test_www_huggingface_co_host(self):
        self.assertEqual(
            models._hf_repo_parts("https://www.huggingface.co/owner/repo/tree/main"), ("owner", "repo"))

    def test_other_host_is_none(self):
        self.assertIsNone(models._hf_repo_parts("https://example.com/owner/repo"))

    def test_single_segment_path_is_none(self):
        self.assertIsNone(models._hf_repo_parts("https://huggingface.co/owner"))
        self.assertIsNone(models._hf_repo_parts("https://huggingface.co/"))


class CustomRegistryTests(unittest.TestCase):
    URL = "https://example.com/models/whisper-large-v3-turbo.gguf"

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
                  patch.object(models, "_probe_size", return_value=500_000_000)):
            p.start()
            self.addCleanup(p.stop)

    def raw_registry(self):
        return json.loads(self.registry.read_text(encoding="utf-8"))

    def test_register_custom_direct_url(self):
        m = models.register_custom(self.URL)
        self.assertTrue(m.id.startswith("custom-"))
        self.assertIn(m.id, models.all_models())
        self.assertTrue(m.custom)
        # Backend is inferred from the file name: whisper-large-v3-turbo → whisper.
        self.assertEqual(m.backend, "whisper")
        self.assertEqual(m.url, self.URL)
        self.assertEqual(m.size_bytes, 500_000_000)
        self.assertEqual(m.approx_size, models.format_size(500_000_000))
        # The record is persisted in the registry file.
        self.assertIn(m.id, self.raw_registry()["custom"])

    def test_register_custom_explicit_backend_wins(self):
        m = models.register_custom(self.URL, backend="qwen3")
        self.assertEqual(m.backend, "qwen3")

    def test_set_advanced_updates_backend_and_extra_args(self):
        m = models.register_custom(self.URL)
        updated = models.set_advanced(m.id, backend="qwen3", extra_args="--threads 4")
        self.assertEqual(updated.backend, "qwen3")
        self.assertEqual(updated.extra_args, "--threads 4")
        # Visible through info() and persisted in the registry.
        again = models.info(m.id)
        self.assertEqual(again.backend, "qwen3")
        self.assertEqual(again.extra_args, "--threads 4")
        rec = self.raw_registry()["custom"][m.id]
        self.assertEqual(rec["backend"], "qwen3")
        self.assertEqual(rec["extra_args"], "--threads 4")

    def test_unregister_custom_removes_model(self):
        m = models.register_custom(self.URL)
        models.unregister_custom(m.id)
        self.assertNotIn(m.id, models.all_models())
        self.assertNotIn(m.id, self.raw_registry()["custom"])

    def test_unregister_foreign_id_raises(self):
        m = models.register_custom(self.URL)
        with self.assertRaises(ValueError):
            models.unregister_custom("qwen3-asr-0.6b-q4k")
        # The registered model is untouched.
        self.assertIn(m.id, models.all_models())

    def test_register_same_url_twice_gives_same_id(self):
        first = models.register_custom(self.URL)
        second = models.register_custom(self.URL)
        self.assertEqual(first.id, second.id)
        # Deterministic hash: the registry holds exactly one record.
        self.assertEqual(list(self.raw_registry()["custom"]), [first.id])


class ExtractTextTests(unittest.TestCase):
    def test_plain_text_field(self):
        self.assertEqual(VoiceDaemon.extract_text({"text": "привет мир"}), "привет мир")
        self.assertEqual(VoiceDaemon.extract_text({"text": "  пробелы  "}), "пробелы")

    def test_transcription_list_is_joined(self):
        payload = {"transcription": [{"text": "раз "}, {"text": "два"}, {"text": "три"}]}
        self.assertEqual(VoiceDaemon.extract_text(payload), "раз два три")

    def test_transcription_skips_non_text_entries(self):
        payload = {"transcription": [{"text": "только"}, 42, {"other": 1}, {"text": "одна"}]}
        self.assertEqual(VoiceDaemon.extract_text(payload), "только одна")

    def test_nested_data_result_response(self):
        self.assertEqual(VoiceDaemon.extract_text({"data": {"text": "вложенное"}}), "вложенное")
        self.assertEqual(
            VoiceDaemon.extract_text({"result": {"transcription": [{"text": "часть"}, {"text": "один"}]}}),
            "часть один")
        self.assertEqual(VoiceDaemon.extract_text({"response": {"result": {"text": "глубоко"}}}), "глубоко")

    def test_empty_and_junk_payloads(self):
        for payload in ({}, {"text": ""}, {"text": "   "}, {"text": None}, {"text": 123},
                        {"transcription": []}, {"transcription": [1, 2]}, {"data": "не словарь"},
                        {"unknown": {"text": "нет"}}, None, "строка", 42):
            self.assertEqual(VoiceDaemon.extract_text(payload), "")


class HelperFunctionTests(unittest.TestCase):
    def test_format_size_boundaries(self):
        self.assertEqual(models.format_size(0), "unknown size")
        self.assertEqual(models.format_size(-5), "unknown size")
        self.assertEqual(models.format_size(999), "~1 KB")
        self.assertEqual(models.format_size(1_500_000), "~2 MB")
        self.assertEqual(models.format_size(631_000_000), "~631 MB")
        self.assertEqual(models.format_size(1_490_000_000), "~1.49 GB")

    def test_is_whisper_model(self):
        base = dict(id="x", title="t", url="u", approx_size="s")
        self.assertTrue(models.is_whisper_model(
            models.ModelInfo(**base, filename="f.gguf", backend="whisper")))
        self.assertTrue(models.is_whisper_model(
            models.ModelInfo(**base, filename="whisper-large-v3.gguf")))
        self.assertTrue(models.is_whisper_model(
            models.ModelInfo(**base, filename="large-v3-turbo.gguf")))
        self.assertFalse(models.is_whisper_model(
            models.ModelInfo(**base, filename="qwen3-asr.gguf", backend="qwen3")))


if __name__ == "__main__":
    unittest.main()
