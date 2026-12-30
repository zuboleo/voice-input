from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from . import __version__
from .paths import CONFIG_HOME, MODELS_DIR, CRISP_SRC, DATA_HOME, ensure_dirs

MODEL_REGISTRY_FILE = CONFIG_HOME / "models.json"

# Serializes read-modify-write of the registry so concurrent registrations
# cannot lose each other's updates.
_REGISTRY_LOCK = threading.Lock()

# A model file must be strictly larger than this to count as installed;
# the legacy catalog migration uses the same threshold.
MIN_MODEL_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ModelInfo:
    id: str
    title: str
    filename: str
    url: str
    approx_size: str
    size_bytes: int = 0
    sha256: str | None = None
    backend: str = "auto"
    extra_args: str = ""
    custom: bool = False
    source: str = ""
    installer: str = "download"
    quant: str = ""
    engine: str = "crispasr"


# Legacy metadata is used only to preserve already downloaded 0.9.30 models.
_LEGACY_MODELS: dict[str, ModelInfo] = {
    "qwen3-asr-0.6b-q4k": ModelInfo(
        id="qwen3-asr-0.6b-q4k",
        title="Qwen3-ASR 0.6B Q4_K",
        filename="qwen3-asr-0.6b-q4_k.gguf",
        url="https://huggingface.co/cstr/qwen3-asr-0.6b-GGUF/resolve/main/qwen3-asr-0.6b-q4_k.gguf?download=true",
        approx_size="~631 MB",
        size_bytes=631_000_000,
        backend="qwen3",
        source="built-in",
    ),
    "qwen3-asr-1.7b-q4k": ModelInfo(
        id="qwen3-asr-1.7b-q4k",
        title="Qwen3-ASR 1.7B Q4_K",
        filename="qwen3-asr-1.7b-q4_k.gguf",
        url="https://huggingface.co/cstr/qwen3-asr-1.7b-GGUF/resolve/main/qwen3-asr-1.7b-q4_k.gguf?download=true",
        approx_size="~1.49 GB",
        size_bytes=1_490_000_000,
        sha256="ec197cef7ccc589fdcae1becc3f4a3de119d0a41e790b898b519b1a048dad8d4",
        backend="qwen3",
        source="built-in",
    ),
    "moss-transcribe-diarize-0.9b-q8": ModelInfo(
        id="moss-transcribe-diarize-0.9b-q8",
        title="MOSS-Transcribe-Diarize 0.9B Q8_0",
        filename="moss-transcribe-diarize-0.9b-q8_0.gguf",
        url="https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize",
        approx_size="~1.1 GB final · converts official 1.83 GB checkpoint",
        size_bytes=0,
        backend="moss-diarize",
        source="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        installer="moss-hf",
        quant="q8_0",
    ),
}


def _load_registry() -> dict:
    ensure_dirs()
    raw = {"custom": {}, "overrides": {}}
    if MODEL_REGISTRY_FILE.exists():
        try:
            raw = json.loads(MODEL_REGISTRY_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            bak = MODEL_REGISTRY_FILE.with_name(MODEL_REGISTRY_FILE.name + ".bak")
            os.replace(MODEL_REGISTRY_FILE, bak)
            print(
                f"Corrupted model registry {MODEL_REGISTRY_FILE} ({exc}); "
                f"moved to {bak}, starting with an empty registry",
                flush=True,
            )
            raw = {"custom": {}, "overrides": {}}
        if not isinstance(raw, dict):
            raise ValueError("Invalid model registry")
    raw.setdefault("custom", {})
    raw.setdefault("overrides", {})
    if not raw.get("legacy_catalog_migrated"):
        for mid, meta in _LEGACY_MODELS.items():
            path = MODELS_DIR / meta.filename
            if mid in raw["custom"] or not path.is_file() or path.stat().st_size <= MIN_MODEL_BYTES:
                continue
            rec = asdict(meta)
            rec.update(raw["overrides"].get(mid, {}))
            raw["custom"][mid] = rec
        raw["legacy_catalog_migrated"] = True
        _save_registry(raw)
    return raw


def _save_registry(raw: dict) -> None:
    ensure_dirs()
    fd, tmp_name = tempfile.mkstemp(
        prefix=MODEL_REGISTRY_FILE.name + ".",
        suffix=".json.tmp",
        dir=str(MODEL_REGISTRY_FILE.parent),
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp, MODEL_REGISTRY_FILE)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise




def infer_backend(name: str, source: str = "", requested: str = "auto") -> str:
    """Infer a CrispASR backend for well-known custom GGUF families.

    Custom HF imports used to remain as backend=auto.  Some CrispASR models
    (notably Parakeet/Nemotron) are loadable only when their explicit backend
    is selected, so auto made the systemd ASR server exit before opening the
    HTTP port.  Keep user overrides authoritative and only infer when the
    stored/requested value is auto.
    """
    req = (requested or "auto").strip().lower()
    if req and req != "auto":
        return req
    text = f"{name} {source}".lower()
    if ".tzf" in text or "tinyasr" in text:
        return "tinyasr"
    if "nemotron" in text:
        return "nemotron"
    if "moss-transcribe-diarize" in text or "moss_transcribe_diarize" in text:
        return "moss-diarize"
    if "qwen3-asr" in text or "qwen3_asr" in text:
        return "qwen3"
    if "whisper" in text:
        return "whisper"
    return "auto"


def is_whisper_model(m: ModelInfo) -> bool:
    """True for whisper-backend models, including legacy large-v3-turbo names."""
    if m.backend.lower() == "whisper":
        return True
    low = m.filename.lower()
    return "whisper" in low or "large-v3-turbo" in low

def _custom_info(model_id: str, rec: dict) -> ModelInfo:
    engine = str(rec.get("engine") or "").strip().lower()
    if engine not in ("crispasr", "tinyasr"):
        engine = "tinyasr" if str(rec.get("installer") or "") == "tinyasr-hf" else "crispasr"
    if engine == "tinyasr":
        backend = "tinyasr"
    else:
        backend = infer_backend(
            str(rec.get("filename") or rec.get("title") or model_id),
            str(rec.get("source") or rec.get("url") or ""),
            str(rec.get("backend") or "auto"),
        )
    return ModelInfo(
        id=model_id,
        title=str(rec.get("title") or model_id),
        filename=str(rec["filename"]),
        url=str(rec["url"]),
        approx_size=str(rec.get("approx_size") or "unknown size"),
        size_bytes=int(rec.get("size_bytes") or 0),
        sha256=(str(rec.get("sha256")) or None) if rec.get("sha256") else None,
        backend=backend,
        extra_args=str(rec.get("extra_args") or "") if engine != "tinyasr" else "",
        custom=True,
        source=str(rec.get("source") or rec.get("url") or "custom"),
        installer=str(rec.get("installer") or "download"),
        quant=str(rec.get("quant") or ""),
        engine=engine,
    )


def is_tinyasr_model(m: ModelInfo) -> bool:
    return getattr(m, "engine", "crispasr") == "tinyasr" or (m.backend or "").lower() == "tinyasr"


def all_models() -> dict[str, ModelInfo]:
    raw = _load_registry()
    out: dict[str, ModelInfo] = {}
    custom = raw.get("custom", {})
    if isinstance(custom, dict):
        for mid, rec in custom.items():
            try:
                out[mid] = _custom_info(mid, rec)
            except Exception:
                continue
    return out


def info(model_id: str) -> ModelInfo:
    models = all_models()
    try:
        return models[model_id]
    except KeyError:
        raise ValueError(f"Unknown model: {model_id}")


def path_for(model_id: str) -> Path:
    return MODELS_DIR / info(model_id).filename


def tinyasr_vad_path(model_id: str) -> Path:
    """Decompressed Silero VAD companion for a TinyASR model."""
    return MODELS_DIR / f"{model_id}.silero_vad.onnx"


def installed(model_id: str) -> bool:
    try:
        m = info(model_id)
        p = path_for(model_id)
    except ValueError:
        return False
    if not p.is_file() or p.stat().st_size <= MIN_MODEL_BYTES:
        return False
    if is_tinyasr_model(m):
        vad = tinyasr_vad_path(model_id)
        return vad.is_file() and vad.stat().st_size > 1024
    return True


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def format_size(n: int) -> str:
    if n <= 0:
        return "unknown size"
    if n >= 1_000_000_000:
        return f"~{n / 1_000_000_000:.2f} GB"
    if n >= 1_000_000:
        return f"~{n / 1_000_000:.0f} MB"
    return f"~{n / 1_000:.0f} KB"


def _probe_size(url: str) -> int:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": f"voice-input/{__version__}"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            for name in ("x-linked-size", "content-length"):
                value = resp.headers.get(name)
                if value and value.isdigit():
                    return int(value)
    except Exception:
        pass
    return 0


def _hf_repo_parts(url: str) -> tuple[str, str] | None:
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc.lower() not in {"huggingface.co", "www.huggingface.co"}:
        return None
    parts = [urllib.parse.unquote(x) for x in parsed.path.split("/") if x]
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


def discover_hf_files(owner: str, repo: str) -> list[str]:
    api = f"https://huggingface.co/api/models/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}"
    req = urllib.request.Request(api, headers={"User-Agent": f"voice-input/{__version__}"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.load(resp)
    siblings = data.get("siblings") or []
    candidates = []
    for item in siblings:
        name = item.get("rfilename") if isinstance(item, dict) else None
        if name and name.lower().endswith((".gguf", ".bin")):
            candidates.append(name)
    if not candidates:
        raise ValueError("No CrispASR-compatible .gguf/.bin file was found in this Hugging Face repository")
    # Stable, user-friendly ordering: prefer practical quants before huge F16/F32.
    def rank(name: str) -> tuple[int, str]:
        low = name.lower()
        if "q4_k" in low: return (0, low)
        if "q5_k" in low: return (1, low)
        if "q8_0" in low or "q8" in low: return (2, low)
        if "f16" in low: return (3, low)
        if "f32" in low: return (4, low)
        return (5, low)
    return sorted(candidates, key=rank)


def discover_tinyasr_files(owner: str, repo: str) -> list[str]:
    """Return TinyASR runtime packs (``models/*.tzf.gz``) of a HF repository."""
    api = f"https://huggingface.co/api/models/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}"
    req = urllib.request.Request(api, headers={"User-Agent": f"voice-input/{__version__}"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.load(resp)
    candidates = []
    for item in data.get("siblings") or []:
        name = item.get("rfilename") if isinstance(item, dict) else None
        if name and name.startswith("models/") and name.lower().endswith(".tzf.gz"):
            candidates.append(name)
    if not candidates:
        raise ValueError("No TinyASR .tzf.gz pack was found in this Hugging Face repository")
    return sorted(candidates)


def _is_tinyasr_repo(owner: str, repo: str) -> bool:
    return owner.lower() == "telegrammessenger" and repo.lower() == "tinyasr"


def _is_tinyasr_file(name: str) -> bool:
    return name.strip().lower().endswith(".tzf.gz")


def _discover_hf_file(owner: str, repo: str) -> str:
    candidates = discover_hf_files(owner, repo)
    if len(candidates) > 1:
        preview = ", ".join(candidates[:5])
        more = "…" if len(candidates) > 5 else ""
        raise ValueError(
            f"Repository contains {len(candidates)} compatible model files ({preview}{more}). "
            "Choose a file in the model picker."
        )
    return candidates[0]


def resolve_source_url(source_url: str, repo_file: str = "") -> tuple[str, str, str]:
    source_url = source_url.strip()
    repo_file = repo_file.strip().lstrip("/")
    if not source_url:
        raise ValueError("Model URL is empty")
    parsed = urllib.parse.urlparse(source_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Model URL must start with http:// or https://")

    hf = _hf_repo_parts(source_url)
    if hf:
        owner, repo = hf
        parts = [urllib.parse.unquote(x) for x in parsed.path.split("/") if x]
        if len(parts) >= 5 and parts[2] in ("blob", "resolve"):
            rev = parts[3]
            file_name = "/".join(parts[4:])
            direct = f"https://huggingface.co/{owner}/{repo}/resolve/{urllib.parse.quote(rev, safe='')}/{urllib.parse.quote(file_name, safe='/')}?download=true"
            return direct, Path(file_name).name, f"https://huggingface.co/{owner}/{repo}"
        if repo_file:
            direct = f"https://huggingface.co/{owner}/{repo}/resolve/main/{urllib.parse.quote(repo_file, safe='/')}?download=true"
            return direct, Path(repo_file).name, f"https://huggingface.co/{owner}/{repo}"
        file_name = _discover_hf_file(owner, repo)
        direct = f"https://huggingface.co/{owner}/{repo}/resolve/main/{urllib.parse.quote(file_name, safe='/')}?download=true"
        return direct, Path(file_name).name, f"https://huggingface.co/{owner}/{repo}"

    file_name = repo_file or Path(urllib.parse.unquote(parsed.path)).name
    if not file_name:
        raise ValueError("Cannot infer a model filename from this URL")
    return source_url, Path(file_name).name, source_url


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:40] or "custom-model"


def _moss_hf_repo(source_url: str, repo_file: str = "") -> str | None:
    """Return owner/repo for the official MOSS diarize checkpoint URL."""
    if repo_file.strip():
        return None
    hf = _hf_repo_parts(source_url.strip())
    if not hf:
        return None
    owner, repo = hf
    if owner.lower() == "openmoss-team" and repo.lower() == "moss-transcribe-diarize":
        return f"{owner}/{repo}"
    return None


def _register_moss_hf(source_url: str, *, title: str = "") -> ModelInfo:
    repo_id = _moss_hf_repo(source_url)
    if not repo_id:
        raise ValueError("Not the official MOSS-Transcribe-Diarize repository")
    digest = hashlib.sha256(source_url.strip().encode("utf-8")).hexdigest()[:8]
    model_id = f"custom-moss-transcribe-diarize-q8-{digest}"
    rec = {
        "title": title.strip() or "MOSS-Transcribe-Diarize 0.9B Q8_0",
        "filename": f"{model_id}.gguf",
        "url": source_url.strip(),
        "approx_size": "~1.1 GB final · converts official 1.83 GB checkpoint",
        "size_bytes": 0,
        "sha256": None,
        "backend": "moss-diarize",
        "extra_args": "",
        "source": repo_id,
        "installer": "moss-hf",
        "quant": "q8_0",
    }
    with _REGISTRY_LOCK:
        raw = _load_registry()
        raw["custom"][model_id] = rec
        _save_registry(raw)
    return _custom_info(model_id, rec)


def _register_tinyasr(
    source_url: str,
    *,
    repo_file: str = "",
    title: str = "",
    sha256: str = "",
) -> ModelInfo:
    """Register a TinyASR ``*.tzf.gz`` pack. The stored file is the
    decompressed ``.tzf``; the Silero VAD is downloaded alongside at install."""
    hf = _hf_repo_parts(source_url.strip())
    file_name = repo_file.strip().lstrip("/")
    if not file_name:
        parsed = urllib.parse.urlparse(source_url.strip())
        parts = [urllib.parse.unquote(x) for x in parsed.path.split("/") if x]
        if len(parts) >= 5 and parts[2] in ("blob", "resolve"):
            file_name = "/".join(parts[4:])
    if not _is_tinyasr_file(file_name):
        raise ValueError("TinyASR models must be a .tzf.gz pack file")
    if hf and file_name and not file_name.startswith("models/"):
        file_name = f"models/{file_name}"
    if hf:
        owner, repo = hf
        direct = f"https://huggingface.co/{owner}/{repo}/resolve/main/{urllib.parse.quote(file_name, safe='/')}?download=true"
        source = f"{owner}/{repo}"
    else:
        direct = source_url.strip()
        source = direct
    pack_stem = file_name.rsplit("/", 1)[-1][: -len(".tzf.gz")]
    digest = hashlib.sha256((source_url + "\0" + file_name).encode("utf-8")).hexdigest()[:8]
    model_id = f"custom-tinyasr-{_slug(pack_stem)}-{digest}"
    display_title = title.strip() or f"TinyASR {pack_stem}"
    size = _probe_size(direct)
    rec = {
        "title": display_title,
        "filename": f"{model_id}.tzf",
        "url": direct,
        "approx_size": format_size(size),
        "size_bytes": size,
        "sha256": sha256.strip().lower() or None,
        "backend": "tinyasr",
        "extra_args": "",
        "source": source,
        "installer": "tinyasr-hf",
        "engine": "tinyasr",
    }
    with _REGISTRY_LOCK:
        raw = _load_registry()
        raw["custom"][model_id] = rec
        _save_registry(raw)
    return _custom_info(model_id, rec)


def _looks_tinyasr(source_url: str, repo_file: str = "", engine: str = "auto") -> bool:
    if (engine or "auto").strip().lower() == "tinyasr":
        return True
    if _is_tinyasr_file(repo_file or ""):
        return True
    if ".tzf.gz" in source_url.strip().lower():
        return True
    hf = _hf_repo_parts(source_url.strip())
    return bool(hf and _is_tinyasr_repo(*hf))


def register_custom(
    source_url: str,
    *,
    title: str = "",
    repo_file: str = "",
    backend: str = "auto",
    extra_args: str = "",
    sha256: str = "",
    engine: str = "auto",
) -> ModelInfo:
    if _looks_tinyasr(source_url, repo_file, engine):
        # A bare TinyASR repo URL has 38 packs: require an explicit file.
        parsed = urllib.parse.urlparse(source_url.strip())
        parts = [x for x in parsed.path.split("/") if x]
        is_direct_file = len(parts) >= 5 and parts[2] in ("blob", "resolve")
        if not repo_file.strip() and not is_direct_file and ".tzf.gz" not in source_url.lower():
            raise ValueError(
                "Choose a TinyASR pack file (for example models/en-ru-uk.tzf.gz) in the model picker"
            )
        return _register_tinyasr(source_url, repo_file=repo_file, title=title, sha256=sha256)
    if _moss_hf_repo(source_url, repo_file):
        return _register_moss_hf(source_url, title=title)
    direct_url, remote_name, source = resolve_source_url(source_url, repo_file)
    digest = hashlib.sha256((source_url + "\0" + (repo_file or remote_name)).encode("utf-8")).hexdigest()[:8]
    display_title = title.strip() or Path(remote_name).stem
    model_id = f"custom-{_slug(display_title)}-{digest}"
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", remote_name)
    filename = f"{model_id}-{safe_name}"
    size = _probe_size(direct_url)
    rec = {
        "title": display_title,
        "filename": filename,
        "url": direct_url,
        "approx_size": format_size(size),
        "size_bytes": size,
        "sha256": sha256.strip().lower() or None,
        "backend": infer_backend(remote_name, source, backend),
        "extra_args": extra_args.strip(),
        "source": source,
    }
    with _REGISTRY_LOCK:
        raw = _load_registry()
        raw["custom"][model_id] = rec
        _save_registry(raw)
    return _custom_info(model_id, rec)


def set_advanced(model_id: str, *, backend: str, extra_args: str) -> ModelInfo:
    backend = backend.strip() or "auto"
    extra_args = extra_args.strip()
    with _REGISTRY_LOCK:
        raw = _load_registry()
        if model_id in raw.get("custom", {}):
            # TinyASR has no CrispASR backend or launch arguments.
            if str(raw["custom"][model_id].get("installer") or "") == "tinyasr-hf":
                raw["custom"][model_id]["backend"] = "tinyasr"
                raw["custom"][model_id]["extra_args"] = ""
            else:
                raw["custom"][model_id]["backend"] = backend
                raw["custom"][model_id]["extra_args"] = extra_args
        else:
            raise ValueError(f"Unknown model: {model_id}")
        _save_registry(raw)
    return info(model_id)


def unregister_custom(model_id: str) -> None:
    with _REGISTRY_LOCK:
        raw = _load_registry()
        if model_id not in raw.get("custom", {}):
            raise ValueError("Only custom models can be unregistered")
        raw["custom"].pop(model_id, None)
        _save_registry(raw)


def _run_checked(cmd: list[str | Path], *, cwd: Path | None = None, env: dict | None = None) -> None:
    printable = " ".join(str(x) for x in cmd)
    print("+", printable, flush=True)
    subprocess.run([str(x) for x in cmd], cwd=cwd, env=env, check=True)


def _ensure_moss_converter_source() -> Path:
    """Make sure the installed CrispASR source has the official MOSS converter."""
    from .runtime import ensure_source
    ensure_source()
    converter = CRISP_SRC / "models/convert-moss-transcribe-diarize-to-gguf.py"
    if converter.exists():
        return converter

    # Older Voice Input installs may have a CrispASR checkout from before the
    # MOSS converter landed. Update it non-destructively; never reset user files.
    print("Updating CrispASR source to obtain the official MOSS converter…", flush=True)
    _run_checked(["git", "-C", CRISP_SRC, "pull", "--ff-only"])
    _run_checked(["git", "-C", CRISP_SRC, "submodule", "update", "--init", "--recursive"])
    if not converter.exists():
        raise RuntimeError(f"CrispASR MOSS converter was not found: {converter}")
    return converter


def _find_quantizer() -> Path | None:
    candidates = [
        CRISP_SRC / "build-cpu/bin/crispasr-quantize",
        CRISP_SRC / "build-cuda/bin/crispasr-quantize",
        CRISP_SRC / "build-quantizer/bin/crispasr-quantize",
        CRISP_SRC / "build-cpu/crispasr-quantize",
        CRISP_SRC / "build-cuda/crispasr-quantize",
        CRISP_SRC / "build-quantizer/crispasr-quantize",
    ]
    return next((x for x in candidates if x.is_file() and os.access(x, os.X_OK)), None)


def _ensure_quantizer() -> Path:
    q = _find_quantizer()
    if q:
        return q
    build = CRISP_SRC / "build-quantizer"
    jobs = str(os.cpu_count() or 8)
    print("Building the small CrispASR quantizer target…", flush=True)
    _run_checked(["cmake", "-S", CRISP_SRC, "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF"])
    _run_checked(["cmake", "--build", build, "-j", jobs, "--target", "crispasr-quantize"])
    q = _find_quantizer()
    if not q:
        raise RuntimeError("CrispASR quantizer build finished but crispasr-quantize was not found")
    return q


def _install_moss_hf(m: ModelInfo, dest: Path) -> Path:
    """Download the official HF checkpoint, convert with CrispASR, then quantize."""
    converter = _ensure_moss_converter_source()
    repo_id = m.source if "/" in m.source else "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    quant = (m.quant or "q8_0").lower()

    work_root = DATA_HOME / "tmp" / f"moss-import-{m.id}"
    tools_root = DATA_HOME / "tools" / "moss-converter"
    venv = tools_root / "venv"
    shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)
    tools_root.mkdir(parents=True, exist_ok=True)

    try:
        if not (venv / "bin/python").exists():
            print("Creating isolated MOSS conversion environment…", flush=True)
            _run_checked(["python3", "-m", "venv", venv])
        py = venv / "bin/python"
        pip = [py, "-m", "pip"]
        _run_checked([*pip, "install", "-q", "--upgrade", "pip"])

        # Force the CPU PyTorch wheel: conversion only needs tensor loading and
        # should not drag CUDA runtime packages onto the machine.
        print("Preparing MOSS conversion dependencies (one-time)…", flush=True)
        _run_checked([*pip, "install", "-q", "--index-url", "https://download.pytorch.org/whl/cpu", "torch"])
        _run_checked([*pip, "install", "-q", "numpy", "safetensors", "huggingface_hub", "transformers", "gguf"])

        f16 = work_root / "moss-transcribe-diarize-0.9b-f16.gguf"
        hf_cache = work_root / "hf-cache"
        env = os.environ.copy()
        env["HF_HOME"] = str(hf_cache)
        print(f"Downloading {repo_id} and converting it with CrispASR…", flush=True)
        _run_checked([py, converter, "--input", repo_id, "--output", f16, "--outtype", "f16"], env=env)
        if not f16.is_file() or f16.stat().st_size < 100_000_000:
            raise RuntimeError("MOSS F16 conversion did not produce a valid GGUF")

        part = dest.with_suffix(dest.suffix + ".part")
        part.unlink(missing_ok=True)
        if quant == "f16":
            os.replace(f16, part)
        else:
            q = _ensure_quantizer()
            print(f"Quantizing MOSS to {quant.upper()}…", flush=True)
            _run_checked([q, f16, part, quant])
        if not part.is_file() or part.stat().st_size < 100_000_000:
            raise RuntimeError("MOSS quantization did not produce a valid GGUF")
        os.replace(part, dest)
        print(f"Installed: {dest}", flush=True)
        return dest
    finally:
        # Keep the small reusable Python environment, but never retain the
        # 1.83 GB source checkpoint or the F16 intermediate after a run.
        shutil.rmtree(work_root, ignore_errors=True)


def _download_gz(url: str, dest: Path, *, sha256: str | None = None) -> Path:
    """Download a .gz URL and decompress it to dest (atomic via .part files)."""
    import gzip

    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required to download models")
    part_gz = dest.with_suffix(dest.suffix + ".part.gz")
    part_gz.unlink(missing_ok=True)
    subprocess.run([curl, "-L", "--fail", "--retry", "3", "--retry-delay", "2",
                    "-C", "-", "-o", str(part_gz), url], check=True)
    if sha256:
        got = _sha256(part_gz)
        if got != sha256.lower():
            part_gz.unlink(missing_ok=True)
            raise RuntimeError(f"SHA256 mismatch: expected {sha256}, got {got}")
    part = dest.with_suffix(dest.suffix + ".part")
    part.unlink(missing_ok=True)
    with gzip.open(part_gz, "rb") as src, part.open("wb") as out:
        shutil.copyfileobj(src, out, length=1024 * 1024)
    part_gz.unlink(missing_ok=True)
    os.replace(part, dest)
    return dest


def _tinyasr_vad_url(m: ModelInfo) -> str:
    parsed = urllib.parse.urlparse(m.url)
    parts = [urllib.parse.unquote(x) for x in parsed.path.split("/") if x]
    if parsed.netloc.lower() in ("huggingface.co", "www.huggingface.co") and len(parts) >= 2:
        return (f"https://huggingface.co/{parts[0]}/{parts[1]}"
                "/resolve/main/models/silero_vad.onnx.gz?download=true")
    if "/" in m.source and not m.source.startswith("http"):
        return (f"https://huggingface.co/{m.source}"
                "/resolve/main/models/silero_vad.onnx.gz?download=true")
    raise RuntimeError(f"Cannot locate Silero VAD companion for {m.id}")


def _install_tinyasr_hf(m: ModelInfo, dest: Path) -> Path:
    """Download the .tzf.gz pack and Silero VAD, storing both decompressed."""
    ensure_dirs()
    print(f"Downloading {m.title} ({m.approx_size})...")
    _download_gz(m.url, dest, sha256=m.sha256)
    _download_gz(_tinyasr_vad_url(m), tinyasr_vad_path(m.id))
    print(f"Installed: {dest}")
    return dest


def install(model_id: str) -> Path:
    ensure_dirs()
    m = info(model_id)
    dest = path_for(model_id)
    if installed(model_id):
        # TinyASR sha256 (if any) covers the .gz download, not the .tzf.
        if m.sha256 and m.installer != "tinyasr-hf" and _sha256(dest) != m.sha256:
            print(f"Checksum mismatch for existing {dest}; re-downloading")
        else:
            print(f"Already installed: {dest}")
            return dest

    if m.installer == "moss-hf":
        return _install_moss_hf(m, dest)

    if m.installer == "tinyasr-hf":
        return _install_tinyasr_hf(m, dest)

    part = dest.with_suffix(dest.suffix + ".part")
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required to download models")
    cmd = [curl, "-L", "--fail", "--retry", "3", "--retry-delay", "2", "-C", "-", "-o", str(part), m.url]
    print(f"Downloading {m.title} ({m.approx_size})...")
    subprocess.run(cmd, check=True)
    if m.sha256:
        got = _sha256(part)
        if got != m.sha256:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"SHA256 mismatch: expected {m.sha256}, got {got}")
    os.replace(part, dest)
    print(f"Installed: {dest}")
    return dest

def remove(model_id: str) -> None:
    p = path_for(model_id)
    existed = p.is_file() or p.is_symlink()
    p.unlink(missing_ok=True)
    part = p.with_suffix(p.suffix + ".part")
    part.unlink(missing_ok=True)
    try:
        if is_tinyasr_model(info(model_id)):
            tinyasr_vad_path(model_id).unlink(missing_ok=True)
    except ValueError:
        pass
    if existed:
        print(f"Removed: {p}")
    else:
        print(f"Nothing to remove: {p} was not present")
