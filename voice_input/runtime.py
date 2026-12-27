from __future__ import annotations
import os
import shutil
import subprocess
import shlex
from pathlib import Path
from .paths import CRISP_SRC, RUNTIME_DIR, ensure_dirs

REPO = "https://github.com/CrispStrobe/CrispASR.git"

def build_dir(backend: str) -> Path:
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    return CRISP_SRC / f"build-{backend}"

def binary_candidates(backend: str):
    b = build_dir(backend)
    return [b / "bin/crispasr", b / "bin/crispasr-cli", b / "crispasr", b / "crispasr-cli"]

def binary(backend: str) -> Path | None:
    for p in binary_candidates(backend):
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None

def lid_binary_candidates(backend: str):
    b = build_dir(backend)
    return [b / "bin/crispasr-lid", b / "crispasr-lid"]

def lid_binary(backend: str) -> Path | None:
    for p in lid_binary_candidates(backend):
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None

def _compiled_backends(exe: Path | None) -> set[str]:
    """Return ggml backends compiled into a CrispASR executable.

    CrispASR does not expose the short startup banner through ``--version`` on
    every revision.  ``--diagnostics`` is the supported build-info surface and
    prints ``ggml backends : cpu,cuda,...`` before probing devices.  Parse that
    first, while retaining the banner parser as a compatibility fallback.
    """
    if not exe:
        return set()
    import re

    outputs: list[str] = []
    for flag in ("--diagnostics", "--diag"):
        try:
            proc = subprocess.run(
                [str(exe), flag], text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=12, check=False,
            )
            out = proc.stdout or ""
            outputs.append(out)
            m = re.search(r"^\s*ggml\s+backends\s*:\s*([^\r\n]+)", out, re.I | re.M)
            if m:
                return {x.strip().lower() for x in m.group(1).split(",") if x.strip()}
            m = re.search(r"\[backends:\s*([^\]]+)\]", out, re.I)
            if m:
                return {x.strip().lower() for x in m.group(1).split(",") if x.strip()}
        except (subprocess.TimeoutExpired, OSError):
            continue

    # Last-resort compatibility path for older CrispASR builds where invoking
    # the CLI with no model still prints the short banner before usage text.
    try:
        proc = subprocess.run(
            [str(exe), "--help"], text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=8, check=False,
        )
        out = proc.stdout or ""
        m = re.search(r"\[backends:\s*([^\]]+)\]", out, re.I)
        if m:
            return {x.strip().lower() for x in m.group(1).split(",") if x.strip()}
    except (subprocess.TimeoutExpired, OSError):
        pass
    return set()


def cuda_build_valid(exe: Path | None = None) -> bool:
    exe = exe or binary("cuda")
    return bool(exe and "cuda" in _compiled_backends(exe))


def installed(backend: str) -> bool:
    exe = binary(backend)
    if backend == "cuda":
        return cuda_build_valid(exe)
    return exe is not None


def cpu_acceleration_installed() -> str | None:
    """Return how the existing CPU build was configured: native/openblas/unknown."""
    cache = build_dir("cpu") / "CMakeCache.txt"
    if not cache.exists():
        return None
    try:
        text = cache.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return "unknown"
    for line in text.splitlines():
        if line.startswith("GGML_BLAS:BOOL="):
            value = line.split("=", 1)[1].strip().upper()
            return "openblas" if value in {"ON", "TRUE", "1", "YES"} else "native"
    return "unknown"

def ensure_lid_helper(backend: str, jobs: int | None = None) -> Path | None:
    """Build the tiny text-LID helper inside an existing CrispASR build tree.

    This does not rebuild the ASR runtime itself. It only adds the separate
    crispasr-lid executable used by Russian+English output validation.
    """
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    found = lid_binary(backend)
    if found:
        return found
    b = build_dir(backend)
    if not (b / "CMakeCache.txt").exists():
        # No configured build tree yet; a normal runtime install will configure it.
        install(backend, jobs=jobs)
        found = lid_binary(backend)
        if found:
            return found
    _run(["cmake", "--build", b, "-j", str(jobs or (os.cpu_count() or 8)), "--target", "crispasr-lid"])
    return lid_binary(backend)

def _run(cmd, cwd=None, *, log_path: Path | None = None, env=None):
    printable = "+ " + " ".join(shlex.quote(str(x)) for x in cmd)
    print(printable)
    if log_path is None:
        subprocess.run([str(x) for x in cmd], cwd=cwd, check=True, env=env)
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(
        [str(x) for x in cmd],
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    output = (p.stdout or "").rstrip()
    with log_path.open("a", encoding="utf-8") as f:
        f.write(printable + "\n")
        if output:
            f.write(output + "\n")
    if output:
        print(output)
    if p.returncode:
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        useful = next((line for line in reversed(lines) if not line.startswith("-- ")), None)
        detail = useful or f"exit code {p.returncode}"
        raise RuntimeError(f"CUDA/runtime build failed: {detail} · log: {log_path}")



def _major_version(executable: str) -> int | None:
    try:
        p = subprocess.run([executable, "--version"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5, check=False)
        import re
        m = re.search(r"(?:gcc|g\+\+|release)\D*(\d+)(?:\.\d+)?", p.stdout or "", re.I)
        return int(m.group(1)) if m else None
    except Exception:
        return None

def _nvcc_release(nvcc: str) -> tuple[int, int] | None:
    try:
        p = subprocess.run([nvcc, "--version"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5, check=False)
        import re
        m = re.search(r"release\s+(\d+)\.(\d+)", p.stdout or "", re.I)
        return (int(m.group(1)), int(m.group(2))) if m else None
    except Exception:
        return None

def _cuda_host_compiler(nvcc: str) -> tuple[str | None, str | None]:
    """Pick an NVCC-compatible host C++ compiler.

    CUDA 13.3 supports GCC through 15.x; Fedora 44 ships GCC 16. CUDA 13.4
    added GCC 16 support. Prefer g++-15 automatically for CUDA <= 13.3.
    Returns (path, reason).
    """
    nv = _nvcc_release(nvcc)
    system_cxx = shutil.which("g++")
    system_major = _major_version(system_cxx) if system_cxx else None
    if nv and nv < (13, 4) and system_major and system_major >= 16:
        for name in ("g++-15", "g++15", "g++-14", "g++-13"):
            cxx = shutil.which(name)
            if cxx:
                return cxx, f"CUDA {nv[0]}.{nv[1]} + GCC {system_major}: using compatibility host compiler {cxx}"
        return None, (
            f"CUDA {nv[0]}.{nv[1]} does not support Fedora 44's GCC {system_major}. "
            "Install a GCC 15 compatibility compiler (for example gcc15-c++) or upgrade to CUDA 13.4+, then rebuild."
        )
    return system_cxx, None

def _cuda_compute_capability() -> tuple[str | None, str | None]:
    """Return (GPU name, CMake CUDA architecture) for the first NVIDIA GPU.

    Newer Blackwell cards report compute capability 12.x. ggml CUDA expects the
    architecture-specific 120a/121a targets rather than relying on CMake's
    `native` probing, which is still fragile on some CMake/CUDA combinations.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None
    try:
        name_p = subprocess.run(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=5, check=False,
        )
        cap_p = subprocess.run(
            [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=5, check=False,
        )
        name = next((x.strip() for x in (name_p.stdout or "").splitlines() if x.strip()), None)
        cap = next((x.strip() for x in (cap_p.stdout or "").splitlines() if x.strip()), None)
        if cap:
            parts = cap.split(".", 1)
            major = int(parts[0])
            minor = int(parts[1]) if len(parts) > 1 else 0
            number = major * 10 + minor
            # ggml converts Blackwell 12X to architecture-specific 12Xa. Pass it
            # explicitly so CMake never has to infer `native` on RTX 50-series.
            arch = f"{number}a-real" if major >= 12 else f"{number}-real"
            return name, arch
        if name and ("RTX 50" in name.upper() or "BLACKWELL" in name.upper()):
            return name, "120a-real"
        return name, None
    except Exception:
        return None, None

def ensure_source():
    ensure_dirs()
    if not (CRISP_SRC / ".git").exists():
        shutil.rmtree(CRISP_SRC, ignore_errors=True)
        _run(["git", "clone", "--recursive", "--depth", "1", REPO, CRISP_SRC])
    else:
        # Do not forcibly reset local source on every run. Just make sure the submodules exist.
        _run(["git", "-C", CRISP_SRC, "submodule", "sync", "--recursive"])
        _run(["git", "-C", CRISP_SRC, "submodule", "update", "--init", "--recursive"])

def install(backend: str, jobs: int | None = None, rebuild: bool = False) -> Path:
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    if installed(backend) and not rebuild:
        p = binary(backend)
        print(f"Runtime already installed: {p}")
        return p
    # A previous Voice Input version could mark a CPU-only executable in
    # build-cuda as successful. Never reuse that tree: force a clean CUDA
    # configure so stale CMake cache/linkage cannot survive the fix.
    if backend == "cuda" and binary("cuda") is not None and not cuda_build_valid():
        rebuild = True
    ensure_source()
    b = build_dir(backend)
    if rebuild:
        shutil.rmtree(b, ignore_errors=True)
    args = [
        "cmake", "-S", CRISP_SRC, "-B", b,
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if backend == "cuda":
        # CUDA and ggml CPU fallback coexist in the same build. Do not force the
        # ggml OpenBLAS backend here: CrispASR documents BLAS as optional and
        # GGML_BLAS defaults off on Linux. Keeping it off also avoids the same
        # OpenBLAS threading path that made Whisper much slower on this machine.
        # Do not rely on GGML_NATIVE -> CMAKE_CUDA_ARCHITECTURES=native for
        # NVIDIA builds. In particular, Blackwell / RTX 50-series cards have
        # had CMake native-architecture probing failures. Detect the compute
        # capability with nvidia-smi and pin a real architecture explicitly.
        gpu_name, cuda_arch = _cuda_compute_capability()
        args += ["-DGGML_CUDA=ON", "-DGGML_BLAS=OFF", "-DGGML_NATIVE=OFF", "-DGGML_BACKEND_DL=OFF", "-DBUILD_SHARED_LIBS=OFF"]
        if cuda_arch:
            args += [f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}"]
    else:
        # 0.9.14: native ggml threading is the CPU default. On Whisper workloads
        # OpenBLAS can serialize expensive matmuls and make -t N ineffective.
        # The user can still explicitly select OpenBLAS from the Runtime page.
        from .config import Config
        mode = Config.load().cpu_acceleration
        if mode not in ("native", "openblas"):
            mode = "native"
        args += ["-DGGML_CUDA=OFF", "-DGGML_NATIVE=ON"]
        if mode == "openblas":
            args += ["-DGGML_BLAS=ON", "-DGGML_BLAS_VENDOR=OpenBLAS"]
        else:
            args += ["-DGGML_BLAS=OFF"]
    build_log = RUNTIME_DIR / f"build-{backend}.log"
    try:
        build_log.unlink(missing_ok=True)
    except OSError:
        pass
    cmake_env = os.environ.copy()
    if backend == "cuda":
        nvcc = shutil.which("nvcc")
        if not nvcc:
            raise RuntimeError("CUDA compiler nvcc was not found in PATH. Install/activate the CUDA Toolkit first.")
        # gpu_name/cuda_arch were already resolved once in the cmake-args
        # branch above; reuse them instead of probing nvidia-smi again.
        host_cxx, host_note = _cuda_host_compiler(nvcc)
        if host_cxx is None:
            raise RuntimeError(host_note or "No NVCC-compatible host C++ compiler was found")
        host_cc = host_cxx.replace("g++", "gcc") if "g++" in Path(host_cxx).name else shutil.which("gcc")
        cmake_env["CUDACXX"] = nvcc
        cmake_env["NVCC_CCBIN"] = host_cxx
        args += [f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCMAKE_CUDA_HOST_COMPILER={host_cxx}"]
        # Keep the ordinary C/C++ side on the matching compatibility toolchain when available.
        if host_cc and Path(host_cc).exists():
            args += [f"-DCMAKE_C_COMPILER={host_cc}", f"-DCMAKE_CXX_COMPILER={host_cxx}"]
        with build_log.open("a", encoding="utf-8") as f:
            f.write(f"nvcc: {nvcc}\n")
            f.write(f"gpu: {gpu_name or 'unknown'}\n")
            f.write(f"cmake cuda architecture: {cuda_arch or 'auto'}\n")
            f.write(f"cuda host cxx: {host_cxx}\n")
            if host_note:
                f.write(f"note: {host_note}\n")
        _run([nvcc, "--version"], log_path=build_log, env=cmake_env)
    _run(args, log_path=build_log, env=cmake_env)
    _run(["cmake", "--build", b, "-j", str(jobs or (os.cpu_count() or 8)), "--target", "crispasr-cli"], log_path=build_log, env=cmake_env)
    # Build the standalone text language detector too. It is tiny and lets the
    # mixed RU+EN mode reject accidental Swedish/German/etc. transcripts.
    # Best-effort: if this target fails, the main runtime is still valid and
    # the daemon simply runs without the LID guard (lid_binary() -> None).
    try:
        _run(["cmake", "--build", b, "-j", str(jobs or (os.cpu_count() or 8)), "--target", "crispasr-lid"], log_path=build_log, env=cmake_env)
    except RuntimeError as e:
        warning = f"crispasr-lid build failed: {e}"
        print(f"Warning: {warning}; RU+EN language guard will be disabled", flush=True)
        with build_log.open("a", encoding="utf-8") as f:
            f.write(f"warning: {warning}\n")
    p = binary(backend)
    if not p:
        raise RuntimeError(f"CrispASR built but executable was not found in {b}")
    if backend == "cuda":
        backends = _compiled_backends(p)
        with build_log.open("a", encoding="utf-8") as f:
            f.write(f"compiled backends: {','.join(sorted(backends)) or 'unknown'}\n")
        if "cuda" not in backends:
            raise RuntimeError(
                "CUDA build produced a CPU-only CrispASR binary. "
                f"Compiled backends: {','.join(sorted(backends)) or 'unknown'}. "
                f"The build is rejected; see {build_log}"
            )
    print(f"Runtime installed: {p}")
    return p
