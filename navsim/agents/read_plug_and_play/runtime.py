"""Set the write boundary before loading CUDA, plotting or nuPlan."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from .config import DAY, FROZEN_SHA256, OUTPUT, REPO

_ACTIVE = False


class Ruleset(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def landlock():
    if platform.machine() not in ("x86_64", "aarch64"):
        raise RuntimeError("Landlock syscall numbers are configured for x86_64 and aarch64")
    libc = ctypes.CDLL(None, use_errno=True)

    def checked(result):
        if result < 0:
            errno = ctypes.get_errno()
            raise OSError(errno, os.strerror(errno))
        return result

    abi = checked(libc.syscall(444, 0, 0, 1))
    if abi < 3:
        raise RuntimeError("Landlock ABI 3 or newer is required to restrict truncation")
    access = (1 << 1) | sum(1 << bit for bit in range(4, 15))
    rules = Ruleset(access)
    fd = checked(libc.syscall(444, ctypes.byref(rules), ctypes.sizeof(rules), 0))
    try:
        devices = [Path("/dev/null"), Path("/dev/shm"), *Path("/dev").glob("nvidia*")]
        devices.append(Path("/proc"))  # CUDA names threads through /proc/self/task/<tid>/comm.
        for path in (DAY, *devices):
            if not path.exists():
                continue
            parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                allowed = access if path in (DAY, Path("/dev/shm")) else ((1 << 1) | (1 << 14))
                rule = PathRule(allowed, parent)
                checked(libc.syscall(445, fd, 1, ctypes.byref(rule), 0))
            finally:
                os.close(parent)
        checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        checked(libc.syscall(446, fd, 0))
    finally:
        os.close(fd)
    return abi


def configure(runtime_dir=None):
    global _ACTIVE
    if _ACTIVE:
        return
    if DAY.resolve() != DAY:
        raise RuntimeError("Runtime root must not be redirected by a symlink")
    DAY.mkdir(parents=True, exist_ok=True)
    abi = landlock()
    short_tmp = DAY / "tmp"
    if len(str(short_tmp)) >= 60:
        raise RuntimeError("Stage 1 TMPDIR exceeds the AF_UNIX length budget")
    for name in ("TMPDIR", "TMP", "TEMP"):
        os.environ[name] = str(short_tmp)
    runtime = DAY / "rt" if runtime_dir is None else runtime_dir
    caches = OUTPUT / "runtime_cache" if runtime_dir is None else runtime / "runtime_cache"
    paths = {
        "XDG_CACHE_HOME": caches / "xdg",
        "XDG_CONFIG_HOME": runtime / "config",
        "XDG_DATA_HOME": runtime / "data",
        "XDG_STATE_HOME": runtime / "state",
        "MPLCONFIGDIR": caches / "matplotlib",
        "TORCH_HOME": caches / "torch",
        "CUDA_CACHE_PATH": caches / "cuda",
        "TRITON_CACHE_DIR": caches / "triton",
        "TORCHINDUCTOR_CACHE_DIR": caches / "inductor",
        "NUMBA_CACHE_DIR": caches / "numba",
        "HF_HOME": caches / "hf",
    }
    for path in (short_tmp, runtime, *paths.values()):
        path.mkdir(parents=True, exist_ok=True)
    os.environ.update({key: str(value) for key, value in paths.items()})
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", GDAL_PAM_ENABLED="NO",
                      TORCH_NCCL_ENABLE_MONITORING="0", READ_LANDLOCK_ABI=str(abi))
    sys.dont_write_bytecode = True
    tempfile.tempdir = str(short_tmp)
    _ACTIVE = True


def output_path(path, *, root=OUTPUT):
    path = Path(path).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"READ outputs must stay under {root}: {path}")
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen():
    actual = {str(path.relative_to(REPO)): sha256(path) for path in FROZEN_SHA256}
    expected = {str(path.relative_to(REPO)): digest for path, digest in FROZEN_SHA256.items()}
    if actual != expected:
        raise RuntimeError(f"Frozen asset checksum mismatch: {actual}")
    return actual


def write_json(path, value, *, root=OUTPUT):
    path = output_path(path, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        pending = Path(file.name)
        try:
            json.dump(value, file, indent=2, allow_nan=False)
            file.write("\n")
            file.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def gpu_inventory():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,2,3,5":
        raise RuntimeError("Use CUDA_VISIBLE_DEVICES=0,2,3,5")
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
         "--format=csv"], text=True
    )


def stage_maps(source):
    source = Path(source).resolve(strict=True)
    target = DAY / "rt/maps"
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if path.is_file() and ".maplocks" not in relative.parts:
            link = target / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                link.symlink_to(path.resolve(strict=True))
            except FileExistsError:
                if not link.is_symlink() or link.resolve() != path.resolve():
                    raise
    os.environ["NUPLAN_MAPS_ROOT"] = str(target)
    return target
