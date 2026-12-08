"""Local runtime paths and write isolation for Option 2A entry points."""

import ctypes
import os
from pathlib import Path
import sys
import tempfile

from .dual_branch_config import DATASET_ROOT, DAY

RUNTIME = DAY / "rt/option2a"
TEMP = DAY / "tmp"
_PROTECTED = False


def output_path(path):
    path = Path(path).resolve()
    if DAY not in path.parents:
        raise ValueError(f"Option 2A outputs must be below {DAY}: {path}")
    return path


def configure_runtime():
    """Direct library caches, worker sockets and map locks into logs/1208."""
    if DAY.resolve() != DAY or TEMP.resolve() != TEMP or len(os.fsencode(TEMP)) >= 60:
        raise ValueError(f"Unsafe Option 2A runtime path: {TEMP}")
    paths = {
        "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config", "XDG_STATE_HOME": "state",
        "XDG_DATA_HOME": "data", "XDG_RUNTIME_DIR": "xdg-runtime",
        "MPLCONFIGDIR": "matplotlib", "TORCH_HOME": "cache/torch", "TORCH_EXTENSIONS_DIR": "cache/extensions",
        "CUDA_CACHE_PATH": "cache/cuda", "HF_HOME": "cache/huggingface", "NUMBA_CACHE_DIR": "cache/numba",
        "TORCHINDUCTOR_CACHE_DIR": "cache/inductor", "TRITON_CACHE_DIR": "cache/triton",
        "PYTHONPYCACHEPREFIX": "pycache", "NUPLAN_MAPS_ROOT": "maps",
    }
    for key, suffix in paths.items():
        path = RUNTIME / suffix
        if path.resolve() != path:
            raise ValueError(f"Unexpected runtime symlink: {path}")
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    TEMP.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(TEMP), TEMP=str(TEMP), TMP=str(TEMP), GDAL_PAM_ENABLED="NO",
                      PYTHONDONTWRITEBYTECODE="1", CUDA_DEVICE_ORDER="PCI_BUS_ID")
    tempfile.tempdir = str(TEMP)
    sys.dont_write_bytecode = True


def restrict_writes():
    """Limit filesystem mutations to logs/1208 and required kernel interfaces."""
    global _PROTECTED
    if _PROTECTED:
        return
    if os.uname().machine not in ("x86_64", "aarch64"):
        raise RuntimeError("Option 2A write isolation requires Linux Landlock")
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 3:
        raise RuntimeError(f"Option 2A requires Landlock ABI >= 3, got {abi}")
    write, truncate = 1 << 1, 1 << 14
    mutations = write | truncate | sum(1 << bit for bit in range(4, 14))

    def checked(result):
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    policy = checked(libc.syscall(444, ctypes.byref(ctypes.c_uint64(mutations)), 8, 0))
    try:
        writable = [(DAY, mutations), (Path("/proc"), write | truncate),
                    (Path("/dev/shm"), write | truncate | (1 << 5) | (1 << 8) | (1 << 13))]
        devices = [Path("/dev/null"), *Path("/dev").glob("nvidia*"), *Path("/dev/nvidia-caps").glob("*")]
        writable.extend((path, write) for path in devices if path.is_char_device())
        for path, access in writable:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                checked(libc.syscall(445, policy, 1, ctypes.byref(PathRule(access, fd)), 0))
            finally:
                os.close(fd)
        checked(libc.prctl(38, 1, 0, 0, 0))
        checked(libc.syscall(446, policy, 0))
    finally:
        os.close(policy)
    _PROTECTED = True


def stage_maps():
    """Keep nuPlan locks beside local links to the original map inputs."""
    from navsim.common import dataclasses

    source = (DATASET_ROOT / "maps").resolve(strict=True)
    target = RUNTIME / "maps"
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if ".maplocks" in relative.parts or not path.is_file():
            continue
        link = target / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(path)
        except FileExistsError:
            if not link.is_symlink() or link.resolve() != path.resolve():
                raise
    dataclasses.NUPLAN_MAPS_ROOT = str(target)
