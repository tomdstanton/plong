r"""Zero-copy C-ABI loader and PEP 688 `PlBuf` memory marshaler (`Native`)."""

import ctypes
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Buffer, Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Never, final

import numpy as np
from baclib.types import Types


class PlBuf(ctypes.Structure):
    _fields_ = (
        ("ptr", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
        ("cap", ctypes.c_size_t),
        ("elem_size", ctypes.c_size_t),
        ("elem_align", ctypes.c_size_t),
    )


class PlSeqsView(ctypes.Structure):
    _fields_ = (
        ("seqs", ctypes.c_void_p),
        ("seqs_len", ctypes.c_size_t),
        ("offsets", ctypes.c_void_p),
        ("lengths", ctypes.c_void_p),
        ("n_seqs", ctypes.c_size_t),
    )


class PlIntervalsView(ctypes.Structure):
    _fields_ = (
        ("starts", ctypes.c_void_p),
        ("ends", ctypes.c_void_p),
        ("strands", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
    )


@final
class _RustBufOwner(Buffer):
    __slots__ = ("_buf", "_lib", "_nbytes", "_raw")

    def __init__(self, buf: PlBuf, lib: ctypes.CDLL, nbytes: int) -> None:
        self._buf: PlBuf | None = buf
        self._lib = lib
        self._nbytes = int(nbytes)
        self._raw = (ctypes.c_uint8 * self._nbytes).from_address(int(buf.ptr))

    def __len__(self) -> int:
        return self._nbytes

    def __buffer__(self, flags: int, /) -> memoryview:
        del flags
        return memoryview(self._raw)

    def __del__(self) -> None:
        buf = self._buf
        if buf is not None:
            self._buf = None
            self._lib.pl_free_buf(ctypes.byref(buf))


@final
class Native:
    _lock: ClassVar[threading.Lock] = threading.Lock()
    _lib: ClassVar[ctypes.CDLL | None] = None
    _EMPTY_BY_DTYPE: ClassVar[dict[np.dtype[Any], np.ndarray[Any, Any]]] = {
        np.dtype(np.bool_): Types.EMPTY_BOOL,
        np.dtype(np.int8): Types.EMPTY_I8,
        np.dtype(np.uint8): Types.EMPTY_U8,
        np.dtype(np.int16): Types.EMPTY_I16,
        np.dtype(np.uint16): Types.EMPTY_U16,
        np.dtype(np.int32): Types.EMPTY_I32,
        np.dtype(np.uint32): Types.EMPTY_U32,
        np.dtype(np.int64): Types.EMPTY_I64,
        np.dtype(np.uint64): Types.EMPTY_U64,
        np.dtype(np.float32): Types.EMPTY_F32,
        np.dtype(np.float64): Types.EMPTY_F64,
    }

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("Native is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _lib_filenames() -> tuple[str, str]:
        match sys.platform:
            case "darwin":
                return "libplong_core.dylib", "_plong_core.dylib"
            case "win32":
                return "plong_core.dll", "_plong_core.dll"
            case _:
                return "libplong_core.so", "_plong_core.so"

    @staticmethod
    def _find_cargo() -> str:
        if found := shutil.which("cargo"):
            return found
        fallback = Path.home() / ".cargo" / "bin" / ("cargo.exe" if sys.platform == "win32" else "cargo")
        if fallback.is_file():
            return str(fallback)
        raise RuntimeError("`cargo` executable not found; install Rust (>= 1.89) to build plong-core.")

    @classmethod
    def _maybe_rebuild_dev_lib(cls, native_dir: Path, dst_lib: Path, built_name: str) -> None:
        if dst_lib.is_file() and os.environ.get("PLONG_SKIP_REBUILD"):
            return
        repo_root = native_dir.parent.parent.parent
        rust_dir = repo_root / "rust"
        manifest = rust_dir / "Cargo.toml"
        src_dir = rust_dir / "src"
        if not manifest.is_file() or not src_dir.is_dir():
            return
        watched = [manifest, *src_dir.rglob("*.rs")]
        newest_src = max(p.stat().st_mtime for p in watched)
        if dst_lib.is_file() and dst_lib.stat().st_mtime >= newest_src:
            return
        cargo = cls._find_cargo()
        env = dict(os.environ)
        env["RUSTC_WRAPPER"] = ""
        env["PATH"] = f"{Path(cargo).parent}{os.pathsep}{env.get('PATH', '')}"
        try:
            subprocess.run(
                [cargo, "build", "--config", 'build.rustc-wrapper=""', "--release", "--manifest-path", str(manifest)],
                check=True,
                env=env,
            )
        except subprocess.CalledProcessError, OSError:
            if dst_lib.is_file():
                return
            raise
        tmp_dst = dst_lib.with_name(f"{dst_lib.name}.tmp.{os.getpid()}")
        shutil.copy2(rust_dir / "target" / "release" / built_name, tmp_dst)
        os.replace(tmp_dst, dst_lib)

    @staticmethod
    def bind_specs(lib: ctypes.CDLL, specs: Sequence[tuple[str, list[Any], Any]]) -> ctypes.CDLL:
        for fn_name, argtypes, restype in specs:
            fn = getattr(lib, fn_name)
            fn.argtypes = argtypes
            fn.restype = restype
        return lib

    @classmethod
    def bind_lazy(cls, owner: Any, specs_fn: Callable[[], Sequence[tuple[str, list[Any], Any]]]) -> ctypes.CDLL:
        lib = cls.lib()
        if getattr(owner, "_bound_lib", None) is lib:
            return lib
        with cls._lock:
            if getattr(owner, "_bound_lib", None) is not lib:
                cls.bind_specs(lib, specs_fn())
                owner._bound_lib = lib
        return lib

    @classmethod
    def lib(cls) -> ctypes.CDLL:
        if (loaded := cls._lib) is not None:
            return loaded
        with cls._lock:
            if (loaded := cls._lib) is not None:
                return loaded
            native_dir = Path(__file__).resolve().parent
            built_name, dst_name = cls._lib_filenames()
            dst_lib = native_dir / dst_name
            cls._maybe_rebuild_dev_lib(native_dir, dst_lib, built_name)
            if not dst_lib.is_file():
                raise FileNotFoundError(f"Missing native Rust library at {dst_lib}")
            loaded = ctypes.CDLL(str(dst_lib))
            cls.bind_specs(loaded, (("pl_free_buf", [ctypes.POINTER(PlBuf)], None),))
            cls._lib = loaded
            return loaded

    @staticmethod
    def ptr(arr: np.ndarray[Any, Any]) -> int:
        return int(arr.ctypes.data) if arr.size > 0 else 0

    @classmethod
    def seqs_view(cls, seqs: Any) -> PlSeqsView:
        if seqs is None or len(seqs) == 0:
            return PlSeqsView(seqs=0, seqs_len=0, offsets=0, lengths=0, n_seqs=0)
        return PlSeqsView(
            seqs=cls.ptr(seqs.seqs),
            seqs_len=len(seqs.seqs),
            offsets=cls.ptr(seqs.offsets),
            lengths=cls.ptr(seqs.lengths),
            n_seqs=len(seqs.offsets),
        )

    @classmethod
    def intervals_view(cls, intervals: Any) -> PlIntervalsView:
        if intervals is None or len(intervals) == 0:
            return PlIntervalsView(starts=0, ends=0, strands=0, len=0)
        return PlIntervalsView(
            starts=cls.ptr(intervals.starts),
            ends=cls.ptr(intervals.ends),
            strands=cls.ptr(intervals.strands),
            len=len(intervals.starts),
        )

    @classmethod
    def take_array(cls, buf: PlBuf, dtype: Any) -> np.ndarray[Any, Any]:
        dt = np.dtype(dtype)
        lib = cls.lib()
        n = int(buf.len)
        if n == 0 or not buf.ptr:
            if buf.ptr:
                lib.pl_free_buf(ctypes.byref(buf))
            if (cached := cls._EMPTY_BY_DTYPE.get(dt)) is not None:
                return cached
            out = np.empty(0, dtype=dt)
            out.flags.writeable = False
            return out
        owner = _RustBufOwner(buf, lib, n * dt.itemsize)
        arr = np.frombuffer(owner, dtype=dt, count=n)
        arr.flags.writeable = False
        return arr
