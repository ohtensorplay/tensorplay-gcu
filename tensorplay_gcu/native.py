"""Build and load out-of-tree native kernels for the GCU backend.

Custom operators have two halves: the Python operator declaration in
:mod:`tensorplay_gcu.library`, and the native kernel that does the work.
This module owns the second half:

* :func:`load` compiles C++ sources against the installed TopsRider stack and
  TensorPlay's ``p10`` headers, then loads the result.  Flags, include paths
  and rpaths are the ones the backend itself builds with, so a custom kernel
  sees the same ABI and the same vendor libraries.
* :func:`load_library` loads an already-built shared object, running its
  ``TENSORPLAY_LIBRARY_IMPL(PrivateUse1, ...)`` static initialisers.
* :func:`function` binds an exported C symbol with ``argtypes``/``restype``
  so a Python custom-op kernel can call it without repeating ctypes setup.
* :func:`load_custom_op_libraries` / :func:`load_from_env` plug prebuilt
  libraries into a process.  ``TENSORPLAY_GCU_CUSTOM_OPS`` is a
  ``os.pathsep``-separated list of files or directories; directories are
  searched for ``*.so`` in sorted order.  Set
  ``TP_GCU_CUSTOM_OPS_STRICT=0`` to warn instead of raising when an entry
  cannot be loaded.

The companion header ``tp_gcu_custom_op.h`` ships under ``include/`` and
provides ``TP_GCU_LIBRARY_IMPL(NAME)``, an alias for
``TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NAME)``, plus ``TP_GCU_EXPORT`` for
symbols consumed through :func:`function`.
"""

from __future__ import annotations

import ctypes
import os
import warnings
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import _build, is_loaded

__all__ = [
    "ENV_CUSTOM_OPS",
    "ENV_CUSTOM_OPS_STRICT",
    "function",
    "include_dirs",
    "load",
    "load_custom_op_libraries",
    "load_from_env",
    "load_inline",
    "load_library",
    "resolve_symbol",
    "sdk_include_dirs",
    "sdk_libraries",
    "sdk_library_dirs",
    "sdk_link_flags",
]

ENV_CUSTOM_OPS = "TENSORPLAY_GCU_CUSTOM_OPS"
ENV_CUSTOM_OPS_STRICT = "TP_GCU_CUSTOM_OPS_STRICT"

_HERE = Path(__file__).resolve().parent
_INCLUDE_DIR = _HERE / "include"

# dlopen() returns the same handle for the same file, and a second load does
# not re-run static initialisers.  Cache the handles so callers can hold on to
# them and so a directory containing duplicates is only opened once.
_LOADED: dict[str, ctypes.CDLL] = {}


# ---------------------------------------------------------------------------
# Toolchain layout
# ---------------------------------------------------------------------------


def include_dirs() -> list[str]:
    """Header directories shipped with this package for custom kernels."""

    return [str(_INCLUDE_DIR)]


def sdk_include_dirs() -> list[str]:
    """TopsRider include directories (empty in host-simulation mode)."""

    return _build.sdk_include_dirs()


def sdk_library_dirs() -> list[str]:
    """TopsRider library directories (empty in host-simulation mode)."""

    return _build.sdk_library_dirs()


def sdk_libraries(*, eccl: bool = True) -> list[str]:
    """Vendor libraries a native kernel can link against."""

    return _build.sdk_libraries(eccl=eccl)


def sdk_link_flags(*, eccl: bool = True) -> list[str]:
    """Linker flags for the installed TopsRider stack."""

    return _build.sdk_link_flags(eccl=eccl)


def _require_backend(action: str) -> None:
    if not is_loaded():
        raise RuntimeError(
            f"{action} needs the GCU backend; call tensorplay_gcu.load() first"
        )


def _as_path_list(values: Any, *, name: str) -> list[str]:
    if values is None:
        return []
    if isinstance(values, (str, os.PathLike)):
        values = [values]
    if not isinstance(values, Iterable):
        raise TypeError(f"{name} must be a path or an iterable of paths")
    paths: list[str] = []
    for value in values:
        if not isinstance(value, (str, os.PathLike)):
            raise TypeError(
                f"{name} entries must be paths, got {type(value)!r}"
            )
        paths.append(os.fspath(value))
    return paths


def _as_flag_list(values: Any, *, name: str) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        return [values]
    if not isinstance(values, Iterable):
        raise TypeError(f"{name} must be a str or an iterable of str")
    flags: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise TypeError(
                f"{name} entries must be strings, got {type(value)!r}"
            )
        flags.append(value)
    return flags


# ---------------------------------------------------------------------------
# Building a custom kernel
# ---------------------------------------------------------------------------


def load(
    name: str,
    sources: Sequence[str | os.PathLike[str]],
    *,
    extra_cflags: Sequence[str] = (),
    extra_ldflags: Sequence[str] = (),
    extra_include_paths: Sequence[str | os.PathLike[str]] = (),
    build_directory: str | os.PathLike[str] | None = None,
    link_eccl: bool = False,
    require_backend: bool = True,
    verbose: bool = False,
) -> ctypes.CDLL:
    """Compile and load a native custom-kernel library.

    Args:
        name: Identifier used for the output file and the build cache.
        sources: ``.cpp`` sources.  Each source is rebuilt only when it, a
            header named by its depfile, the flags, the compiler or
            ``libp10`` change.
        extra_cflags / extra_ldflags: Appended after the GCU flags, so a
            caller can add feature defines or link an extra library.
        extra_include_paths: Searched before the vendor and runtime headers.
        build_directory: Overrides the default
            ``$TENSORPLAY_EXTENSIONS_DIR`` / ``~/.cache/tensorplay_extensions``
            location.
        link_eccl: Also link ``libeccl`` for kernels that launch collectives.
        require_backend: Refuse to load before ``tensorplay_gcu.load()``.
        verbose: Echo the compiler command.

    Returns:
        The loaded ``ctypes.CDLL``.  Static initialisers have run, so kernels
        registered with ``TP_GCU_LIBRARY_IMPL`` are live.
    """

    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(
            f"extension name must be a valid Python identifier, got {name!r}"
        )
    if require_backend:
        _require_backend("building a custom kernel")

    if isinstance(sources, (str, os.PathLike)):
        sources = [sources]
    if not isinstance(sources, Iterable):
        raise TypeError(
            "sources must be a path or an iterable of paths, got "
            f"{type(sources)!r}"
        )
    source_paths = [
        os.path.abspath(os.fspath(source)) for source in sources
    ]
    if not source_paths:
        raise ValueError("load() needs at least one source file")
    missing = [path for path in source_paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            "custom-kernel sources not found: " + ", ".join(missing)
        )

    from .utils import cpp_extension as ext

    includes = [
        os.path.abspath(path)
        for path in _as_path_list(
            extra_include_paths, name="extra_include_paths"
        )
    ]
    # Match the backend build: TP_GCU selects the vendor path, and the
    # simulation define keeps host-only builds working on a machine without
    # the TopsRider headers. The extension toolchain adds the SDK, package
    # and p10 include directories itself.
    cflags = ["-DTP_GCU=1"]
    if not _build.available():
        cflags.append("-DTP_GCU_SIMULATION=1")
    cflags.extend(_as_flag_list(extra_cflags, name="extra_cflags"))

    return ext.load(
        name,
        source_paths,
        extra_cflags=cflags,
        extra_ldflags=_as_flag_list(extra_ldflags, name="extra_ldflags"),
        extra_include_paths=includes,
        build_directory=(
            None if build_directory is None else os.fspath(build_directory)
        ),
        verbose=verbose,
        is_python_module=False,
        eccl=link_eccl,
    )


def load_inline(
    name: str,
    cpp_sources: str | Sequence[str],
    *,
    extra_cflags: Sequence[str] = (),
    extra_ldflags: Sequence[str] = (),
    extra_include_paths: Sequence[str | os.PathLike[str]] = (),
    build_directory: str | os.PathLike[str] | None = None,
    link_eccl: bool = False,
    require_backend: bool = True,
    verbose: bool = False,
) -> ctypes.CDLL:
    """Compile source strings into a native custom-kernel library.

    Same contract as :func:`load`, but the sources are text. Each text is
    written under a content-addressed name so unchanged text reuses the
    cached object.
    """

    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(
            f"extension name must be a valid Python identifier, got {name!r}"
        )
    if require_backend:
        _require_backend("building a custom kernel")
    from .utils import cpp_extension as ext

    cflags = ["-DTP_GCU=1"]
    if not _build.available():
        cflags.append("-DTP_GCU_SIMULATION=1")
    cflags.extend(_as_flag_list(extra_cflags, name="extra_cflags"))
    return ext.load_inline(
        name,
        cpp_sources,
        extra_cflags=cflags,
        extra_ldflags=_as_flag_list(extra_ldflags, name="extra_ldflags"),
        extra_include_paths=_as_path_list(
            extra_include_paths, name="extra_include_paths"
        ),
        build_directory=(
            None if build_directory is None else os.fspath(build_directory)
        ),
        verbose=verbose,
        is_python_module=False,
        eccl=link_eccl,
    )


# ---------------------------------------------------------------------------
# Loading prebuilt libraries
# ---------------------------------------------------------------------------


def _expand_entries(entries: Iterable[str]) -> list[str]:
    """Expand directories into their shared objects, deduplicating by inode."""

    expanded: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        path = os.path.abspath(os.path.expanduser(entry))
        candidates = [path]
        if os.path.isdir(path):
            candidates = sorted(
                os.path.join(path, name)
                for name in os.listdir(path)
                if name.endswith(".so") or ".so." in name
            )
        for candidate in candidates:
            key = os.path.realpath(candidate)
            if key not in seen:
                seen.add(key)
                expanded.append(candidate)
    return expanded


def load_library(
    path: str | os.PathLike[str],
    *,
    require_backend: bool = True,
    global_symbols: bool = True,
) -> ctypes.CDLL:
    """Load one prebuilt custom-kernel library and run its registrations."""

    if require_backend:
        _require_backend("loading a custom-kernel library")

    full = os.path.abspath(os.path.expanduser(os.fspath(path)))
    if not os.path.isfile(full):
        raise FileNotFoundError(f"custom-kernel library not found: {full}")
    cached = _LOADED.get(os.path.realpath(full))
    if cached is not None:
        return cached

    mode = ctypes.RTLD_GLOBAL if global_symbols else ctypes.RTLD_LOCAL
    try:
        library = ctypes.CDLL(full, mode=mode)
    except OSError as exc:
        raise RuntimeError(
            f"cannot load the custom-kernel library {full}: {exc}"
        ) from exc
    _LOADED[os.path.realpath(full)] = library
    return library


def load_custom_op_libraries(
    *paths: str | os.PathLike[str],
    strict: bool = True,
    require_backend: bool = True,
) -> list[ctypes.CDLL]:
    """Load prebuilt custom-kernel libraries.

    Each path may be a shared object or a directory of shared objects.
    Directories are loaded in sorted order.  With ``strict=False`` a broken
    entry is reported with a warning and the remaining libraries still load.
    """

    if require_backend:
        _require_backend("loading custom-operator libraries")
    entries = _as_path_list(paths, name="paths")
    if not entries:
        return []

    loaded: list[ctypes.CDLL] = []
    failures: list[tuple[str, BaseException]] = []
    for path in _expand_entries(entries):
        try:
            loaded.append(load_library(path, require_backend=False))
        except Exception as exc:
            # mask the others when the caller asked for a best-effort load.
            failures.append((path, exc))
            if strict:
                raise
    if failures and not strict:
        detail = "; ".join(f"{path}: {error}" for path, error in failures)
        warnings.warn(
            "some GCU custom-operator libraries could not be loaded: "
            + detail,
            RuntimeWarning,
            stacklevel=2,
        )
    return loaded


def load_from_env(
    environ: Mapping[str, str] | None = None,
) -> list[ctypes.CDLL]:
    """Load the libraries named by ``TENSORPLAY_GCU_CUSTOM_OPS``.

    Entries are separated with :data:`os.pathsep` (``:`` on Linux).  Loading
    is strict unless ``TP_GCU_CUSTOM_OPS_STRICT`` is ``0``/``false``/``no``.
    Returns the loaded libraries; no variable means no work.
    """

    env = os.environ if environ is None else environ
    raw = env.get(ENV_CUSTOM_OPS, "").strip()
    if not raw:
        return []
    entries = [entry for entry in raw.split(os.pathsep) if entry]
    strict = env.get(ENV_CUSTOM_OPS_STRICT, "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    return load_custom_op_libraries(*entries, strict=strict)


# ---------------------------------------------------------------------------
# Binding exported symbols
# ---------------------------------------------------------------------------


def function(
    library: ctypes.CDLL,
    symbol: str,
    argtypes: Sequence[Any] | None = None,
    restype: Any = ctypes.c_int,
) -> Any:
    """Bind an exported C symbol with ctypes metadata.

    ``argtypes=None`` leaves the platform default in place, which is useful
    for a symbol whose callers always pass explicit ``ctypes`` values.
    """

    if not isinstance(symbol, str) or not symbol:
        raise ValueError(f"symbol must be a non-empty str, got {symbol!r}")
    try:
        fn = getattr(library, symbol)
    except AttributeError as exc:
        raise AttributeError(
            f"the library does not export {symbol!r}"
        ) from exc
    if argtypes is not None:
        fn.argtypes = list(argtypes)
    fn.restype = restype
    return fn


def resolve_symbol(symbol: str):
    """Resolve a function through the global dynamic scope."""

    from .utils import cpp_extension as ext

    return ext.resolve_symbol(symbol)
