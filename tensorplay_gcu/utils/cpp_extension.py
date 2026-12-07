"""Build custom C++ operators for the GCU backend.

GCU kernels are host C++ functions that launch vendor work against tensor
buffers; there is no separate device compiler, so every translation unit is
compiled by the host compiler.  This module is the extension-building toolkit
for those kernels:

* :func:`load` / :func:`load_inline` compile sources per translation unit,
  cache each object and rebuild only when the source, a header named by its
  depfile, the flags, the compiler or ``libp10`` changed;
* :class:`GCUExtension` + :class:`BuildExtension` provide the ``setup.py``
  path and honour ``define_macros`` / ``undef_macros``;
* :func:`load_custom_ops` registers an already-built library so its
  ``TENSORPLAY_LIBRARY_IMPL(PrivateUse1, ...)`` initialisers run;
  :func:`resolve_symbol` looks an entry point up in the global scope.

The vendor stack is optional: without TopsRider the sources compile with
``-DTP_GCU_SIMULATION=1`` and run against the in-tree host adapters, exactly
like the backend build.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .. import _build

try:  # setup.py builds have setuptools; a runtime-only install may not.
    from setuptools import Extension as _Extension
    from setuptools.command.build_ext import build_ext as _build_ext_base
except ImportError:  # pragma: no cover - exercised only without setuptools
    _Extension = None
    _build_ext_base = object

__all__ = [
    "BuildExtension",
    "GCUExtension",
    "include_dirs",
    "library_dirs",
    "link_flags",
    "load",
    "load_custom_ops",
    "load_inline",
    "resolve_symbol",
    "toolchain",
]

_SOURCE_SUFFIXES = (".cpp", ".cc", ".cxx", ".c")
_PACKAGE_INCLUDE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "include"
)
_LOCK = threading.Lock()
_LOADED: dict[str, ctypes.CDLL] = {}


# ---------------------------------------------------------------------------
# Toolchain
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Toolchain:
    compiler: str
    include_dirs: tuple[str, ...]
    library_dirs: tuple[str, ...]
    libraries: tuple[str, ...]
    flags: tuple[str, ...]
    runtime_stamp: tuple[tuple[str, int, int], ...]


def _host_compiler() -> str:
    from tensorplay.compiler.backends.stax.cpp_builder import get_cpp_compiler

    compiler = os.environ.get("CXX") or get_cpp_compiler()
    if not compiler:
        raise RuntimeError("no C++ compiler found (set CXX or install g++/clang++)")
    return compiler


def _runtime_stamp() -> tuple[tuple[str, int, int], ...]:
    from tensorplay.utils import cpp_extension as tp_ext

    stamps: list[tuple[str, int, int]] = []
    for directory in tp_ext.library_paths():
        candidate = os.path.join(directory, "libp10.so")
        if os.path.exists(candidate):
            stat = os.stat(candidate)
            stamps.append((candidate, stat.st_size, stat.st_mtime_ns))
    return tuple(stamps)


def _dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def include_dirs(extra: Sequence[str] = ()) -> list[str]:
    """Header directories a GCU custom kernel compiles against.

    User paths come first (so they can shadow a vendor header), then the
    TopsRider SDK, this package's ``include/`` and TensorPlay's ``p10``
    headers.
    """

    from tensorplay.utils import cpp_extension as tp_ext

    return _dedupe(
        [
            *(os.path.abspath(path) for path in extra),
            *_build.sdk_include_dirs(),
            _PACKAGE_INCLUDE,
            *tp_ext.include_paths(),
        ]
    )


def library_dirs() -> list[str]:
    """Directories holding ``p10`` and the TopsRider libraries."""

    from tensorplay.utils import cpp_extension as tp_ext

    return _dedupe([*_build.sdk_library_dirs(), *tp_ext.library_paths()])


def link_flags(*, eccl: bool = False, extra: Sequence[str] = ()) -> list[str]:
    """``-L`` / ``-Wl,-rpath`` / ``-l`` flags for the installed stack."""

    flags = [f"-L{directory}" for directory in library_dirs()]
    flags += [f"-Wl,-rpath,{directory}" for directory in library_dirs()]
    flags += [f"-l{name}" for name in ("p10", *_build.sdk_libraries(eccl=eccl))]
    flags += list(extra)
    return _dedupe(flags)


def toolchain(extra_include_paths: Sequence[str] = (), *, eccl: bool = False) -> _Toolchain:
    """Resolve compiler, headers, libraries and flags once."""

    includes = include_dirs(extra_include_paths)
    return _Toolchain(
        compiler=_host_compiler(),
        include_dirs=tuple(includes),
        library_dirs=tuple(library_dirs()),
        libraries=("p10", *_build.sdk_libraries(eccl=eccl)),
        flags=(
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-pthread",
            *(f"-I{path}" for path in includes),
        ),
        runtime_stamp=_runtime_stamp(),
    )


# ---------------------------------------------------------------------------
# Compile units
# ---------------------------------------------------------------------------


@dataclass
class _Unit:
    source: str
    object: str
    key: str
    flags: list[str]

    @property
    def compiler(self) -> str:
        return self.flags[0]


def _source_language(path: str) -> str:
    suffix = os.path.splitext(path)[1].lower()
    if suffix in _SOURCE_SUFFIXES:
        return "c++"
    raise ValueError(
        f"unsupported source {path!r}: GCU kernels are host C++ "
        f"({', '.join(_SOURCE_SUFFIXES)}); there is no device compiler"
    )


def _run(command: Sequence[str], name: str, verbose: bool) -> None:
    if verbose:
        print(" ".join(command), file=sys.stderr)
    proc = subprocess.run(
        list(command),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"building extension '{name}' failed:\n{' '.join(command)}\n"
            f"{proc.stdout}{proc.stderr}"
        )


def _parse_depfile(text: str) -> list[str]:
    """Dependencies from a make-format depfile, honouring escaped spaces."""

    text = text.replace("\\\r\n", "").replace("\\\n", "")
    escaped = False
    for index, character in enumerate(text):
        if escaped:
            escaped = False
        elif character == "\\":
            escaped = True
        elif character == ":":
            break
    else:
        return []
    dependencies: list[str] = []
    token: list[str] = []
    position = index + 1
    while position < len(text):
        character = text[position]
        if character == "\\" and position + 1 < len(text):
            position += 1
            token.append(text[position])
        elif character.isspace():
            if token:
                dependencies.append("".join(token))
                token = []
        else:
            token.append(character)
        position += 1
    if token:
        dependencies.append("".join(token))
    return dependencies


def _unit_key(source: str, flags: Sequence[str], runtime: Sequence[tuple[str, int, int]]) -> str:
    digest = hashlib.sha256()
    digest.update(" ".join(flags).encode())
    digest.update(repr(tuple(runtime)).encode())
    with open(source, "rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()[:16]


def _meta_path(obj: str) -> str:
    return obj + ".json"


def _object_is_current(unit: _Unit) -> bool:
    if not os.path.exists(unit.object):
        return False
    try:
        with open(_meta_path(unit.object), encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, ValueError):
        return False
    if meta.get("source") != unit.source or meta.get("key") != unit.key:
        return False
    for path, (size, mtime) in (meta.get("deps") or {}).items():
        try:
            stat = os.stat(path)
        except OSError:
            return False
        if stat.st_size != size or stat.st_mtime_ns != mtime:
            return False
    return True


def _compile_unit(unit: _Unit, name: str, verbose: bool) -> bool:
    if _object_is_current(unit):
        return False
    directory = os.path.dirname(unit.object)
    os.makedirs(directory, exist_ok=True)
    fd, partial = tempfile.mkstemp(prefix=".obj_", suffix=".o", dir=directory)
    os.close(fd)
    depfile = partial + ".d"
    try:
        _run(
            [
                *unit.flags,
                "-MMD",
                "-MF",
                depfile,
                "-MT",
                unit.object,
                "-c",
                unit.source,
                "-o",
                partial,
            ],
            name,
            verbose,
        )
        dependencies: dict[str, tuple[int, int]] = {}
        for path in [unit.source, *_parse_depfile(_read_text(depfile))]:
            try:
                stat = os.stat(path)
            except OSError:
                continue
            dependencies[path] = (stat.st_size, stat.st_mtime_ns)
        os.replace(partial, unit.object)
        with open(_meta_path(unit.object), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "source": unit.source,
                    "key": unit.key,
                    "deps": {path: list(value) for path, value in dependencies.items()},
                },
                handle,
            )
        return True
    finally:
        for path in (partial, depfile):
            if os.path.exists(path):
                os.unlink(path)


def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return ""


def _prepare_units(
    sources: Sequence[str],
    directory: str,
    toolchain_: _Toolchain,
    flags: Sequence[str],
) -> list[_Unit]:
    compile_flags = [
        toolchain_.compiler,
        *toolchain_.flags,
        *flags,
    ]
    units: list[_Unit] = []
    seen: set[str] = set()
    for source in sources:
        if source in seen:
            continue
        seen.add(source)
        _source_language(source)
        key = _unit_key(source, compile_flags, toolchain_.runtime_stamp)
        stem = os.path.splitext(os.path.basename(source))[0]
        units.append(
            _Unit(
                source=source,
                object=os.path.join(directory, f"{stem}_{key}.o"),
                key=key,
                flags=compile_flags,
            )
        )
    return units


def _compile_units(units: Sequence[_Unit], name: str, verbose: bool) -> int:
    pending = [unit for unit in units if not _object_is_current(unit)]
    if not pending:
        return 0
    jobs = _build._jobs()
    with ThreadPoolExecutor(max_workers=min(jobs, len(pending))) as pool:
        futures = [pool.submit(_compile_unit, unit, name, verbose) for unit in pending]
        return sum(1 for future in futures if future.result())


# ---------------------------------------------------------------------------
# Link
# ---------------------------------------------------------------------------


def _link_flags(
    toolchain_: _Toolchain,
    extra: Sequence[str],
    libraries: Sequence[str] = (),
) -> list[str]:
    flags = [f"-L{path}" for path in toolchain_.library_dirs]
    flags += [f"-Wl,-rpath,{path}" for path in toolchain_.library_dirs]
    flags += [f"-l{lib}" for lib in _dedupe([*toolchain_.libraries, *libraries])]
    flags += list(extra)
    return _dedupe(flags)


def _link_key(objects: Sequence[str], flags: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(repr(tuple(flags)).encode())
    for obj in objects:
        stat = os.stat(obj)
        digest.update(f"{obj}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


def _link_is_current(
    output: str, objects: Sequence[str], flags: Sequence[str]
) -> bool:
    if not os.path.exists(output):
        return False
    try:
        with open(_meta_path(output), encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, ValueError):
        return False
    if meta.get("flags") != list(flags):
        return False
    recorded = meta.get("objects") or {}
    for obj in objects:
        stat = os.stat(obj)
        if recorded.get(obj) != [stat.st_size, stat.st_mtime_ns]:
            return False
    return True


def _mark_link(output: str, objects: Sequence[str], flags: Sequence[str]) -> None:
    objects_meta = {}
    for obj in objects:
        stat = os.stat(obj)
        objects_meta[obj] = [stat.st_size, stat.st_mtime_ns]
    with open(_meta_path(output), "w", encoding="utf-8") as handle:
        json.dump({"flags": list(flags), "objects": objects_meta}, handle)


def _link(
    toolchain_: _Toolchain,
    objects: Sequence[str],
    output: str,
    flags: Sequence[str],
    name: str,
    verbose: bool,
) -> None:
    directory = os.path.dirname(output)
    os.makedirs(directory, exist_ok=True)
    fd, partial = tempfile.mkstemp(prefix=".link_", suffix=".so", dir=directory)
    os.close(fd)
    try:
        _run(
            [
                toolchain_.compiler,
                "-shared",
                "-pthread",
                *objects,
                *flags,
                "-o",
                partial,
            ],
            name,
            verbose,
        )
        os.replace(partial, output)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)


def _has_symbol(path: str, symbol: bytes) -> bool:
    with open(path, "rb") as handle:
        return symbol in handle.read()


# ---------------------------------------------------------------------------
# Public JIT API
# ---------------------------------------------------------------------------


def load(
    name: str,
    sources: Sequence[str] | str,
    extra_cflags: Sequence[str] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    extra_include_paths: Sequence[str] | None = None,
    build_directory: str | None = None,
    verbose: bool = False,
    is_python_module: bool = True,
    eccl: bool = False,
    extra_objects: Sequence[str] | None = None,
) -> ctypes.CDLL:
    """Compile and load a custom GCU operator library.

    Objects are cached per translation unit.  A header edit rebuilds exactly
    the objects whose depfile names it, and the output name carries the link
    identity so a rebuild is not masked by ``ctypes``' handle cache.
    """

    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"extension name must be an identifier, got {name!r}")
    if isinstance(sources, str):
        sources = [sources]
    sources = [os.path.abspath(source) for source in sources]
    if not sources:
        raise ValueError("sources must be non-empty")
    missing = [path for path in sources if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError("sources not found: " + ", ".join(missing))

    toolchain_ = toolchain(extra_include_paths or (), eccl=eccl)
    directory = build_directory or os.path.join(_build._cache_root(), f"custom_{name}")
    os.makedirs(directory, exist_ok=True)
    units = _prepare_units(sources, directory, toolchain_, list(extra_cflags or ()))
    _compile_units(units, name, verbose)

    objects = [unit.object for unit in units]
    for obj in extra_objects or ():
        path = os.path.abspath(obj)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"extra object not found: {path}")
        objects.append(path)
    link_flags = _link_flags(toolchain_, list(extra_ldflags or ()))
    key = _link_key(objects, link_flags)
    output = os.path.join(directory, f"lib{name}_{key}.so")
    if not _link_is_current(output, objects, link_flags):
        _link(toolchain_, objects, output, link_flags, name, verbose)
        _mark_link(output, objects, link_flags)
    if is_python_module and not _has_symbol(output, f"PyInit_{name}".encode()):
        raise RuntimeError(
            f"{output} does not export PyInit_{name}; pass "
            "is_python_module=False for a ctypes-only library"
        )
    with _LOCK:
        library = _LOADED.get(output)
        if library is None:
            library = ctypes.CDLL(output, mode=ctypes.RTLD_GLOBAL)
            _LOADED[output] = library
        return library


def load_inline(
    name: str,
    cpp_sources: str | Sequence[str],
    extra_cflags: Sequence[str] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    extra_include_paths: Sequence[str] | None = None,
    build_directory: str | None = None,
    verbose: bool = False,
    is_python_module: bool = True,
    eccl: bool = False,
) -> ctypes.CDLL:
    """Compile source strings written into the build directory."""

    texts = [cpp_sources] if isinstance(cpp_sources, str) else list(cpp_sources)
    if not texts:
        raise ValueError("cpp_sources must be non-empty")
    directory = build_directory or os.path.join(_build._cache_root(), f"custom_{name}")
    os.makedirs(directory, exist_ok=True)
    paths = []
    for index, text in enumerate(texts):
        stem = hashlib.sha256(text.encode()).hexdigest()[:16]
        path = os.path.join(directory, f"{name}_{index}_{stem}.cpp")
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        paths.append(path)
    return load(
        name,
        paths,
        extra_cflags=extra_cflags,
        extra_ldflags=extra_ldflags,
        extra_include_paths=extra_include_paths,
        build_directory=directory,
        verbose=verbose,
        is_python_module=is_python_module,
        eccl=eccl,
    )


def resolve_symbol(symbol: str):
    """Resolve a function through the global dynamic scope."""

    if not isinstance(symbol, str) or not symbol:
        raise ValueError(f"symbol must be a non-empty str, got {symbol!r}")
    try:
        return getattr(ctypes.CDLL(None), symbol)
    except AttributeError as exc:
        raise AttributeError(
            f"symbol {symbol!r} is not visible in the global scope; "
            "load the library with load_custom_ops() or RTLD_GLOBAL first"
        ) from exc


def _resolve_library(spec: str) -> str:
    expanded = os.path.expanduser(spec)
    if os.path.isfile(expanded):
        return os.path.abspath(expanded)
    candidates: list[str] = []
    for directory in [*library_dirs(), *(os.environ.get("LD_LIBRARY_PATH", "").split(":"))]:
        if not directory:
            continue
        candidates.append(os.path.join(directory, spec))
        candidates.append(os.path.join(directory, f"lib{spec}.so"))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"custom-operator library not found: {spec}")


def load_custom_ops(*paths: str, verbose: bool = False) -> list[str]:
    """Load prebuilt operator libraries with ``RTLD_GLOBAL``.

    A path may be an absolute file or a bare library name searched next to
    ``libp10`` and the TopsRider libraries.  Loading runs the library's
    ``TENSORPLAY_LIBRARY_IMPL(PrivateUse1, ...)`` initialisers immediately.
    """

    if not paths:
        return []
    resolved: list[str] = []
    for spec in paths:
        path = _resolve_library(os.path.expanduser(spec))
        if verbose:
            print(f"loading GCU custom operators from {path}", file=sys.stderr)
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            raise RuntimeError(f"cannot load {path}: {exc}") from exc
        resolved.append(path)
    return resolved


# ---------------------------------------------------------------------------
# AOT: setup.py
# ---------------------------------------------------------------------------


def _macro_flags(extension) -> list[str]:
    flags: list[str] = []
    for name, value in extension.define_macros or ():
        flags.append(f"-D{name}" if value is None else f"-D{name}={value}")
    for name in extension.undef_macros or ():
        flags.append(f"-U{name}")
    return flags


def _split_compile_args(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        unknown = set(value) - {"cxx"}
        if unknown:
            raise TypeError(
                "GCU extensions compile host C++ only; extra_compile_args "
                f"accepts 'cxx', got {sorted(unknown)}"
            )
        return list(value.get("cxx", ()))
    if isinstance(value, (list, tuple)):
        return list(value)
    raise TypeError("extra_compile_args must be a list, tuple, dict or None")


if _Extension is None:  # pragma: no cover - runtime-only install
    class GCUExtension:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("GCUExtension requires setuptools")

else:
    class GCUExtension(_Extension):  # type: ignore[no-redef]
        """``setuptools.Extension`` with the GCU include/library defaults."""

        def __init__(self, *args, eccl: bool = False, **kwargs) -> None:
            include = list(kwargs.pop("include_dirs", ()) or ()) + include_dirs()
            library = list(kwargs.pop("library_dirs", ()) or ()) + library_dirs()
            libraries = ["p10", *_build.sdk_libraries(eccl=eccl)] + list(
                kwargs.pop("libraries", ()) or ()
            )
            runtime = list(kwargs.pop("runtime_library_dirs", ()) or ()) + library_dirs()
            flags = list(kwargs.pop("extra_link_args", ()) or ()) + [
                f"-Wl,-rpath,{directory}" for directory in library_dirs()
            ]
            super().__init__(
                *args,
                include_dirs=include,
                library_dirs=library,
                libraries=libraries,
                runtime_library_dirs=runtime,
                extra_link_args=flags,
                **kwargs,
            )
            self._gcu_eccl = eccl


class BuildExtension(_build_ext_base):
    """``build_ext`` that compiles GCU sources with the host toolchain."""

    def __init__(self, *args, **kwargs) -> None:
        if _build_ext_base is object:
            raise RuntimeError("BuildExtension requires setuptools")
        super().__init__(*args, **kwargs)

    def build_extensions(self) -> None:
        for extension in self.extensions:
            self._build_gcu_extension(extension)

    def build_extension(self, extension) -> None:
        self._build_gcu_extension(extension)

    def _build_gcu_extension(self, extension) -> None:
        output = os.path.abspath(self.get_ext_fullpath(extension.name))
        directory = os.path.abspath(
            os.path.join(self.build_temp, extension.name.replace(".", "_"))
        )
        os.makedirs(directory, exist_ok=True)

        flags = _split_compile_args(extension.extra_compile_args)
        flags = _macro_flags(extension) + flags
        flags += ["-DTP_GCU=1"]
        if not _build.available():
            flags.append("-DTP_GCU_SIMULATION=1")
        toolchain_ = toolchain(
            list(extension.include_dirs or ()),
            eccl=getattr(extension, "_gcu_eccl", False),
        )
        units = _prepare_units(
            [os.path.abspath(path) for path in extension.sources],
            directory,
            toolchain_,
            flags,
        )
        _compile_units(units, extension.name, bool(self.verbose))

        objects = [unit.object for unit in units]
        objects.extend(os.path.abspath(obj) for obj in (extension.extra_objects or ()))
        link_flags = _link_flags(
            toolchain_,
            list(extension.extra_link_args or ()),
            list(extension.libraries or ()),
        )
        if _link_is_current(output, objects, link_flags):
            return
        _link(toolchain_, objects, output, link_flags, extension.name, bool(self.verbose))
        _mark_link(output, objects, link_flags)
