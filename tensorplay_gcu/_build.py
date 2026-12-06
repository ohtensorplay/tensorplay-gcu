"""Build and load the native GCU backend.

The backend is a shared library that links against ``libp10`` and the vendor
runtime and operator libraries. Every translation unit is host C++: the
accelerator executes library operators, so there is no separate device
compiler. Sources and flags are hashed into a cache key, so repeated imports
load the same library and an edit rebuilds only what changed.

When the software stack is absent the same sources compile against the
in-tree adapters and run on the host. That mode exercises the dispatcher,
allocator, profiler and Python layers on machines without an accelerator;
device detection reports no hardware until it is explicitly overridden.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

__all__ = [
    "build",
    "gcu_home",
    "available",
    "sdk_root",
    "simulation",
    "sdk_include_dirs",
    "sdk_library_dirs",
    "sdk_libraries",
    "sdk_link_flags",
]

_LOADED: dict[str, ctypes.CDLL] = {}
_LOCK = threading.Lock()

_HERE = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(_HERE, "csrc")
_GCU = os.path.join(_CSRC, "gcu")


def gcu_home() -> str:
    """Root of the GCU software stack used for the build."""
    return (
        os.environ.get("TP_GCU_HOME")
        or os.environ.get("TOPSRIDER_HOME")
        or "/usr/local/tops"
    )


# A second name kept for callers that treat the SDK as a generic dependency.
sdk_root = gcu_home


def simulation() -> bool:
    """Whether the build uses the host adapters instead of the vendor SDK."""
    return not available()


def available() -> bool:
    """Whether the vendor headers and libraries are installed."""
    home = gcu_home()
    headers = [
        os.path.join(home, "include", "tops_runtime.h"),
        os.path.join(home, "include", "tops", "tops_runtime_api.h"),
    ]
    header = next((path for path in headers if os.path.isfile(path)), "")
    library = os.path.join(home, "lib", "libtopsrt.so")
    return os.path.isfile(header) and (
        os.path.isfile(library) or os.path.isfile(library + ".1")
    )


# Header subdirectories and libraries every native GCU translation unit needs.
# They are shared with the custom-operator builder (``tensorplay_gcu.native``),
# so an out-of-tree kernel is compiled against exactly the same stack as the
# backend itself instead of a hand-copied set of flags.
SDK_INCLUDE_SUBDIRS = ("include", "include/gcu")
SDK_LIBRARY_SUBDIR = "lib"
SDK_LIBRARIES = ("topsrt", "topsaten", "eccl")


def sdk_include_dirs() -> list[str]:
    """Vendor include directories, empty in host-simulation mode."""
    if not available():
        return []
    home = gcu_home()
    return [os.path.join(home, sub) for sub in SDK_INCLUDE_SUBDIRS]


def sdk_library_dirs() -> list[str]:
    """Vendor library directories, empty in host-simulation mode."""
    if not available():
        return []
    return [os.path.join(gcu_home(), SDK_LIBRARY_SUBDIR)]


def sdk_libraries(*, eccl: bool = False) -> list[str]:
    """Vendor libraries linked by native code, empty in host-simulation mode."""
    if not available():
        return []
    return [name for name in SDK_LIBRARIES if eccl or name != "eccl"]


def sdk_link_flags(*, eccl: bool = False) -> list[str]:
    """``-L``/``-Wl,-rpath``/``-l`` flags for the installed vendor stack.

    The rpath keeps a separately built custom-operator library loadable after
    it leaves the build tree; without it a wheel-installed kernel would only
    resolve ``libtopsaten.so`` while the process happened to inherit the build
    environment's ``LD_LIBRARY_PATH``.
    """

    flags: list[str] = []
    for directory in sdk_library_dirs():
        flags.append(f"-L{directory}")
        flags.append(f"-Wl,-rpath,{directory}")
    flags.extend(f"-l{name}" for name in sdk_libraries(eccl=eccl))
    return flags


def _host_compiler() -> str:
    from tensorplay.compiler.backends.stax.cpp_builder import get_cpp_compiler

    compiler = os.environ.get("CXX") or get_cpp_compiler()
    if not compiler:
        raise RuntimeError("no C++ compiler found (set CXX or install g++/clang++)")
    return compiler


def _cache_root() -> str:
    base = os.environ.get("TENSORPLAY_EXTENSIONS_DIR")
    if base:
        return base
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return os.path.join(cache, "tensorplay_extensions")


def _jobs() -> int:
    value = os.environ.get("TP_GCU_MAX_JOBS") or os.environ.get("MAX_JOBS")
    if value and value.isdigit() and int(value) > 0:
        return int(value)
    return max(1, min(os.cpu_count() or 1, 16))


def _run(command: list[str], name: str, verbose: bool) -> None:
    if verbose:
        print(" ".join(command), file=sys.stderr)
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"building extension '{name}' failed:\n{' '.join(command)}\n"
            f"{proc.stdout}{proc.stderr}"
        )


def _native_headers() -> list[str]:
    return sorted(
        os.path.join(root, entry)
        for root, _, files in os.walk(_CSRC)
        for entry in files
        if entry.endswith((".h", ".hpp"))
    )


def _key(sources: Sequence[str], flags: str, headers: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(flags.encode())
    for path in [*headers, *sources]:
        digest.update(path.encode())
        with open(path, "rb") as handle:
            digest.update(handle.read())
    return digest.hexdigest()[:16]


def _object_key(path: str, flags: str, headers: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(flags.encode())
    for header in [*headers, path]:
        digest.update(header.encode())
        with open(header, "rb") as handle:
            digest.update(handle.read())
    return digest.hexdigest()[:16]


def build(name: str = "tensorplay_gcu", verbose: bool = False) -> ctypes.CDLL:
    """Compile every native source and load the extension."""
    from tensorplay.utils import cpp_extension

    sdk = available()
    sources = sorted(
        os.path.join(root, entry)
        for root, _, files in os.walk(_CSRC)
        for entry in files
        if entry.endswith(".cpp")
    )
    if not sources:
        raise RuntimeError("no native sources found")

    includes = [_CSRC, _GCU]
    libdirs = list(cpp_extension.library_paths())
    if sdk:
        includes.extend(sdk_include_dirs())
        for directory in reversed(sdk_library_dirs()):
            if directory not in libdirs:
                libdirs.insert(0, directory)
    includes += cpp_extension.include_paths()

    define = "" if sdk else "-DTP_GCU_SIMULATION=1"
    include_flags = " ".join(f"-I{path}" for path in includes)
    flags = f"-std=c++20 -O3 -fPIC -pthread -DTP_GCU=1 {define} {include_flags}"
    link_dirs = " ".join(f"-L{path}" for path in libdirs)
    link_libs = "-lp10" if not sdk else "-lp10 " + " ".join(
        f"-l{name}" for name in sdk_libraries(eccl=True)
    )
    link_rpaths = " ".join(f"-Wl,-rpath,{path}" for path in libdirs)
    # Libraries follow the objects: with --as-needed a library listed first
    # is dropped and the shared object ends up with unresolved symbols.
    link_flags = f"-shared -pthread {link_dirs} {link_libs} {link_rpaths}"

    headers = _native_headers()
    key = _key(sources, flags + "|" + link_flags, headers)
    directory = os.path.join(_cache_root(), name, key)
    os.makedirs(directory, exist_ok=True)
    output = os.path.join(directory, f"lib{name}.so")

    with _LOCK:
        if output in _LOADED:
            return _LOADED[output]
        if not os.path.exists(output):
            compiler = _host_compiler()
            objects = []
            pending = []
            for path in sources:
                stem = os.path.splitext(os.path.basename(path))[0]
                okey = _object_key(path, flags, headers)
                obj = os.path.join(directory, f"{stem}_{okey}.o")
                objects.append(obj)
                if not os.path.exists(obj):
                    pending.append((path, obj))

            def compile_one(item: tuple[str, str]) -> None:
                path, obj = item
                fd, partial = tempfile.mkstemp(prefix=".obj_", suffix=".o", dir=directory)
                os.close(fd)
                try:
                    _run(
                        [compiler, *flags.split(), "-c", path, "-o", partial],
                        name,
                        verbose,
                    )
                    os.replace(partial, obj)
                finally:
                    if os.path.exists(partial):
                        os.unlink(partial)

            if pending:
                with ThreadPoolExecutor(max_workers=min(_jobs(), len(pending))) as pool:
                    for future in [pool.submit(compile_one, item) for item in pending]:
                        future.result()

            fd, partial = tempfile.mkstemp(prefix=f".{name}_", suffix=".so", dir=directory)
            os.close(fd)
            try:
                _run(
                    [
                        compiler,
                        "-shared",
                        "-pthread",
                        *objects,
                        *link_dirs.split(),
                        *link_libs.split(),
                        *link_rpaths.split(),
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

        library = ctypes.CDLL(output, mode=ctypes.RTLD_GLOBAL)
        _LOADED[output] = library
        return library
