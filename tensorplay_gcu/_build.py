"""Build and load the native GCU backend.

The backend is a shared library that links against ``libp10`` and the vendor
runtime and operator libraries. Every translation unit is host C++: the
accelerator executes library operators, so there is no separate device
compiler. The per-translation-unit build lives in
:mod:`tensorplay_gcu.utils.cpp_extension`, so the backend and an out-of-tree
kernel share one cache, one depfile parser and one link path.

When the software stack is absent the same sources compile against the
in-tree adapters and run on the host. That mode exercises the dispatcher,
allocator, profiler and Python layers on machines without an accelerator;
device detection reports no hardware until it is explicitly overridden.
"""

from __future__ import annotations

import os

__all__ = [
    "available",
    "build",
    "gcu_home",
    "sdk_include_dirs",
    "sdk_libraries",
    "sdk_library_dirs",
    "sdk_link_flags",
    "sdk_root",
    "simulation",
]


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


def available() -> bool:
    """Whether the vendor headers and libraries are installed."""
    home = gcu_home()
    headers = [
        os.path.join(home, "include", "tops_runtime.h"),
        os.path.join(home, "include", "tops", "tops_runtime_api.h"),
    ]
    header = next((path for path in headers if os.path.isfile(path)), "")
    library = os.path.join(home, "lib", "libtopsrt.so")
    return bool(header) and (
        os.path.isfile(library) or os.path.isfile(library + ".1")
    )


def simulation() -> bool:
    """Whether the build uses the host adapters instead of the vendor SDK."""
    return not available()


# Header subdirectories and libraries every native GCU translation unit needs.
# They are shared with the custom-operator builder, so an out-of-tree kernel
# is compiled against exactly the same stack as the backend itself instead of
# a hand-copied set of flags.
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


def build(name: str = "tensorplay_gcu", verbose: bool = False):
    """Compile every native source and load the extension.

    Objects are rebuilt per translation unit: a header edit recompiles the
    sources whose depfile names it, not the whole backend.
    """
    from .utils import cpp_extension as ext

    sources = sorted(
        os.path.join(root, entry)
        for root, _, files in os.walk(_CSRC)
        for entry in files
        if entry.endswith(".cpp")
    )
    if not sources:
        raise RuntimeError("no native sources found")

    flags = ["-O3", "-DTP_GCU=1"]
    if not available():
        flags.append("-DTP_GCU_SIMULATION=1")

    return ext.load(
        name,
        sources,
        extra_cflags=flags,
        extra_include_paths=[_CSRC, _GCU],
        build_directory=os.path.join(_cache_root(), name),
        verbose=verbose,
        is_python_module=False,
        eccl=True,
    )
