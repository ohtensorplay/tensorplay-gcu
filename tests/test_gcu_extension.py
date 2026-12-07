"""Custom-extension contract for the GCU backend.

Build-only: no device is touched, so the tests run in host-simulation mode
when the TopsRider stack is absent.  They cover the incremental object cache,
depfile parsing, ``load_inline``, prebuilt library registration and the
``setup.py`` path.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

try:
    import tensorplay  # noqa: F401
except Exception:  # noqa: BLE001 - a checkout without the runtime built
    pytest.skip("tensorplay runtime not importable", allow_module_level=True)

from tensorplay_gcu.utils import cpp_extension as ext

try:
    ext.toolchain()
except Exception:  # noqa: BLE001 - headers or a C++ compiler are missing
    pytest.skip("TensorPlay headers and a C++ compiler are required", allow_module_level=True)


def test_parse_depfile_honours_escaped_spaces():
    text = "out.o: /tmp/a.h /tmp/with\\ space.h \\\n /tmp/b.h\n"
    assert ext._parse_depfile(text) == [
        "/tmp/a.h",
        "/tmp/with space.h",
        "/tmp/b.h",
    ]


def test_load_inline_rebuilds_on_header_edit(tmp_path):
    header = tmp_path / "value.h"
    header.write_text("#define TP_VALUE 1\n")
    source = '#include "value.h"\nextern "C" int tp_value() { return TP_VALUE; }\n'

    first = ext.load_inline(
        "tp_gcu_ext_header",
        source,
        extra_include_paths=[str(tmp_path)],
        build_directory=str(tmp_path / "build"),
        is_python_module=False,
    )
    first.tp_value.restype = ctypes.c_int
    assert first.tp_value() == 1

    header.write_text("#define TP_VALUE 2\n")
    second = ext.load_inline(
        "tp_gcu_ext_header",
        source,
        extra_include_paths=[str(tmp_path)],
        build_directory=str(tmp_path / "build"),
        is_python_module=False,
    )
    second.tp_value.restype = ctypes.c_int
    assert second.tp_value() == 2


def test_unchanged_source_reuses_the_object(tmp_path):
    source = 'extern "C" int tp_stable() { return 3; }\n'
    first = ext.load_inline(
        "tp_gcu_ext_stable",
        source,
        build_directory=str(tmp_path),
        is_python_module=False,
    )
    objects = list(tmp_path.glob("*.o"))
    before = [path.stat().st_mtime_ns for path in objects]

    second = ext.load_inline(
        "tp_gcu_ext_stable",
        source,
        build_directory=str(tmp_path),
        is_python_module=False,
    )
    after = [path.stat().st_mtime_ns for path in tmp_path.glob("*.o")]
    assert before == after
    first.tp_stable.restype = ctypes.c_int
    second.tp_stable.restype = ctypes.c_int
    assert first.tp_stable() == second.tp_stable() == 3


def test_define_macros_reach_the_compiler(tmp_path):
    library = ext.load_inline(
        "tp_gcu_ext_macro",
        'extern "C" int tp_macro() { return TP_MACRO_VALUE; }\n',
        extra_cflags=["-DTP_MACRO_VALUE=9"],
        build_directory=str(tmp_path),
        is_python_module=False,
    )
    library.tp_macro.restype = ctypes.c_int
    assert library.tp_macro() == 9


def test_load_custom_ops_and_resolve_symbol(tmp_path):
    source = tmp_path / "custom.cpp"
    source.write_text('extern "C" int tp_gcu_custom_marker() { return 7; }\n')
    library = tmp_path / "libcust_ops.so"
    subprocess.run(
        ["g++", "-shared", "-fPIC", "-o", str(library), str(source)], check=True
    )

    loaded = ext.load_custom_ops(str(library))
    assert loaded == [str(library)]
    symbol = ext.resolve_symbol("tp_gcu_custom_marker")
    symbol.restype = ctypes.c_int
    assert symbol() == 7


def test_build_extension_compiles_a_setup_py_module(tmp_path):
    pytest.importorskip("setuptools")
    if not shutil.which("g++"):
        pytest.skip("g++ not available")
    (tmp_path / "kern.h").write_text("#define TP_AOT_VALUE 5\n")
    (tmp_path / "kern.cpp").write_text(
        '#include "kern.h"\nextern "C" int tp_aot_value() { return TP_AOT_VALUE; }\n'
    )
    (tmp_path / "setup.py").write_text(
        textwrap.dedent(
            """
            from setuptools import setup
            from tensorplay_gcu.utils.cpp_extension import GCUExtension, BuildExtension

            setup(
                name="tp_gcu_aot_test",
                version="0.0.0",
                ext_modules=[
                    GCUExtension(
                        "tp_gcu_aot_test",
                        sources=["kern.cpp"],
                        extra_compile_args={"cxx": ["-O1"]},
                    )
                ],
                cmdclass={"build_ext": BuildExtension},
            )
            """
        )
    )
    environment = dict(os.environ)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(ext.__file__))))
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(tmp_path), repo_root, environment.get("PYTHONPATH", "")])
    )
    subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    built = next(tmp_path.glob("tp_gcu_aot_test*.so"))
    library = ctypes.CDLL(str(built))
    library.tp_aot_value.restype = ctypes.c_int
    assert library.tp_aot_value() == 5
