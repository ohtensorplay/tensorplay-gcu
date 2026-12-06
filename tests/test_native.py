"""Loader plumbing: path expansion, environment handling and validation.

No compilation happens here; the tests cover the parts that run before a
compiler is invoked.
"""

from __future__ import annotations

import os

import pytest

from tensorplay_gcu import native


def test_expand_entries_sorts_directories_and_deduplicates(tmp_path):
    (tmp_path / "b.so").write_bytes(b"")
    (tmp_path / "a.so").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("not a library")

    found = native._expand_entries(
        [str(tmp_path), str(tmp_path / "a.so")]
    )

    assert [os.path.basename(path) for path in found] == ["a.so", "b.so"]


def test_load_from_env_is_a_noop_without_the_variable():
    assert native.load_from_env({}) == []
    assert native.load_from_env({native.ENV_CUSTOM_OPS: "  "}) == []


def test_load_from_env_warns_when_lenient(tmp_path):
    environ = {
        native.ENV_CUSTOM_OPS: str(tmp_path / "missing.so"),
        native.ENV_CUSTOM_OPS_STRICT: "0",
    }

    with pytest.warns(RuntimeWarning):
        assert native.load_from_env(environ) == []


def test_load_from_env_raises_by_default(tmp_path):
    environ = {native.ENV_CUSTOM_OPS: str(tmp_path / "missing.so")}

    with pytest.raises(FileNotFoundError):
        native.load_from_env(environ)


def test_load_rejects_an_invalid_extension_name():
    with pytest.raises(ValueError, match="identifier"):
        native.load("not-an-identifier", [])


def test_load_rejects_missing_sources(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        native.load("acme_missing_sources", [str(tmp_path / "nope.cpp")])
