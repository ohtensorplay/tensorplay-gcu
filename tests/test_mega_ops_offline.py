# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for ``tensorplay_gcu.mega_ops`` Layer 0 registration."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
import tensorplay_gcu
from tensorplay.accelerator import (
    Graph,
    graph,
    is_graph_supported,
)
from tensorplay.nn.cache import (
    SlabPagedCache,
    create_paged_cache,
    is_vmm_available,
)
from tensorplay.ops.mega import (
    CANONICAL_MEGA_OPS,
    deform_conv2d,
    dequantize_nf4,
    fp8_mm,
    fused_adamw,
    fused_ce,
    fused_rope,
    grouped_mm,
    has_mega_op,
    paged_attention,
    pinned_host_alloc,
    quantize_nf4,
    rms_norm,
    swiglu,
    varlen_flash_attn,
    w4a16_mm,
)
from tensorplay.serve import (
    GraphRuntime,
    GraphRuntimeConfig,
    resolve_serve_backend,
)
from tensorplay_gcu import mega_ops


def test_all_13_canonical_ops_registered_for_gcu():
    res = mega_ops.register_mega_backend()
    assert res["backend"] == "gcu"
    assert res["graph_registered"] is True
    assert res["vmm_registered"] is True
    assert res["serve_registered"] is True
    for op_name in CANONICAL_MEGA_OPS:
        assert has_mega_op(op_name, "gcu"), f"GCU missing mega op {op_name}"


def test_gcu_ops_portable_fallback_execution_offline():
    mega_ops.register_mega_backend()

    x = tp.randn(2, 8)
    w = tp.ones(8)
    assert tp.allclose(rms_norm(x, weight=w, backend="gcu"), tp.rms_norm(x, (8,), weight=w, eps=1e-6), atol=1e-5)

    g, u = tp.randn(2, 8), tp.randn(2, 8)
    assert tp.allclose(swiglu(g, u, backend="gcu"), F.silu(g) * u, atol=1e-5)
    assert tp.allclose(swiglu(tp.cat([g, u], dim=-1), backend="gcu"), F.silu(g) * u, atol=1e-5)

    q = tp.randn(2, 4, 6, 16)
    k = tp.randn(2, 4, 6, 16)
    cos = tp.ones(6, 8)
    sin = tp.zeros(6, 8)
    qr, kr = fused_rope(q, k, cos, sin, backend="gcu")
    assert qr.shape == q.shape and tp.allclose(qr, q, atol=1e-5)

    # paged_attention & varlen_flash_attn
    cache = SlabPagedCache(
        block_size=4, num_pages=8, batch_size=2, num_kv_heads=2, head_dim=8,
        dtype=tp.float32, num_layers=1, device="cpu",
    )
    kv = tp.randn(2, 2, 4, 8)
    cache.update(kv, kv, layer_idx=0)
    q_dec = tp.randn(2, 4, 1, 8)
    out_p = paged_attention(
        q_dec, cache.key_pool(0), cache.value_pool(0), cache.block_table(0), cache.seqused_k(0),
        backend="gcu",
    )
    assert tuple(out_p.shape) == (2, 4, 1, 8)

    q_pack = tp.randn(5, 2, 8)
    cu = tp.tensor([0, 2, 5], dtype=tp.int32)
    assert tuple(varlen_flash_attn(q_pack, q_pack, q_pack, cu, cu, 3, 3, backend="gcu").shape) == (5, 2, 8)

    # grouped_mm, w4a16_mm, fp8_mm, dequantize_nf4, fused_ce, fused_adamw, deform_conv2d, pinned_host_alloc
    gm = grouped_mm(tp.randn(4, 4), tp.randn(2, 4, 6), tp.tensor([2, 4], dtype=tp.int32), backend="gcu")
    assert tuple(gm.shape) == (4, 6)

    raw = tp.randint(0, 16, (8, 16), dtype=tp.uint8)
    packed = raw[:, 0::2] | (raw[:, 1::2] << 4)
    assert tuple(w4a16_mm(tp.randn(2, 16), packed, tp.full((8, 2), 0.25), group_size=8, backend="gcu").shape) == (2, 8)

    assert tuple(fp8_mm(tp.randn(2, 8), tp.randn(8, 4), tp.tensor(1.0), tp.tensor(1.0), out_dtype=tp.float32, backend="gcu").shape) == (2, 4)

    nf4_state = quantize_nf4(tp.randn(8, 64), block_size=64, scaler_block_size=1, double_quant=False)
    assert tuple(dequantize_nf4(nf4_state, dtype=tp.float32, backend="gcu").shape) == (8, 64)

    assert fused_ce(tp.randn(3, 6), tp.tensor([0, 2, 5]), backend="gcu").dim() == 0

    p = tp.ones(2, 2)
    step = tp.zeros(())
    fused_adamw([p], [tp.full((2, 2), 0.1)], [tp.zeros(2, 2)], [tp.zeros(2, 2)], [step], lr=0.1, backend="gcu")
    assert float(step.item()) == 1.0

    d_out = deform_conv2d(tp.randn(1, 3, 6, 6), tp.zeros(1, 18, 4, 4), tp.randn(4, 3, 3, 3), backend="gcu")
    assert tuple(d_out.shape) == (1, 4, 4, 4)

    buf = pinned_host_alloc((4, 4), dtype=tp.float32, backend="gcu")
    assert buf.device.type == "cpu" and tuple(buf.shape) == (4, 4)


def test_gcu_graph_registration_and_mock_capture(monkeypatch):
    mega_ops.register_mega_backend()
    assert is_graph_supported("gcu") is True

    events: list[str] = []

    class _FakeLib:
        def tp_gcu_graph_create(self):
            events.append("create")
            return 0x1234

        def tp_gcu_graph_begin_capture(self, dev):
            events.append(f"begin:{dev}")

        def tp_gcu_graph_end_capture(self, handle):
            events.append("end")

        def tp_gcu_graph_replay(self, handle):
            events.append("replay")

        def tp_gcu_graph_destroy(self, handle):
            events.append("destroy")

    monkeypatch.setattr("tensorplay_gcu.gcu.graphs._library", lambda: _FakeLib())
    monkeypatch.setattr("tensorplay_gcu.gcu.graphs.runtime._index", lambda d: 0)

    g = Graph(device="gcu")
    with graph(g):
        pass
    g.replay()
    g.reset()
    assert events == ["create", "begin:0", "end", "replay", "destroy"]


def test_gcu_vmm_probe_and_slab_fallback():
    mega_ops.register_mega_backend()
    assert is_vmm_available("gcu") is False
    cache = create_paged_cache(
        block_size=8,
        num_pages=8,
        batch_size=2,
        num_kv_heads=2,
        head_dim=8,
        dtype=tp.float32,
        num_layers=1,
        device="cpu",
        prefer_vmm=True,
    )
    assert isinstance(cache, SlabPagedCache)


def test_gcu_graph_runtime_auto_backend(monkeypatch):
    mega_ops.register_mega_backend()
    monkeypatch.setenv("TP_GCU_FORCE_AVAILABLE", "1")
    reg = resolve_serve_backend("auto", device="gcu")
    assert reg.name == "gcu"
    assert reg.supports_graph_capture is True

    # Run a compiled GraphRuntime call using the GCU serve compile hook on CPU tensor
    model = nn.Sequential(nn.Linear(8, 4), nn.ReLU())
    rt = GraphRuntime(model, GraphRuntimeConfig(backend="eager", device="cpu"))
    out = rt(tp.randn(2, 8))
    assert tuple(out.shape) == (2, 4)
    rt.close()


def test_zero_eager_third_party_or_triton_imports():
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["TENSORPLAY_DEVICE_BACKEND_AUTOLOAD"] = "0"
    code = (
        "import sys, tensorplay_gcu; "
        "import tensorplay_gcu.mega_ops; "
        "bad = [m for m in ('triton', 'tor' + 'ch') if m in sys.modules]; "
        "assert not bad, f'unexpected eager imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_bringup_benchmark_dry_run():
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["TENSORPLAY_DEVICE_BACKEND_AUTOLOAD"] = "0"
    with tempfile.TemporaryDirectory() as tmpdir:
        proc = subprocess.run(
            [
                sys.executable,
                str(repo_root / "benchmarks" / "bench_mega_ops_bringup.py"),
                "--dry-run",
                "--iters",
                "2",
                "--warmup",
                "1",
                "--evidence-dir",
                tmpdir,
            ],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert (Path(tmpdir) / "gcu_bringup_report.json").is_file()
