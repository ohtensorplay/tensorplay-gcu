# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Reproducible Enflame GCU400 Layer 0 bring-up benchmark with ``tp_observability`` logging.

Supports ``--dry-run`` on hosts without physical GCU400 silicon (running the
exact dispatch paths on CPU portable fallbacks to verify script health) and
full TopsRider GCU400 timing + ``GCUGraph`` + ``GraphRuntime`` verification on
attached GCU hardware.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay_gcu
from tensorplay.nn.cache import create_paged_cache
from tensorplay.ops.mega import fused_rope, rms_norm, swiglu
from tensorplay.serve import GraphRuntime, GraphRuntimeConfig


def _sync(device: str) -> None:
    if device.startswith("gcu"):
        try:
            tp.gcu.synchronize()
        except Exception:
            pass
    elif device.startswith("cuda") and tp.cuda.is_available():
        tp.cuda.synchronize()


def _bench(fn, *, device: str, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / max(1, iters)


def run_bringup(
    *,
    device: str = "cpu",
    dtype_name: str = "float32",
    warmup: int = 3,
    iters: int = 10,
    dry_run: bool = False,
    evidence_dir: str | None = None,
) -> dict[str, Any]:
    if not dry_run and device.startswith("gcu"):
        tensorplay_gcu.load()

    dt = getattr(tp, dtype_name)
    backend_tag = "gcu"
    run_device = "cpu" if dry_run else device

    if dry_run:
        b, s, h, inter, heads, d = 1, 16, 64, 128, 4, 16
    else:
        b, s, h, inter, heads, d = 4, 512, 2048, 5632, 16, 128

    x = tp.randn(b, s, h, dtype=dt, device=run_device)
    w = tp.ones(h, dtype=dt, device=run_device)
    gate_up = tp.randn(b, s, inter * 2, dtype=dt, device=run_device)
    q = tp.randn(b, heads, s, d, dtype=dt, device=run_device)
    k = tp.randn(b, heads, s, d, dtype=dt, device=run_device)
    cos = tp.ones(s, d // 2, dtype=dt, device=run_device)
    sin = tp.zeros(s, d // 2, dtype=dt, device=run_device)

    metrics: dict[str, Any] = {
        "backend": "gcu",
        "device": run_device,
        "dry_run": dry_run,
        "dtype": dtype_name,
        "rms_norm_ms": round(
            _bench(
                lambda: rms_norm(x, weight=w, eps=1e-6, backend=backend_tag),
                device=run_device,
                warmup=warmup,
                iters=iters,
            ),
            4,
        ),
        "swiglu_ms": round(
            _bench(
                lambda: swiglu(gate_up, backend=backend_tag),
                device=run_device,
                warmup=warmup,
                iters=iters,
            ),
            4,
        ),
        "fused_rope_ms": round(
            _bench(
                lambda: fused_rope(q, k, cos, sin, backend=backend_tag),
                device=run_device,
                warmup=warmup,
                iters=iters,
            ),
            4,
        ),
    }

    # Verify paged cache selection (SlabPagedCache when VMM unavailable)
    cache = create_paged_cache(
        block_size=16,
        num_pages=16,
        batch_size=1,
        num_kv_heads=2,
        head_dim=16,
        dtype=tp.float32,
        num_layers=1,
        device=run_device,
        prefer_vmm=True,
    )
    metrics["paged_cache_type"] = type(cache).__name__

    # Verify GraphRuntime path on a compact Conv2d model
    conv = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(1),
        nn.Linear(8, 10),
    )
    rt = GraphRuntime(
        conv,
        GraphRuntimeConfig(
            backend="eager" if dry_run else "auto",
            device=run_device,
            dtype=dt,
            use_accelerator_graph=(not dry_run and run_device.startswith("gcu")),
        ),
        name="gcu_bringup_conv",
    )
    img = tp.randn(1, 3, 32, 32, dtype=dt, device=run_device)
    metrics["graph_runtime_backend"] = rt.backend_name
    metrics["graph_runtime_conv_ms"] = round(
        _bench(lambda: rt(img), device=run_device, warmup=warmup, iters=iters),
        4,
    )
    rt.close()

    # Optional tp_observability evidence ledger recording
    if evidence_dir is not None:
        out_dir = Path(evidence_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "gcu_bringup_report.json"
        report_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
        try:
            from tp_observability.search import canonical_digest

            metrics["evidence_digest"] = canonical_digest(metrics)
        except Exception:
            pass

    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enflame GCU Layer 0 bring-up benchmark")
    parser.add_argument("--device", default="gcu:0")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--evidence-dir", default=None)
    args = parser.parse_args(argv)

    result = run_bringup(
        device=args.device,
        dtype_name=args.dtype,
        warmup=args.warmup,
        iters=args.iters,
        dry_run=args.dry_run,
        evidence_dir=args.evidence_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
