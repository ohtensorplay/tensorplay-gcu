"""Production LLM training and inference coverage for Tier 1 and Tier 2 GCU capabilities."""

from __future__ import annotations

import math

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from tensorplay_gcu import _build
from tensorplay_gcu.distributed import ProcessGroupECCL, is_available as dist_available
from tensorplay_gcu.gcu.amp import GradScaler, autocast
from tensorplay_gcu.gcu.efficient import (
    fp8_dequantize,
    fp8_quantize,
    fused_add_rms_norm,
    fused_rms_norm,
    fused_rope,
    fused_swiglu,
)


def _ce(logits: tp.Tensor, targets: tp.Tensor, **kwargs) -> tp.Tensor:
    out = F.cross_entropy(logits, targets, **kwargs)
    return out[0] if isinstance(out, tuple) else out

# The host adapter exercises the fused forward paths, but the backward pass
# needs the device runtime: without the GCU stack the rstd/weight gradient
# kernels are not registered, so the two end-to-end training checks below
# would either compare against garbage or abort inside the backward.
_SIMULATED = _build.available() is False


def _reference_rope(x: tp.Tensor, cos: tp.Tensor, sin: tp.Tensor, interleaved: bool = False) -> tp.Tensor:
    B, S, H, D = x.shape
    half = cos.shape[-1]
    rot_dim = half * 2
    c = cos.reshape(1, S, 1, half).float()
    s = sin.reshape(1, S, 1, half).float()
    xf = x.float()
    if not interleaved:
        x0 = xf[..., :half]
        x1 = xf[..., half:rot_dim]
        rot = tp.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1)
    else:
        xp = xf[..., :rot_dim].reshape(B, S, H, half, 2)
        x0, x1 = xp[..., 0], xp[..., 1]
        rot = tp.stack([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1).reshape(B, S, H, rot_dim)
    if rot_dim < D:
        return tp.cat([rot, xf[..., rot_dim:]], dim=-1).to(x.dtype)
    return rot.to(x.dtype)


def test_multistream_event_timing_and_pinned_copy():
    s1 = tp.gcu.Stream()
    s2 = tp.gcu.Stream()
    e0 = tp.gcu.Event(enable_timing=True)
    e1 = tp.gcu.Event(enable_timing=True)

    host = tp.randn(128, 128)
    assert not host.is_pinned()
    pinned = host.pin_memory()
    assert pinned.is_pinned()
    assert pinned[10:20].is_pinned()

    with tp.gcu.stream(s1):
        e0.record(s1)
        dev_in = pinned.to("gcu", non_blocking=True)
        dev_mid = dev_in * 2.5 + 1.0
        handoff = s1.record_event()
        e1.record(s1)

    with tp.gcu.stream(s2):
        s2.wait_event(handoff)
        dev_out = dev_mid - 0.5
        dev_mid.record_stream(s2)
        del dev_mid
        host_out = tp.empty_like(host).pin_memory()
        host_out.copy_(dev_out, non_blocking=True)

    s2.synchronize()
    assert e0.elapsed_time(e1) >= 0.0
    assert e1.query()
    assert s2.query()
    assert tp.allclose(host_out, host * 2.5 + 0.5, atol=1e-4)


def test_allocator_split_coalesce_and_record_stream():
    tp.gcu.synchronize()
    tp.gcu.empty_cache()
    base_res = tp.gcu.memory_reserved()

    big = tp.empty(4 * 1024 * 1024, dtype=tp.float32, device="gcu")  # 16 MiB
    res_big = tp.gcu.memory_reserved()
    assert res_big >= base_res + 16 * 1024 * 1024
    del big

    # Splitting the 16 MiB cached segment into two 8 MiB blocks should not reserve new memory.
    p1 = tp.empty(2 * 1024 * 1024, dtype=tp.float32, device="gcu")
    p2 = tp.empty(2 * 1024 * 1024, dtype=tp.float32, device="gcu")
    assert tp.gcu.memory_reserved() == res_big

    # Releasing both should coalesce back into a 16 MiB block.
    del p1, p2
    big2 = tp.empty(4 * 1024 * 1024, dtype=tp.float32, device="gcu")
    assert tp.gcu.memory_reserved() == res_big

    other = tp.gcu.Stream()
    big2.record_stream(other)
    del big2
    other.synchronize()
    tp.gcu.empty_cache()
    assert tp.gcu.memory_reserved() <= base_res


def test_device_rng_complete():
    tp.gcu.manual_seed(2026)
    a = tp.rand(256, device="gcu")
    b = tp.rand(256, device="gcu")
    assert not tp.allclose(a.cpu(), b.cpu())

    state = tp.gcu.get_rng_state()
    ri1 = tp.randint(5, 50, (128,), device="gcu")
    be1 = tp.bernoulli(tp.full((128,), 0.4, device="gcu"))
    tp.gcu.set_rng_state(state)
    ri2 = tp.randint(5, 50, (128,), device="gcu")
    be2 = tp.bernoulli(tp.full((128,), 0.4, device="gcu"))
    assert tp.equal(ri1.cpu(), ri2.cpu())
    assert tp.equal(be1.cpu(), be2.cpu())
    assert (ri1.cpu() >= 5).all() and (ri1.cpu() < 50).all()
    assert set(float(v) for v in be1.cpu().tolist()) <= {0.0, 1.0}


def test_core_training_ops_fwd_bwd():
    # Embedding + dropout + cross_entropy backward
    emb_cpu = nn.Embedding(32, 16)
    emb_gcu = nn.Embedding(32, 16).to("gcu")
    with tp.no_grad():
        emb_gcu.weight.copy_(emb_cpu.weight.to("gcu"))

    idx_cpu = tp.randint(0, 32, (4, 8))
    out_cpu = emb_cpu(idx_cpu)
    out_gcu = emb_gcu(idx_cpu.to("gcu"))
    assert tp.allclose(out_gcu.cpu(), out_cpu, atol=1e-5)
    out_cpu.sum().backward()
    out_gcu.sum().backward()
    assert tp.allclose(emb_gcu.weight.grad.cpu(), emb_cpu.weight.grad, atol=1e-4)

    # Cross-entropy with ignore_index
    logits_cpu = tp.randn(16, 64, requires_grad=True)
    targets_cpu = tp.randint(0, 64, (16,))
    targets_cpu[0] = -100
    loss_cpu = _ce(logits_cpu, targets_cpu, ignore_index=-100)
    loss_cpu.backward()

    logits_gcu = logits_cpu.detach().to("gcu").requires_grad_(True)
    loss_gcu = _ce(logits_gcu, targets_cpu.to("gcu"), ignore_index=-100)
    loss_gcu.backward()
    assert tp.allclose(loss_gcu.cpu(), loss_cpu, atol=1e-4)
    assert tp.allclose(logits_gcu.grad.cpu(), logits_cpu.grad, atol=1e-4)

    # 3-way broadcast where + topk + sort + cat
    cond = tp.tensor([[True, False, True], [False, True, False]], device="gcu")
    x = tp.tensor([[1.0, 2.0, 3.0]], device="gcu")
    y = tp.tensor([[10.0], [20.0]], device="gcu")
    assert tp.allclose(tp.where(cond, x, y).cpu(), tp.where(cond.cpu(), x.cpu(), y.cpu()))

    v_cpu = tp.randn(4, 16)
    v_gcu = v_cpu.to("gcu")
    tk_v, tk_i = tp.topk(v_gcu, 5, dim=-1)
    ref_v, ref_i = tp.topk(v_cpu, 5, dim=-1)
    assert tp.allclose(tk_v.cpu(), ref_v, atol=1e-5)
    assert tp.equal(tk_i.cpu(), ref_i)
    sv, si = tp.sort(v_gcu, dim=-1)
    rsv, rsi = tp.sort(v_cpu, dim=-1)
    assert tp.allclose(sv.cpu(), rsv, atol=1e-5)
    assert tp.equal(si.cpu(), rsi)
    assert tp.allclose(tp.cat([v_gcu, v_gcu], dim=0).cpu(), tp.cat([v_cpu, v_cpu], dim=0))


def test_amp_grad_scaler_and_fused_adamw():
    layer = nn.Linear(32, 16).to("gcu")
    opt = tp.optim.AdamW(layer.parameters(), lr=1e-3)
    scaler = GradScaler(init_scale=32.0, growth_interval=2)
    x = tp.randn(8, 32, device="gcu")
    y = tp.randint(0, 16, (8,), device="gcu")

    for _ in range(2):
        opt.zero_grad()
        with autocast(dtype=tp.bfloat16):
            loss = _ce(layer(x).float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    assert scaler.get_scale() == 64.0

    # Inject inf gradient -> optimizer step skipped, scale halved.
    w_snap = layer.weight.detach().clone()
    layer.weight.grad = tp.full_like(layer.weight, float("inf"))
    scaler.step(opt)
    scaler.update()
    assert scaler.get_scale() == 32.0
    assert tp.equal(layer.weight.cpu(), w_snap.cpu())

    # Direct fused AdamW op + fused optimizer class verification.
    p = tp.ones(16, device="gcu")
    g = tp.full((16,), 0.5, device="gcu")
    m1 = tp.zeros(16, device="gcu")
    m2 = tp.zeros(16, device="gcu")
    step = tp.ones((), dtype=tp.float32, device="gcu")
    tp.ops.tp._fused_adamw_.default(
        [p], [g], [m1], [m2], [], [step],
        lr=0.01, beta1=0.9, beta2=0.999, weight_decay=0.01, eps=1e-8,
        amsgrad=False, maximize=False, grad_scale=None, found_inf=None,
    )
    assert (p.cpu() < 1.0).all()

    p2 = tp.nn.Parameter(tp.ones(16, device="gcu"))
    opt_fused = tp.optim.AdamW([p2], lr=0.05, fused=True)
    p2.grad = tp.full((16,), 0.5, device="gcu")
    opt_fused.step()
    assert (p2.detach().cpu() < 1.0).all()


def test_attention_flash_efficient_and_gqa():
    B, H, S, D = 2, 4, 16, 32
    q_cpu = tp.randn(B, H, S, D, requires_grad=True)
    k_cpu = tp.randn(B, H, S, D, requires_grad=True)
    v_cpu = tp.randn(B, H, S, D, requires_grad=True)
    out_ref = F.scaled_dot_product_attention(q_cpu, k_cpu, v_cpu, is_causal=True)
    out_ref.sum().backward()

    q_gcu = q_cpu.detach().to("gcu").requires_grad_(True)
    k_gcu = k_cpu.detach().to("gcu").requires_grad_(True)
    v_gcu = v_cpu.detach().to("gcu").requires_grad_(True)
    out_gcu = F.scaled_dot_product_attention(q_gcu, k_gcu, v_gcu, is_causal=True)
    out_gcu.sum().backward()
    assert tp.allclose(out_gcu.cpu(), out_ref, atol=1e-3, rtol=1e-3)
    assert tp.allclose(q_gcu.grad.cpu(), q_cpu.grad, atol=2e-3, rtol=2e-3)
    assert tp.allclose(k_gcu.grad.cpu(), k_cpu.grad, atol=2e-3, rtol=2e-3)
    assert tp.allclose(v_gcu.grad.cpu(), v_cpu.grad, atol=2e-3, rtol=2e-3)

    # FlashAttention & EfficientAttention explicit private ops (fwd + bwd).
    fa_out, fa_lse, cq, ck, mq, mk, seed, off, _ = tp.ops.tp._scaled_dot_product_flash_attention.default(
        q_gcu.detach(), k_gcu.detach(), v_gcu.detach(), 0.0, True, False, scale=None
    )
    assert tp.allclose(fa_out.cpu(), out_ref, atol=1e-3, rtol=1e-3)
    dq, dk, dv = tp.ops.tp._scaled_dot_product_flash_attention_backward.default(
        tp.ones_like(fa_out), q_gcu.detach(), k_gcu.detach(), v_gcu.detach(),
        fa_out, fa_lse, cq, ck, int(mq), int(mk), 0.0, True, seed, off, scale=None
    )
    assert tp.allclose(dq.cpu(), q_cpu.grad, atol=2e-3, rtol=2e-3)

    ea_out, ea_lse, eseed, eoff = tp.ops.tp._scaled_dot_product_efficient_attention.default(
        q_gcu.detach(), k_gcu.detach(), v_gcu.detach(), None, True, 0.0, True, scale=None
    )
    assert tp.allclose(ea_out.cpu(), out_ref, atol=1e-3, rtol=1e-3)
    edq, edk, edv, _ = tp.ops.tp._scaled_dot_product_efficient_attention_backward.default(
        tp.ones_like(ea_out), q_gcu.detach(), k_gcu.detach(), v_gcu.detach(),
        tp.empty((0,), device="gcu"), ea_out, ea_lse, eseed, eoff, 0.0,
        [True, True, True, False], True, scale=None
    )
    assert tp.allclose(edq.cpu(), q_cpu.grad, atol=2e-3, rtol=2e-3)

    # GQA: 8 query heads, 2 KV heads
    qg_cpu = tp.randn(2, 8, 12, 32, requires_grad=True)
    kg_cpu = tp.randn(2, 2, 12, 32, requires_grad=True)
    vg_cpu = tp.randn(2, 2, 12, 32, requires_grad=True)
    og_ref = F.scaled_dot_product_attention(qg_cpu, kg_cpu, vg_cpu, is_causal=True, enable_gqa=True)
    og_ref.sum().backward()

    qg = qg_cpu.detach().to("gcu").requires_grad_(True)
    kg = kg_cpu.detach().to("gcu").requires_grad_(True)
    vg = vg_cpu.detach().to("gcu").requires_grad_(True)
    og = F.scaled_dot_product_attention(qg, kg, vg, is_causal=True, enable_gqa=True)
    og.sum().backward()
    assert tp.allclose(og.cpu(), og_ref, atol=1e-3, rtol=1e-3)
    assert tp.allclose(kg.grad.cpu(), kg_cpu.grad, atol=2e-3, rtol=2e-3)
    assert tp.allclose(vg.grad.cpu(), vg_cpu.grad, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(_SIMULATED, reason="fused LLM backward needs the GCU runtime")
def test_fused_llm_ops_fwd_bwd():
    # 1. RMSNorm fwd + bwd
    x_cpu = tp.randn(4, 16, 64, requires_grad=True)
    w_cpu = tp.randn(64, requires_grad=True)
    y_ref = F.rms_norm(x_cpu, (64,), weight=w_cpu, eps=1e-6)
    y_ref.sum().backward()

    x_gcu = x_cpu.detach().to("gcu").requires_grad_(True)
    w_gcu = w_cpu.detach().to("gcu").requires_grad_(True)
    y_gcu = fused_rms_norm(x_gcu, w_gcu, eps=1e-6)
    y_gcu.sum().backward()
    assert tp.allclose(y_gcu.cpu(), y_ref, atol=1e-4, rtol=1e-4)
    assert tp.allclose(x_gcu.grad.cpu(), x_cpu.grad, atol=1e-3, rtol=1e-3)
    assert tp.allclose(w_gcu.grad.cpu(), w_cpu.grad, atol=1e-3, rtol=1e-3)

    # 2. Fused Add + RMSNorm fwd + bwd
    r_cpu = tp.randn(4, 16, 64, requires_grad=True)
    x2_cpu = tp.randn(4, 16, 64, requires_grad=True)
    w2_cpu = tp.randn(64, requires_grad=True)
    res_ref = x2_cpu + r_cpu
    out_ref = F.rms_norm(res_ref, (64,), weight=w2_cpu, eps=1e-6)
    (out_ref.sum() + 0.25 * res_ref.sum()).backward()

    r_gcu = r_cpu.detach().to("gcu").requires_grad_(True)
    x2_gcu = x2_cpu.detach().to("gcu").requires_grad_(True)
    w2_gcu = w2_cpu.detach().to("gcu").requires_grad_(True)
    out_gcu, res_gcu = fused_add_rms_norm(x2_gcu, r_gcu, w2_gcu, eps=1e-6)
    (out_gcu.sum() + 0.25 * res_gcu.sum()).backward()
    assert tp.allclose(out_gcu.cpu(), out_ref, atol=1e-4, rtol=1e-4)
    assert tp.allclose(res_gcu.cpu(), res_ref, atol=1e-4, rtol=1e-4)
    assert tp.allclose(x2_gcu.grad.cpu(), x2_cpu.grad, atol=1e-3, rtol=1e-3)
    assert tp.allclose(w2_gcu.grad.cpu(), w2_cpu.grad, atol=1e-3, rtol=1e-3)

    # 3. Fused RoPE fwd + bwd
    B, S, H, D = 2, 12, 4, 32
    angles = tp.randn(S, D // 2)
    cos_cpu = tp.cos(angles)
    sin_cpu = tp.sin(angles)
    xr_cpu = tp.randn(B, S, H, D, requires_grad=True)
    yr_ref = _reference_rope(xr_cpu, cos_cpu, sin_cpu, interleaved=False)
    grad_out = tp.randn_like(yr_ref)
    yr_ref.backward(grad_out)

    xr_gcu = xr_cpu.detach().to("gcu").requires_grad_(True)
    yr_gcu = fused_rope(xr_gcu, cos_cpu.to("gcu"), sin_cpu.to("gcu"), interleaved=False)
    yr_gcu.backward(grad_out.to("gcu"))
    assert tp.allclose(yr_gcu.cpu(), yr_ref, atol=1e-4, rtol=1e-4)
    assert tp.allclose(xr_gcu.grad.cpu(), xr_cpu.grad, atol=1e-4, rtol=1e-4)

    # 4. Fused SwiGLU fwd + bwd
    xs_cpu = tp.randn(4, 16, 128, requires_grad=True)
    g_ref, u_ref = xs_cpu.chunk(2, dim=-1)
    ys_ref = F.silu(g_ref) * u_ref
    ys_ref.sum().backward()

    xs_gcu = xs_cpu.detach().to("gcu").requires_grad_(True)
    ys_gcu = fused_swiglu(xs_gcu)
    ys_gcu.sum().backward()
    assert tp.allclose(ys_gcu.cpu(), ys_ref, atol=1e-4, rtol=1e-4)
    assert tp.allclose(xs_gcu.grad.cpu(), xs_cpu.grad, atol=1e-3, rtol=1e-3)


def test_bf16_preservation_and_fp8_scaled_mm():
    # BF16 scalar & elementwise ops must preserve bfloat16 dtype.
    a_bf = tp.randn(32, 64, device="gcu", dtype=tp.bfloat16)
    b_bf = tp.randn(32, 64, device="gcu", dtype=tp.bfloat16)
    assert (a_bf * 0.5).dtype == tp.bfloat16
    assert (a_bf / 2.0).dtype == tp.bfloat16
    assert (a_bf + b_bf).dtype == tp.bfloat16
    assert (a_bf @ b_bf.T).dtype == tp.bfloat16
    assert F.silu(a_bf).dtype == tp.bfloat16
    assert F.rms_norm(a_bf, (64,), eps=1e-6).dtype == tp.bfloat16

    # FP8 quantize / dequantize roundtrip + _scaled_mm
    x_bf = tp.randn(32, 64, device="gcu", dtype=tp.bfloat16) * 0.5
    w_bf = tp.randn(64, 48, device="gcu", dtype=tp.bfloat16) * 0.5
    scale_one = tp.ones((1,), dtype=tp.float32, device="gcu")
    qx, _ = fp8_quantize(x_bf, scale_one, dtype=tp.float8_e4m3fn)
    qw, _ = fp8_quantize(w_bf, scale_one, dtype=tp.float8_e4m3fn)
    assert qx.dtype == tp.float8_e4m3fn
    dqx = fp8_dequantize(qx, scale_one, dtype=tp.bfloat16)
    assert dqx.dtype == tp.bfloat16
    assert tp.allclose(dqx.float().cpu(), x_bf.float().cpu(), atol=0.15, rtol=0.15)

    out_mm = tp.ops.tp._scaled_mm.default(qx, qw, scale_one, scale_one, None, None, tp.bfloat16, False)
    ref_mm = x_bf.float().cpu() @ w_bf.float().cpu()
    assert out_mm.shape == (32, 48)
    assert out_mm.dtype == tp.bfloat16
    assert tp.allclose(out_mm.float().cpu(), ref_mm, atol=0.5, rtol=0.15)


def test_eccl_comm_stream_bf16_and_collectives():
    # Local multi-rank BF16 allreduce + reduce_scatter + dedicated comm stream
    g0 = ProcessGroupECCL(None, 0, 2)
    g1 = ProcessGroupECCL(None, 1, 2)
    assert g0.comm_stream is not None

    t0 = tp.tensor([1.0, 2.0, 3.0, 4.0], dtype=tp.bfloat16, device="gcu")
    t1 = tp.tensor([3.0, 4.0, 5.0, 6.0], dtype=tp.bfloat16, device="gcu")
    w0 = g0.allreduce([t0, t1], average=True, async_op=True)
    assert w0 is not None
    w0.wait()
    assert tp.allclose(t0.float().cpu(), tp.tensor([2.0, 3.0, 4.0, 5.0]), atol=1e-2)

    rs_in0 = tp.tensor([1.0, 2.0, 3.0, 4.0], dtype=tp.bfloat16, device="gcu")
    rs_in1 = tp.tensor([5.0, 6.0, 7.0, 8.0], dtype=tp.bfloat16, device="gcu")
    rs_out1 = tp.empty(2, dtype=tp.bfloat16, device="gcu")
    g1.reduce_scatter(rs_out1, rs_in1, average=False, tensors=[rs_in0, rs_in1])
    assert tp.allclose(rs_out1.float().cpu(), tp.tensor([10.0, 12.0]), atol=1e-2)

    # Real single-rank ECCL BF16 communicator test when libeccl is present.
    if dist_available():
        class _MemStore:
            def __init__(self):
                self._data = {}
            def set(self, k, v):
                self._data[k] = v
            def get(self, k):
                return self._data[k]

        pg = ProcessGroupECCL(_MemStore(), 0, 1)
        assert pg._uses_eccl
        assert pg.comm_stream is not None
        buf = tp.tensor([1.5, -2.5, 3.0, 4.0], dtype=tp.bfloat16, device="gcu")
        work = pg.allreduce(buf, async_op=True)
        assert work is not None
        work.wait()
        work.synchronize()
        assert work.is_completed()
        assert tp.allclose(buf.float().cpu(), tp.tensor([1.5, -2.5, 3.0, 4.0]), atol=1e-2)


@pytest.mark.skipif(_SIMULATED, reason="fused LLM backward needs the GCU runtime")
def test_llama_bf16_training_step():
    """End-to-end LLaMA-style BF16 Transformer block: RMSNorm + RoPE + GQA + SwiGLU + CE + GradScaler + AdamW."""
    tp.gcu.manual_seed(7)
    vocab, dim, n_heads, n_kv_heads, ffn_dim = 128, 64, 4, 2, 128
    head_dim = dim // n_heads
    B, S = 2, 16

    class MiniLlamaBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.norm1_w = nn.Parameter(tp.ones(dim))
            self.wq = nn.Linear(dim, n_heads * head_dim, bias=False)
            self.wk = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
            self.wv = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
            self.wo = nn.Linear(dim, dim, bias=False)
            self.norm2_w = nn.Parameter(tp.ones(dim))
            self.w_gate_up = nn.Linear(dim, 2 * ffn_dim, bias=False)
            self.w_down = nn.Linear(ffn_dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, tokens, cos, sin):
            h = self.embed(tokens)
            x = fused_rms_norm(h, self.norm1_w, eps=1e-6)
            q = self.wq(x).reshape(B, S, n_heads, head_dim)
            k = self.wk(x).reshape(B, S, n_kv_heads, head_dim)
            v = self.wv(x).reshape(B, S, n_kv_heads, head_dim)
            q = fused_rope(q, cos, sin).transpose(1, 2)
            k = fused_rope(k, cos, sin).transpose(1, 2)
            v = v.transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            attn = attn.transpose(1, 2).reshape(B, S, dim)
            h2_norm, h2 = fused_add_rms_norm(self.wo(attn), h, self.norm2_w, eps=1e-6)
            ffn = self.w_down(fused_swiglu(self.w_gate_up(h2_norm)))
            return self.lm_head(h2 + ffn)

    model = MiniLlamaBlock().to("gcu")
    opt = tp.optim.AdamW(model.parameters(), lr=1e-2)
    scaler = GradScaler(init_scale=64.0, growth_interval=10)

    tokens = tp.randint(0, vocab, (B, S), device="gcu")
    targets = tp.randint(0, vocab, (B, S), device="gcu")
    inv_freq = 1.0 / (10000.0 ** (tp.arange(0, head_dim, 2, dtype=tp.float32) / head_dim))
    pos = tp.arange(S, dtype=tp.float32).unsqueeze(1) * inv_freq.unsqueeze(0)
    cos = tp.cos(pos).to("gcu")
    sin = tp.sin(pos).to("gcu")

    losses = []
    for _ in range(3):
        opt.zero_grad()
        with autocast(dtype=tp.bfloat16):
            logits = model(tokens, cos, sin)
            loss = _ce(logits.reshape(B * S, vocab).float(), targets.reshape(B * S))
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        val = float(loss.item())
        assert math.isfinite(val)
        losses.append(val)

    assert losses[-1] < losses[0], f"expected loss to decrease over 3 steps, got {losses}"
