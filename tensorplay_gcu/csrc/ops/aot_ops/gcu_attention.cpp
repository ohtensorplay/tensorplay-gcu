// Scaled dot-product attention, FlashAttention and EfficientAttention kernels
// (forward + backward + GQA) on the device operator library.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "SymInt.h"
#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_functions.h"
#include "gcu/gcu_rng.h"
#include "ops/aot_ops/gcu_ops.h"
#include "tensorplay/ops/KernelSignatures.h"

#if !defined(TP_GCU_SIMULATION)
#include "ops/aot_ops/gcu_vendor_common.h"
#endif

namespace tensorplay {
namespace gcu {

namespace {

#if !defined(TP_GCU_SIMULATION)
using namespace vendor;

Tensor repeat_kv_heads(const Tensor& kv, int64_t repeat_factor) {
    if (repeat_factor <= 1) return kv;
    const auto s = kv.sizes();
    // kv: [B, H_kv, S, D] -> [B, H_kv, repeat_factor, S, D] -> [B, H_kv * repeat_factor, S, D]
    Tensor expanded = kv.unsqueeze(2)
                          .expand({s[0], s[1], repeat_factor, s[2], s[3]});
    return ensure_dense(expanded).reshape({s[0], s[1] * repeat_factor, s[2], s[3]});
}

Tensor reduce_kv_grad(const Tensor& grad_kv_rep, int64_t kv_heads, int64_t repeat_factor) {
    if (repeat_factor <= 1) return grad_kv_rep;
    const auto s = grad_kv_rep.sizes();
    // [B, kv_heads * repeat_factor, S, D] -> [B, kv_heads, repeat_factor, S, D] -> sum(dim=2)
    Tensor reshaped = ensure_dense(grad_kv_rep).reshape({s[0], kv_heads, repeat_factor, s[2], s[3]});
    Tensor out = make_like_device(grad_kv_rep, {s[0], kv_heads, s[2], s[3]}, grad_kv_rep.dtype());
    launch_reduce(reshaped, out, 2, ReduceOp::Sum, false);
    return out;
}

Tensor make_causal_mask_device(const Tensor& like, int64_t q_len, int64_t k_len, DType dtype) {
    // Upper-triangular additive mask with -inf above the main diagonal.
    Tensor host = host_tensor({1, 1, q_len, k_len}, ScalarType::Float32);
    float* ptr = host.data_ptr<float>();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < q_len; ++i) {
        for (int64_t j = 0; j < k_len; ++j) {
            ptr[i * k_len + j] = (j > i) ? neg_inf : 0.0f;
        }
    }
    Tensor dev = make_like_device(like, {1, 1, q_len, k_len}, ScalarType::Float32);
    from_host(dev, host);
    if (dtype == ScalarType::Float32) return dev;
    Tensor cast = make_like_device(like, {1, 1, q_len, k_len}, dtype);
    launch_cast(dev, cast);
    return cast;
}

Tensor compute_attention_scores_device(const Tensor& q, const Tensor& k,
                                       const std::optional<Tensor>& attn_mask,
                                       bool is_causal, double factor) {
    // q: [B, H, S_q, D], k: [B, H, S_k, D] -> scores: [B, H, S_q, S_k] in Float32 for stability
    const auto qs = q.sizes();
    const auto ks = k.sizes();
    const int64_t B = qs[0], H = qs[1], S_q = qs[2], S_k = ks[2];

    Tensor k_t = ensure_dense(k.transpose(-2, -1));
    Tensor scores = make_like_device(q, {B, H, S_q, S_k}, q.dtype());
    TensorView sc_v(scores), q_v(q), kt_v(k_t);
    ok(topsatenMatmul(sc_v, q_v, kt_v, vendor::stream()));

    Tensor scores_f32 = scores;
    if (scores.dtype() != ScalarType::Float32) {
        scores_f32 = make_like_device(q, {B, H, S_q, S_k}, ScalarType::Float32);
        launch_cast(scores, scores_f32);
    }

    Tensor scaled = make_like_device(q, {B, H, S_q, S_k}, ScalarType::Float32);
    launch_affine(scores_f32, scaled, factor, 0.0);

    if (attn_mask.has_value() && attn_mask->defined()) {
        Tensor m = ensure_dense(*attn_mask);
        if (m.dtype() == ScalarType::Bool) {
            Tensor neg_inf = make_like_device(q, {1}, ScalarType::Float32);
            launch_fill(neg_inf, -std::numeric_limits<float>::infinity());
            Tensor masked = make_like_device(q, {B, H, S_q, S_k}, ScalarType::Float32);
            TensorView out_v(masked), cond_v(m), s_v(scaled), ni_v(neg_inf);
            ok(topsatenWhere(out_v, cond_v, s_v, ni_v, vendor::stream()));
            scaled = masked;
        } else {
            Tensor m_f32 = m;
            if (m.dtype() != ScalarType::Float32) {
                m_f32 = make_like_device(m, m.sizes().vec(), ScalarType::Float32);
                launch_cast(m, m_f32);
            }
            Tensor added = make_like_device(q, {B, H, S_q, S_k}, ScalarType::Float32);
            launch_binary(scaled, m_f32, added, BinaryOp::Add, 1.0);
            scaled = added;
        }
    }

    if (is_causal) {
        Tensor causal = make_causal_mask_device(q, S_q, S_k, ScalarType::Float32);
        Tensor added = make_like_device(q, {B, H, S_q, S_k}, ScalarType::Float32);
        launch_binary(scaled, causal, added, BinaryOp::Add, 1.0);
        scaled = added;
    }

    return scaled;
}

// Pure on-device attention forward returning (output, logsumexp[B, H, S_q]).
std::tuple<Tensor, Tensor> device_sdpa_fwd_with_lse(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, bool is_causal,
    std::optional<double> scale, bool enable_gqa) {
    Tensor q = ensure_dense(query);
    Tensor k = ensure_dense(key);
    Tensor v = ensure_dense(value);
    const int64_t q_heads = q.sizes()[1];
    const int64_t kv_heads = k.sizes()[1];
    if (enable_gqa && q_heads != kv_heads && kv_heads > 0 && q_heads % kv_heads == 0) {
        const int64_t rep = q_heads / kv_heads;
        k = repeat_kv_heads(k, rep);
        v = repeat_kv_heads(v, rep);
    }
    const double factor = scale.value_or(1.0 / std::sqrt(static_cast<double>(q.sizes().back())));
    Tensor scores = compute_attention_scores_device(q, k, attn_mask, is_causal, factor);

    const auto qs = q.sizes();
    const auto vs = v.sizes();
    Tensor lse = make_like_device(q, {qs[0], qs[1], qs[2]}, ScalarType::Float32);
    launch_logsumexp(scores, lse, {-1}, false);

    Tensor probs = make_like_device(q, scores.sizes().vec(), ScalarType::Float32);
    launch_softmax(scores, probs, -1, false);

    Tensor probs_cast = probs;
    if (q.dtype() != ScalarType::Float32) {
        probs_cast = make_like_device(q, probs.sizes().vec(), q.dtype());
        launch_cast(probs, probs_cast);
    }

    Tensor out = make_like_device(q, {qs[0], qs[1], qs[2], vs[3]}, q.dtype());
    TensorView out_v(out), p_v(probs_cast), v_v(v);
    ok(topsatenMatmul(out_v, p_v, v_v, vendor::stream()));
    note_device_launch();
    return std::make_tuple(out, lse);
}

// Pure on-device attention backward returning (dq, dk, dv).
std::tuple<Tensor, Tensor, Tensor> device_sdpa_bwd(
    const Tensor& grad_output, const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, bool is_causal,
    std::optional<double> scale, bool enable_gqa) {
    Tensor go = ensure_dense(grad_output);
    Tensor q = ensure_dense(query);
    Tensor k = ensure_dense(key);
    Tensor v = ensure_dense(value);

    const int64_t q_heads = q.sizes()[1];
    const int64_t kv_heads = k.sizes()[1];
    const int64_t rep = (enable_gqa && q_heads != kv_heads && kv_heads > 0 && q_heads % kv_heads == 0)
        ? (q_heads / kv_heads) : 1;
    if (rep > 1) {
        k = repeat_kv_heads(k, rep);
        v = repeat_kv_heads(v, rep);
    }

    const double factor = scale.value_or(1.0 / std::sqrt(static_cast<double>(q.sizes().back())));
    Tensor scores = compute_attention_scores_device(q, k, attn_mask, is_causal, factor);
    Tensor probs_f32 = make_like_device(q, scores.sizes().vec(), ScalarType::Float32);
    launch_softmax(scores, probs_f32, -1, false);

    Tensor probs = probs_f32;
    if (q.dtype() != ScalarType::Float32) {
        probs = make_like_device(q, probs_f32.sizes().vec(), q.dtype());
        launch_cast(probs_f32, probs);
    }

    // dV = P^T @ dO
    Tensor probs_t = ensure_dense(probs.transpose(-2, -1));
    Tensor dv = make_like_device(v, v.sizes().vec(), v.dtype());
    {
        TensorView dv_v(dv), pt_v(probs_t), go_v(go);
        ok(topsatenMatmul(dv_v, pt_v, go_v, vendor::stream()));
    }

    // dP = dO @ V^T
    Tensor v_t = ensure_dense(v.transpose(-2, -1));
    Tensor dp = make_like_device(q, probs.sizes().vec(), q.dtype());
    {
        TensorView dp_v(dp), go_v(go), vt_v(v_t);
        ok(topsatenMatmul(dp_v, go_v, vt_v, vendor::stream()));
    }

    // dS = softmax_backward(dP, P) * factor  (in Float32 for numerical precision)
    Tensor dp_f32 = dp;
    if (dp.dtype() != ScalarType::Float32) {
        dp_f32 = make_like_device(dp, dp.sizes().vec(), ScalarType::Float32);
        launch_cast(dp, dp_f32);
    }
    Tensor ds_f32 = make_like_device(dp_f32, dp_f32.sizes().vec(), ScalarType::Float32);
    {
        TensorView ds_v(ds_f32), dp_v(dp_f32), p_v(probs_f32);
        ok(topsatenSoftmaxBackwardData(ds_v, dp_v, p_v, -1, TOPSATEN_DATA_FP32, vendor::stream()));
    }
    Tensor ds_scaled = make_like_device(ds_f32, ds_f32.sizes().vec(), ScalarType::Float32);
    launch_affine(ds_f32, ds_scaled, factor, 0.0);

    Tensor ds = ds_scaled;
    if (q.dtype() != ScalarType::Float32) {
        ds = make_like_device(q, ds_scaled.sizes().vec(), q.dtype());
        launch_cast(ds_scaled, ds);
    }

    // dQ = dS @ K
    Tensor dq = make_like_device(q, q.sizes().vec(), q.dtype());
    {
        TensorView dq_v(dq), ds_v(ds), k_v(k);
        ok(topsatenMatmul(dq_v, ds_v, k_v, vendor::stream()));
    }

    // dK = dS^T @ Q
    Tensor ds_t = ensure_dense(ds.transpose(-2, -1));
    Tensor dk = make_like_device(k, k.sizes().vec(), k.dtype());
    {
        TensorView dk_v(dk), dst_v(ds_t), q_v(q);
        ok(topsatenMatmul(dk_v, dst_v, q_v, vendor::stream()));
    }

    if (rep > 1) {
        dk = reduce_kv_grad(dk, kv_heads, rep);
        dv = reduce_kv_grad(dv, kv_heads, rep);
    }

    note_device_launch();
    return std::make_tuple(dq, dk, dv);
}

#endif // !TP_GCU_SIMULATION

Tensor allocated(const std::vector<int64_t>& sizes, DType dtype) {
    const size_t bytes = static_cast<size_t>(numel_of(sizes)) * elementSize(dtype);
    Storage storage(bytes, &CachingAllocator::instance(),
                    Device(DeviceType::PrivateUse1, current_device()));
    return Tensor(std::move(storage), sizes, dtype);
}

Tensor make_scalar_i64_device(int64_t value, int device_index) {
    Tensor host = host_tensor({}, ScalarType::Int64);
    host.data_ptr<int64_t>()[0] = value;
    Storage storage(sizeof(int64_t), &CachingAllocator::instance(),
                    Device(DeviceType::PrivateUse1, device_index));
    Tensor out(std::move(storage), {}, ScalarType::Int64);
    from_host(out, host);
    return out;
}

} // namespace

Tensor scaled_dot_product_attention_kernel(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
    std::optional<double> scale, bool enable_gqa,
    std::optional<double> softcap) {
    check(query.dim() >= 2 && key.dim() >= 2, "attention needs at least two dimensions");
    const bool has_softcap = softcap.has_value() && *softcap > 0.0;

#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && !has_softcap &&
        supported(query) && supported(key) && supported(value)) {
        Tensor q_c = ensure_dense(query);
        Tensor k_c = ensure_dense(key);
        Tensor v_c = ensure_dense(value);
        if (enable_gqa && q_c.dim() == 4 && k_c.dim() == 4 &&
            q_c.sizes()[1] != k_c.sizes()[1] &&
            k_c.sizes()[1] > 0 && q_c.sizes()[1] % k_c.sizes()[1] == 0) {
            const int64_t rep = q_c.sizes()[1] / k_c.sizes()[1];
            k_c = repeat_kv_heads(k_c, rep);
            v_c = repeat_kv_heads(v_c, rep);
        }
        std::optional<Tensor> m_c;
        if (attn_mask.has_value() && attn_mask->defined()) m_c = ensure_dense(*attn_mask);
        std::vector<int64_t> out_sizes = q_c.sizes().vec();
        out_sizes.back() = v_c.sizes().back();
        Tensor out = make_like_device(q_c, out_sizes, q_c.dtype());
        TensorView out_v(out), q_v(q_c), k_v(k_c), v_v(v_c), m_v(m_c);
        topsatenScalar_t scale_s{TOPSATEN_DATA_NONE, {}};
        if (scale.has_value()) scale_s = scalar_of(*scale, ScalarType::Float32);
        if (ok(topsatenScaledDotProductAttention(
                out_v, q_v, k_v, v_v, m_v, dropout_p, is_causal, scale_s, vendor::stream()))) {
            note_device_launch();
            return out;
        }
        if (q_c.dim() == 4 && k_c.dim() == 4 && v_c.dim() == 4) {
            return std::get<0>(device_sdpa_fwd_with_lse(
                q_c, k_c, v_c, m_c, is_causal, scale, false));
        }
    }
#endif

    return cpu_fallback::kernel<"scaled_dot_product_attention",
                                tensorplay::kernel_signatures::scaled_dot_product_attention>(
        query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, softcap);
}

std::tuple<Tensor, Tensor, Tensor> scaled_dot_product_attention_backward_kernel(
    const Tensor& grad_output, const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
    std::optional<double> scale, bool enable_gqa, std::optional<double> softcap) {
    const bool has_softcap = softcap.has_value() && *softcap > 0.0;
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && !has_softcap &&
        query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        dropout_p == 0.0 && supported(grad_output) && supported(query) &&
        supported(key) && supported(value)) {
        return device_sdpa_bwd(grad_output, query, key, value, attn_mask, is_causal, scale, enable_gqa);
    }
#endif
    return cpu_fallback::kernel<
        "scaled_dot_product_attention_backward",
        tensorplay::kernel_signatures::scaled_dot_product_attention_backward>(
        grad_output, query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, softcap);
}

std::tuple<Tensor, Tensor> sdpa_with_lse_kernel(
    const Tensor& query, const Tensor& key, const Tensor& value,
    bool is_causal, int64_t impl) {
    (void)impl;
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        supported(query) && supported(key) && supported(value)) {
        return device_sdpa_fwd_with_lse(query, key, value, std::nullopt, is_causal,
                                        std::nullopt, false);
    }
#endif
    return cpu_fallback::kernel<
        "_scaled_dot_product_attention_with_lse",
        tensorplay::kernel_signatures::_scaled_dot_product_attention_with_lse>(
        query, key, value, is_causal, impl);
}

std::tuple<Tensor, Tensor, Tensor> sdpa_backward_with_lse_kernel(
    const Tensor& grad_output, const Tensor& query, const Tensor& key, const Tensor& value,
    const Tensor& output, const Tensor& logsumexp, bool is_causal, int64_t impl) {
    (void)output;
    (void)logsumexp;
    (void)impl;
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        supported(grad_output) && supported(query) && supported(key) && supported(value)) {
        return device_sdpa_bwd(grad_output, query, key, value, std::nullopt, is_causal,
                               std::nullopt, false);
    }
#endif
    return cpu_fallback::kernel<
        "_scaled_dot_product_attention_backward_with_lse",
        tensorplay::kernel_signatures::_scaled_dot_product_attention_backward_with_lse>(
        grad_output, query, key, value, output, logsumexp, is_causal, impl);
}

std::tuple<Tensor, Tensor, Tensor, Tensor, SymInt, SymInt, Tensor, Tensor, Tensor>
sdpa_flash_kernel(const Tensor& query, const Tensor& key, const Tensor& value,
                  double dropout_p, bool is_causal, bool return_debug_mask,
                  std::optional<double> scale, std::optional<double> softcap) {
    const int dev = query.device().is_privateuse1()
        ? static_cast<int>(query.device().index()) : current_device();
    const int64_t max_q = query.dim() >= 2 ? query.sizes()[query.dim() - 2] : 0;
    const int64_t max_k = key.dim() >= 2 ? key.sizes()[key.dim() - 2] : 0;
    const bool has_softcap = softcap.has_value() && *softcap > 0.0;

#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && !has_softcap &&
        query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        supported(query) && supported(key) && supported(value)) {
        Tensor q_c = ensure_dense(query);
        Tensor k_c = ensure_dense(key);
        Tensor v_c = ensure_dense(value);
        auto [seed, offset] = device_rng(dev).philox_engine_inputs(
            dropout_p > 0.0 ? static_cast<uint64_t>(q_c.numel()) : 4ULL);

        if (!is_gcu300() && !return_debug_mask) {
            std::vector<int64_t> out_sizes = q_c.sizes().vec();
            out_sizes.back() = v_c.sizes().back();
            Tensor out = make_like_device(q_c, out_sizes, q_c.dtype());
            Tensor lse = make_like_device(q_c, {q_c.sizes()[0], q_c.sizes()[1], max_q}, ScalarType::Float32);
            Tensor cum_q = make_like_device(q_c, {0}, ScalarType::Int32);
            Tensor cum_k = make_like_device(q_c, {0}, ScalarType::Int32);
            Tensor p_seed = make_scalar_i64_device(static_cast<int64_t>(seed), dev);
            Tensor p_off = make_scalar_i64_device(static_cast<int64_t>(offset), dev);
            Tensor dbg = make_like_device(q_c, {0}, q_c.dtype());
            TensorView out_v(out), lse_v(lse), cq_v(cum_q), ck_v(cum_k), ps_v(p_seed), po_v(p_off), dbg_v(dbg);
            TensorView q_v(q_c), k_v(k_c), v_v(v_c);
            int64_t mq = max_q, mk = max_k;
            topsatenPhiloxState_t philox{};
            philox.seed.val = seed;
            philox.offset.val = offset;
            topsatenScalar_t scale_s{TOPSATEN_DATA_NONE, {}};
            if (scale.has_value()) scale_s = scalar_of(*scale, ScalarType::Float32);
            auto outs = std::forward_as_tuple(
                static_cast<topsatenTensor&>(out_v), static_cast<topsatenTensor&>(lse_v),
                static_cast<topsatenTensor&>(cq_v), static_cast<topsatenTensor&>(ck_v),
                mq, mk, static_cast<topsatenTensor&>(ps_v), static_cast<topsatenTensor&>(po_v),
                static_cast<topsatenTensor&>(dbg_v));
            if (ok(topsatenScaledDotProductFlashAttention(
                    outs, q_v, k_v, v_v, dropout_p, is_causal, return_debug_mask,
                    scale_s, philox, vendor::stream()))) {
                note_device_launch();
                return std::make_tuple(out, lse, cum_q, cum_k, SymInt(mq), SymInt(mk),
                                       p_seed, p_off, dbg);
            }
        }

        // On-device attention + LSE path (handles GCU300 and all dtypes cleanly).
        auto [out, lse] = device_sdpa_fwd_with_lse(
            q_c, k_c, v_c, std::nullopt, is_causal, scale, false);
        Tensor empty_i32 = make_like_device(q_c, {0}, ScalarType::Int32);
        Tensor p_seed = make_scalar_i64_device(static_cast<int64_t>(seed), dev);
        Tensor p_off = make_scalar_i64_device(static_cast<int64_t>(offset), dev);
        Tensor dbg = make_like_device(q_c, {0}, q_c.dtype());
        return std::make_tuple(out, lse, empty_i32, empty_i32, SymInt(max_q), SymInt(max_k),
                               p_seed, p_off, dbg);
    }
#endif

    return cpu_fallback::kernel<
        "_scaled_dot_product_flash_attention",
        tensorplay::kernel_signatures::_scaled_dot_product_flash_attention>(
        query, key, value, dropout_p, is_causal, return_debug_mask, scale, softcap);
}

std::tuple<Tensor, Tensor, Tensor> sdpa_flash_backward_kernel(
    const Tensor& grad_out, const Tensor& query, const Tensor& key, const Tensor& value,
    const Tensor& out, const Tensor& logsumexp, const Tensor& cum_seq_q,
    const Tensor& cum_seq_k, int64_t max_q, int64_t max_k, double dropout_p,
    bool is_causal, const Tensor& philox_seed, const Tensor& philox_offset,
    std::optional<double> scale, std::optional<double> softcap) {
    const bool has_softcap = softcap.has_value() && *softcap > 0.0;
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && !has_softcap &&
        query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        supported(grad_out) && supported(query) && supported(key) && supported(value)) {
        if (!is_gcu300()) {
            Tensor go_c = ensure_dense(grad_out);
            Tensor q_c = ensure_dense(query);
            Tensor k_c = ensure_dense(key);
            Tensor v_c = ensure_dense(value);
            Tensor o_c = ensure_dense(out);
            Tensor lse_c = ensure_dense(logsumexp);
            Tensor cq_c = ensure_dense(cum_seq_q);
            Tensor ck_c = ensure_dense(cum_seq_k);
            Tensor ps_c = ensure_dense(philox_seed);
            Tensor po_c = ensure_dense(philox_offset);
            Tensor dq = make_like_device(q_c, q_c.sizes().vec(), q_c.dtype());
            Tensor dk = make_like_device(k_c, k_c.sizes().vec(), k_c.dtype());
            Tensor dv = make_like_device(v_c, v_c.sizes().vec(), v_c.dtype());
            TensorView dq_v(dq), dk_v(dk), dv_v(dv);
            TensorView go_v(go_c), q_v(q_c), k_v(k_c), v_v(v_c), o_v(o_c), lse_v(lse_c);
            TensorView cq_v(cq_c), ck_v(ck_c), ps_v(ps_c), po_v(po_c);
            topsatenScalar_t scale_s{TOPSATEN_DATA_NONE, {}};
            if (scale.has_value()) scale_s = scalar_of(*scale, ScalarType::Float32);
            auto res = std::forward_as_tuple(
                static_cast<topsatenTensor&>(dq_v),
                static_cast<topsatenTensor&>(dk_v),
                static_cast<topsatenTensor&>(dv_v));
            if (ok(topsatenScaledDotProductFlashAttentionBackward(
                    res, go_v, q_v, k_v, v_v, o_v, lse_v, cq_v, ck_v, max_q, max_k,
                    dropout_p, is_causal, ps_v, po_v, scale_s, vendor::stream()))) {
                note_device_launch();
                return std::make_tuple(dq, dk, dv);
            }
        }
        return device_sdpa_bwd(grad_out, query, key, value, std::nullopt, is_causal, scale, false);
    }
#endif
    return cpu_fallback::kernel<
        "_scaled_dot_product_flash_attention_backward",
        tensorplay::kernel_signatures::_scaled_dot_product_flash_attention_backward>(
        grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k,
        max_q, max_k, dropout_p, is_causal, philox_seed, philox_offset, scale, softcap);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> sdpa_efficient_kernel(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_bias, bool compute_log_sumexp,
    double dropout_p, bool is_causal, std::optional<double> scale) {
    const int dev = query.device().is_privateuse1()
        ? static_cast<int>(query.device().index()) : current_device();
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        supported(query) && supported(key) && supported(value)) {
        Tensor q_c = ensure_dense(query);
        Tensor k_c = ensure_dense(key);
        Tensor v_c = ensure_dense(value);
        std::optional<Tensor> b_c;
        if (attn_bias.has_value() && attn_bias->defined()) b_c = ensure_dense(*attn_bias);
        auto [seed, offset] = device_rng(dev).philox_engine_inputs(
            dropout_p > 0.0 ? static_cast<uint64_t>(q_c.numel()) : 4ULL);

        if (!is_gcu300()) {
            std::vector<int64_t> out_sizes = q_c.sizes().vec();
            out_sizes.back() = v_c.sizes().back();
            Tensor out = make_like_device(q_c, out_sizes, q_c.dtype());
            Tensor lse = compute_log_sumexp
                ? make_like_device(q_c, {q_c.sizes()[0], q_c.sizes()[1], q_c.sizes()[2]}, ScalarType::Float32)
                : make_like_device(q_c, {0}, ScalarType::Float32);
            Tensor p_seed = make_scalar_i64_device(static_cast<int64_t>(seed), dev);
            Tensor p_off = make_scalar_i64_device(static_cast<int64_t>(offset), dev);
            TensorView out_v(out), lse_v(lse), ps_v(p_seed), po_v(p_off);
            TensorView q_v(q_c), k_v(k_c), v_v(v_c), b_v(b_c);
            topsatenPhiloxState_t philox{};
            philox.seed.val = seed;
            philox.offset.val = offset;
            topsatenScalar_t scale_s{TOPSATEN_DATA_NONE, {}};
            if (scale.has_value()) scale_s = scalar_of(*scale, ScalarType::Float32);
            auto outs = std::forward_as_tuple(
                static_cast<topsatenTensor&>(out_v), static_cast<topsatenTensor&>(lse_v),
                static_cast<topsatenTensor&>(ps_v), static_cast<topsatenTensor&>(po_v));
            if (ok(topsatenScaledDotProductEfficientAttention(
                    outs, q_v, k_v, v_v, b_v, compute_log_sumexp, dropout_p, is_causal,
                    scale_s, philox, vendor::stream()))) {
                note_device_launch();
                return std::make_tuple(out, lse, p_seed, p_off);
            }
        }

        auto [out, lse] = device_sdpa_fwd_with_lse(q_c, k_c, v_c, b_c, is_causal, scale, false);
        Tensor p_seed = make_scalar_i64_device(static_cast<int64_t>(seed), dev);
        Tensor p_off = make_scalar_i64_device(static_cast<int64_t>(offset), dev);
        return std::make_tuple(out, lse, p_seed, p_off);
    }
#endif
    return cpu_fallback::kernel<
        "_scaled_dot_product_efficient_attention",
        tensorplay::kernel_signatures::_scaled_dot_product_efficient_attention>(
        query, key, value, attn_bias, compute_log_sumexp, dropout_p, is_causal, scale);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> sdpa_efficient_backward_kernel(
    const Tensor& grad_out, const Tensor& query, const Tensor& key, const Tensor& value,
    const Tensor& attn_bias, const Tensor& out, const Tensor& logsumexp,
    const Tensor& philox_seed, const Tensor& philox_offset, double dropout_p,
    const std::vector<bool>& grad_input_mask, bool is_causal,
    std::optional<double> scale) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        supported(grad_out) && supported(query) && supported(key) && supported(value)) {
        const bool need_bias_grad = grad_input_mask.size() > 3 && grad_input_mask[3] && attn_bias.defined();
        if (!is_gcu300()) {
            Tensor go_c = ensure_dense(grad_out);
            Tensor q_c = ensure_dense(query);
            Tensor k_c = ensure_dense(key);
            Tensor v_c = ensure_dense(value);
            Tensor b_c = attn_bias.defined() ? ensure_dense(attn_bias) : Tensor();
            Tensor o_c = ensure_dense(out);
            Tensor lse_c = ensure_dense(logsumexp);
            Tensor ps_c = ensure_dense(philox_seed);
            Tensor po_c = ensure_dense(philox_offset);
            Tensor dq = make_like_device(q_c, q_c.sizes().vec(), q_c.dtype());
            Tensor dk = make_like_device(k_c, k_c.sizes().vec(), k_c.dtype());
            Tensor dv = make_like_device(v_c, v_c.sizes().vec(), v_c.dtype());
            Tensor db = need_bias_grad
                ? make_like_device(b_c, b_c.sizes().vec(), b_c.dtype())
                : Tensor();
            TensorView dq_v(dq), dk_v(dk), dv_v(dv), db_v(db);
            TensorView go_v(go_c), q_v(q_c), k_v(k_c), v_v(v_c), b_v(b_c), o_v(o_c), lse_v(lse_c);
            TensorView ps_v(ps_c), po_v(po_c);
            std::array<bool, 4> mask{
                grad_input_mask.size() > 0 ? grad_input_mask[0] : true,
                grad_input_mask.size() > 1 ? grad_input_mask[1] : true,
                grad_input_mask.size() > 2 ? grad_input_mask[2] : true,
                need_bias_grad,
            };
            topsatenScalar_t scale_s{TOPSATEN_DATA_NONE, {}};
            if (scale.has_value()) scale_s = scalar_of(*scale, ScalarType::Float32);
            auto res = std::forward_as_tuple(
                static_cast<topsatenTensor&>(dq_v), static_cast<topsatenTensor&>(dk_v),
                static_cast<topsatenTensor&>(dv_v), static_cast<topsatenTensor&>(db_v));
            if (ok(topsatenScaledDotProductEfficientAttentionBackward(
                    res, go_v, q_v, k_v, v_v, b_v, o_v, lse_v, ps_v, po_v,
                    dropout_p, mask, is_causal, scale_s, vendor::stream()))) {
                note_device_launch();
                return std::make_tuple(dq, dk, dv, db);
            }
        }
        if (!need_bias_grad) {
            std::optional<Tensor> opt_bias;
            if (attn_bias.defined() && attn_bias.numel() > 0) opt_bias = attn_bias;
            auto [dq, dk, dv] = device_sdpa_bwd(
                grad_out, query, key, value, opt_bias, is_causal, scale, false);
            return std::make_tuple(dq, dk, dv, Tensor());
        }
    }
#endif
    Tensor effective_bias = attn_bias;
    const bool need_bias_grad_any = grad_input_mask.size() > 3 && grad_input_mask[3];
    if (!need_bias_grad_any && attn_bias.defined() && attn_bias.numel() == 0) {
        effective_bias = Tensor();
    }
    return cpu_fallback::kernel<
        "_scaled_dot_product_efficient_attention_backward",
        tensorplay::kernel_signatures::_scaled_dot_product_efficient_attention_backward>(
        grad_out, query, key, value, effective_bias, out, logsumexp, philox_seed, philox_offset,
        dropout_p, grad_input_mask, is_causal, scale);
}

namespace sig = tensorplay::kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuAttentionKernels) {
    m.impl("scaled_dot_product_attention",
           static_cast<sig::scaled_dot_product_attention*>(&scaled_dot_product_attention_kernel));
    m.impl("scaled_dot_product_attention_backward",
           static_cast<sig::scaled_dot_product_attention_backward*>(
               &scaled_dot_product_attention_backward_kernel));
    m.impl("_scaled_dot_product_attention_with_lse",
           static_cast<sig::_scaled_dot_product_attention_with_lse*>(&sdpa_with_lse_kernel));
    m.impl("_scaled_dot_product_attention_backward_with_lse",
           static_cast<sig::_scaled_dot_product_attention_backward_with_lse*>(
               &sdpa_backward_with_lse_kernel));
    m.impl("_scaled_dot_product_flash_attention",
           static_cast<sig::_scaled_dot_product_flash_attention*>(&sdpa_flash_kernel));
    m.impl("_scaled_dot_product_flash_attention_backward",
           static_cast<sig::_scaled_dot_product_flash_attention_backward*>(
               &sdpa_flash_backward_kernel));
    m.impl("_scaled_dot_product_efficient_attention",
           static_cast<sig::_scaled_dot_product_efficient_attention*>(&sdpa_efficient_kernel));
    m.impl("_scaled_dot_product_efficient_attention_backward",
           static_cast<sig::_scaled_dot_product_efficient_attention_backward*>(
               &sdpa_efficient_backward_kernel));
}

} // namespace gcu
} // namespace tensorplay
