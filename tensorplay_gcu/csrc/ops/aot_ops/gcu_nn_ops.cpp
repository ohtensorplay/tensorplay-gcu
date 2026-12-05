// Normalization, loss and neural-network backward kernels on the vendor library.

#include <array>
#include <optional>
#include <tuple>
#include <vector>

#include "CpuFallback.h"
#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_functions.h"
#include "ops/aot_ops/gcu_ops.h"
#include "tensorplay/ops/KernelSignatures.h"

#if !defined(TP_GCU_SIMULATION)
#include "ops/aot_ops/gcu_vendor_common.h"
#endif

namespace tensorplay {
namespace gcu {

namespace sig = tensorplay::kernel_signatures;

namespace {

#if !defined(TP_GCU_SIMULATION)
using namespace vendor;
#endif

std::tuple<Tensor, Tensor, Tensor> native_group_norm_kernel(
    const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, int64_t N, int64_t C, int64_t HxW,
    int64_t group, double eps) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input)) {
        Tensor in_c = ensure_dense(input);
        std::optional<Tensor> w_c, b_c;
        if (weight.has_value() && weight->defined()) w_c = ensure_dense(*weight);
        if (bias.has_value() && bias->defined()) b_c = ensure_dense(*bias);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        Tensor mean = make_like_device(in_c, {N, group}, in_c.dtype());
        Tensor rstd = make_like_device(in_c, {N, group}, in_c.dtype());
        TensorView out_v(out), mean_v(mean), rstd_v(rstd), in_v(in_c), w_v(w_c), b_v(b_c);
        if (ok(topsatenNativeGroupNorm(out_v, mean_v, rstd_v, in_v, w_v, b_v,
                                       N, C, HxW, group, eps, vendor::stream()))) {
            return std::make_tuple(out, mean, rstd);
        }
    }
#endif
    return cpu_fallback::kernel<"native_group_norm", sig::native_group_norm>(
        input, weight, bias, N, C, HxW, group, eps);
}

Tensor group_norm_kernel(const Tensor& input, int64_t num_groups,
                         const std::optional<Tensor>& weight,
                         const std::optional<Tensor>& bias, double eps) {
    if (input.dim() >= 2) {
        const int64_t N = input.sizes()[0];
        const int64_t C = input.sizes()[1];
        const int64_t HxW = (N > 0 && C > 0) ? input.numel() / (N * C) : 0;
        return std::get<0>(native_group_norm_kernel(
            input, weight, bias, N, C, HxW, num_groups, eps));
    }
    return cpu_fallback::kernel<"group_norm", sig::group_norm>(
        input, num_groups, weight, bias, eps);
}

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input,
    const std::vector<int64_t>& normalized_shape, const Tensor& mean,
    const Tensor& rstd, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, const std::vector<bool>& output_mask) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_out) && supported(input) &&
        supported(mean) && supported(rstd) && output_mask.size() == 3) {
        Tensor go_c = ensure_dense(grad_out);
        Tensor in_c = ensure_dense(input);
        Tensor m_c = ensure_dense(mean);
        Tensor r_c = ensure_dense(rstd);
        std::optional<Tensor> w_c, b_c;
        if (weight.has_value() && weight->defined()) w_c = ensure_dense(*weight);
        if (bias.has_value() && bias->defined()) b_c = ensure_dense(*bias);

        Tensor gi = output_mask[0]
            ? make_like_device(in_c, in_c.sizes().vec(), in_c.dtype()) : Tensor();
        Tensor gw = (output_mask[1] && w_c.has_value())
            ? make_like_device(*w_c, w_c->sizes().vec(), w_c->dtype()) : Tensor();
        Tensor gb = (output_mask[2] && b_c.has_value())
            ? make_like_device(*b_c, b_c->sizes().vec(), b_c->dtype()) : Tensor();

        TensorView gi_v(gi), gw_v(gw), gb_v(gb);
        TensorView go_v(go_c), in_v(in_c), m_v(m_c), r_v(r_c), w_v(w_c), b_v(b_c);
        std::array<bool, 3> mask{output_mask[0], output_mask[1], output_mask[2]};
        auto outs = std::forward_as_tuple(
            static_cast<topsatenTensor&>(gi_v),
            static_cast<topsatenTensor&>(gw_v),
            static_cast<topsatenTensor&>(gb_v));
        if (ok(topsatenNativeLayerNormBackward(outs, go_v, in_v, size_of(normalized_shape),
                                               m_v, r_v, w_v, b_v, mask, vendor::stream()))) {
            return std::make_tuple(gi, gw, gb);
        }
    }
#endif
    return cpu_fallback::kernel<"native_layer_norm_backward",
                                sig::native_layer_norm_backward>(
        grad_out, input, normalized_shape, mean, rstd, weight, bias, output_mask);
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var,
    const std::optional<Tensor>& save_mean,
    const std::optional<Tensor>& save_invstd,
    bool train, double eps, const std::vector<bool>& output_mask) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_out) && supported(input) &&
        input.dim() >= 2 && output_mask.size() == 3) {
        const int64_t C = input.sizes()[1];
        Tensor go_c = ensure_dense(grad_out);
        Tensor in_c = ensure_dense(input);
        std::optional<Tensor> w_c, rm_c, rv_c, sm_c, si_c;
        if (weight.has_value() && weight->defined()) w_c = ensure_dense(*weight);
        if (running_mean.has_value() && running_mean->defined()) rm_c = ensure_dense(*running_mean);
        if (running_var.has_value() && running_var->defined()) rv_c = ensure_dense(*running_var);
        if (save_mean.has_value() && save_mean->defined()) sm_c = ensure_dense(*save_mean);
        if (save_invstd.has_value() && save_invstd->defined()) si_c = ensure_dense(*save_invstd);

        Tensor gi = output_mask[0]
            ? make_like_device(in_c, in_c.sizes().vec(), in_c.dtype()) : Tensor();
        Tensor gw = output_mask[1]
            ? make_like_device(in_c, {C}, in_c.dtype()) : Tensor();
        Tensor gb = output_mask[2]
            ? make_like_device(in_c, {C}, in_c.dtype()) : Tensor();

        TensorView gi_v(gi), gw_v(gw), gb_v(gb);
        TensorView go_v(go_c), in_v(in_c), w_v(w_c), rm_v(rm_c), rv_v(rv_c),
            sm_v(sm_c), si_v(si_c);
        std::array<bool, 3> mask{output_mask[0], output_mask[1], output_mask[2]};
        auto outs = std::make_tuple(
            static_cast<topsatenTensor>(gi_v),
            static_cast<topsatenTensor>(gw_v),
            static_cast<topsatenTensor>(gb_v));
        if (ok(topsatenNativeBatchNormBackward(outs, go_v, in_v, w_v, rm_v, rv_v,
                                               sm_v, si_v, train,
                                               static_cast<float>(eps), mask, vendor::stream()))) {
            return std::make_tuple(gi, gw, gb);
        }
    }
#endif
    return cpu_fallback::kernel<"native_batch_norm_backward",
                                sig::native_batch_norm_backward>(
        grad_out, input, weight, running_mean, running_var, save_mean, save_invstd,
        train, eps, output_mask);
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_legit_kernel(
    const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, Tensor& running_mean, Tensor& running_var,
    bool training, double momentum, double eps) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) && input.dim() >= 2) {
        const int64_t C = input.sizes()[1];
        Tensor in_c = ensure_dense(input);
        std::optional<Tensor> w_c, b_c;
        if (weight.has_value() && weight->defined()) w_c = ensure_dense(*weight);
        if (bias.has_value() && bias->defined()) b_c = ensure_dense(*bias);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        Tensor save_mean = make_like_device(in_c, {C}, ScalarType::Float32);
        Tensor save_var = make_like_device(in_c, {C}, ScalarType::Float32);
        TensorView out_v(out), sm_v(save_mean), sv_v(save_var), in_v(in_c),
            w_v(w_c), b_v(b_c), rm_v(running_mean), rv_v(running_var);
        if (ok(topsatenNativeBatchNorm(out_v, sm_v, sv_v, in_v, w_v, b_v, rm_v, rv_v,
                                       training, momentum, eps, vendor::stream()))) {
            return std::make_tuple(out, save_mean, save_var);
        }
    }
#endif
    return cpu_fallback::kernel<"_native_batch_norm_legit",
                                sig::_native_batch_norm_legit>(
        input, weight, bias, running_mean, running_var, training, momentum, eps);
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_legit_no_stats_kernel(
    const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, bool training, double momentum, double eps) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) && input.dim() >= 2) {
        const int64_t C = input.sizes()[1];
        Tensor in_c = ensure_dense(input);
        std::optional<Tensor> w_c, b_c;
        if (weight.has_value() && weight->defined()) w_c = ensure_dense(*weight);
        if (bias.has_value() && bias->defined()) b_c = ensure_dense(*bias);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        Tensor save_mean = make_like_device(in_c, {C}, ScalarType::Float32);
        Tensor save_var = make_like_device(in_c, {C}, ScalarType::Float32);
        TensorView out_v(out), sm_v(save_mean), sv_v(save_var), in_v(in_c),
            w_v(w_c), b_v(b_c), empty_rm, empty_rv;
        if (ok(topsatenNativeBatchNorm(out_v, sm_v, sv_v, in_v, w_v, b_v,
                                       empty_rm, empty_rv, training, momentum, eps, vendor::stream()))) {
            return std::make_tuple(out, save_mean, save_var);
        }
    }
#endif
    return cpu_fallback::kernel<"_native_batch_norm_legit.no_stats",
                                sig::_native_batch_norm_legit__no_stats>(
        input, weight, bias, training, momentum, eps);
}

Tensor native_dropout_backward_kernel(const Tensor& grad_output, const Tensor& mask,
                                      double scale) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && supported(mask)) {
        Tensor go_c = ensure_dense(grad_output);
        Tensor m_c = ensure_dense(mask);
        Tensor out = make_like_device(go_c, go_c.sizes().vec(), go_c.dtype());
        TensorView out_v(out), go_v(go_c), m_v(m_c);
        if (ok(topsatenNativeDropoutBackward(out_v, go_v, m_v, scale, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"native_dropout_backward",
                                sig::native_dropout_backward>(grad_output, mask, scale);
}

Tensor embedding_dense_backward_kernel(const Tensor& grad_output, const Tensor& indices,
                                       int64_t num_weights, int64_t padding_idx,
                                       bool scale_grad_by_freq) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && grad_output.dim() >= 1) {
        Tensor go_c = ensure_dense(grad_output);
        Tensor idx_c = is_gcu300() ? to_int32_index(indices) : ensure_dense(indices);
        const int64_t emb_dim = go_c.sizes().back();
        Tensor out = make_like_device(go_c, {num_weights, emb_dim}, go_c.dtype());
        TensorView out_v(out), go_v(go_c), idx_v(idx_c);
        if (ok(topsatenEmbeddingDenseBackward(out_v, go_v, idx_v, num_weights,
                                              padding_idx, scale_grad_by_freq, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"embedding_dense_backward",
                                sig::embedding_dense_backward>(
        grad_output, indices, num_weights, padding_idx, scale_grad_by_freq);
}

Tensor mse_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(target)) {
        Tensor s_c = ensure_dense(self);
        Tensor t_c = ensure_dense(target);
        std::vector<int64_t> out_sizes =
            reduction == 0 ? s_c.sizes().vec() : std::vector<int64_t>{};
        Tensor out = make_like_device(s_c, out_sizes, s_c.dtype());
        TensorView out_v(out), s_v(s_c), t_v(t_c);
        if (ok(topsatenMseLoss(out_v, s_v, t_v, reduction, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"mse_loss", sig::mse_loss>(self, target, reduction);
}

Tensor mse_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const Tensor& target, int64_t reduction) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && supported(self) &&
        supported(target)) {
        Tensor go_c = ensure_dense(grad_output);
        Tensor s_c = ensure_dense(self);
        Tensor t_c = ensure_dense(target);
        Tensor gi = make_like_device(s_c, s_c.sizes().vec(), s_c.dtype());
        TensorView gi_v(gi), go_v(go_c), s_v(s_c), t_v(t_c);
        if (ok(topsatenMseLossBackward(gi_v, go_v, s_v, t_v, reduction, vendor::stream()))) return gi;
    }
#endif
    return cpu_fallback::kernel<"mse_loss_backward", sig::mse_loss_backward>(
        grad_output, self, target, reduction);
}

std::tuple<Tensor, Tensor> nll_loss_forward_kernel(
    const Tensor& self, const Tensor& target, const std::optional<Tensor>& weight,
    int64_t reduction, int64_t ignore_index) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(target)) {
        Tensor s_c = ensure_dense(self);
        Tensor t_c = is_gcu300() ? to_int32_index(target) : ensure_dense(target);
        std::optional<Tensor> w_c;
        if (weight.has_value() && weight->defined()) w_c = ensure_dense(*weight);
        std::vector<int64_t> out_sizes =
            reduction == 0 ? t_c.sizes().vec() : std::vector<int64_t>{};
        Tensor out = make_like_device(s_c, out_sizes, s_c.dtype());
        Tensor total_w = make_like_device(s_c, {}, s_c.dtype());
        TensorView out_v(out), tw_v(total_w), s_v(s_c), t_v(t_c), w_v(w_c);
        auto outs = std::forward_as_tuple(
            static_cast<topsatenTensor&>(out_v),
            static_cast<topsatenTensor&>(tw_v));
        if (ok(topsatenNllLossForward(outs, s_v, t_v, w_v, reduction, ignore_index, vendor::stream()))) {
            return std::make_tuple(out, total_w);
        }
    }
#endif
    return cpu_fallback::kernel<"nll_loss_forward", sig::nll_loss_forward>(
        self, target, weight, reduction, ignore_index);
}

Tensor nll_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const Tensor& target, const std::optional<Tensor>& weight,
                                int64_t reduction, int64_t ignore_index,
                                const Tensor& total_weight) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && supported(self) &&
        supported(target) && supported(total_weight)) {
        Tensor go_c = ensure_dense(grad_output);
        Tensor s_c = ensure_dense(self);
        Tensor t_c = is_gcu300() ? to_int32_index(target) : ensure_dense(target);
        Tensor tw_c = ensure_dense(total_weight);
        std::optional<Tensor> w_c;
        if (weight.has_value() && weight->defined()) w_c = ensure_dense(*weight);
        Tensor gi = make_like_device(s_c, s_c.sizes().vec(), s_c.dtype());
        if (!is_gcu300()) {
            TensorView gi_v(gi), go_v(go_c), s_v(s_c), t_v(t_c), w_v(w_c), tw_v(tw_c);
            if (ok(topsatenNllLossBackward(gi_v, go_v, s_v, t_v, w_v, reduction,
                                           ignore_index, tw_v, vendor::stream()))) {
                return gi;
            }
        } else if (s_c.dim() == 2 && t_c.dim() == 1 && !w_c.has_value()) {
            // Device-side scatter path for GCU300 where the vendor backward kernel
            // targets GCU400: gi[i, target[i]] = -scale[i] for target[i] != ignore_index.
            const int64_t N = s_c.sizes()[0];
            Tensor zeros_gi = make_like_device(s_c, s_c.sizes().vec(), s_c.dtype());
            launch_fill(zeros_gi, 0.0);
            TensorView z_v(zeros_gi);
            Tensor valid = make_like_device(t_c, {N}, ScalarType::Bool);
            TensorView valid_v(valid), t_v(t_c);
            Tensor zero_i32 = make_like_device(t_c, {1}, ScalarType::Int32);
            launch_fill(zero_i32, 0.0);
            TensorView zi_v(zero_i32);
            Tensor safe_idx = make_like_device(t_c, {N}, ScalarType::Int32);
            TensorView si_v(safe_idx);

            bool prep_ok =
                ok(topsatenNe(valid_v, t_v,
                              scalar_of(static_cast<double>(ignore_index), ScalarType::Int32),
                              vendor::stream())) &&
                ok(topsatenWhere(si_v, valid_v, t_v, zi_v, vendor::stream()));

            Tensor neg_go = make_like_device(s_c, go_c.sizes().vec(), s_c.dtype());
            TensorView ngo_v(neg_go), go_v(go_c);
            prep_ok = prep_ok && ok(topsatenNeg(ngo_v, go_v, vendor::stream()));

            Tensor row_val = neg_go;
            if (prep_ok && reduction == 1) {
                Tensor scaled = make_like_device(s_c, go_c.sizes().vec(), s_c.dtype());
                TensorView sc_v(scaled), tw_v(tw_c);
                prep_ok = ok(topsatenDiv(sc_v, ngo_v, tw_v, vendor::stream()));
                row_val = scaled;
            }
            if (prep_ok) {
                Tensor zero_f = make_like_device(s_c, {1}, s_c.dtype());
                launch_fill(zero_f, 0.0);
                TensorView zf_v(zero_f);
                Tensor src_1d = make_like_device(s_c, {N}, s_c.dtype());
                TensorView s1d_v(src_1d), rv_v(row_val);
                prep_ok = ok(topsatenWhere(s1d_v, valid_v, rv_v, zf_v, vendor::stream()));
                if (prep_ok) {
                    Tensor idx_2d = safe_idx.reshape({N, 1});
                    Tensor src_2d = src_1d.reshape({N, 1});
                    TensorView gi_v(gi), idx2_v(idx_2d), src2_v(src_2d);
                    if (ok(topsatenScatter(gi_v, z_v, idx2_v, src2_v, 1,
                                           TOPSATEN_SCATTER_COMP_UPDATE, vendor::stream()))) {
                        return gi;
                    }
                }
            }
        }
    }
#endif
    return cpu_fallback::kernel<"nll_loss_backward", sig::nll_loss_backward>(
        grad_output, self, target, weight, reduction, ignore_index, total_weight);
}

std::tuple<Tensor, Tensor> nll_loss2d_forward_kernel(
    const Tensor& self, const Tensor& target, const std::optional<Tensor>& weight,
    int64_t reduction, int64_t ignore_index) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(target)) {
        Tensor s_c = ensure_dense(self);
        Tensor t_c = is_gcu300() ? to_int32_index(target) : ensure_dense(target);
        std::optional<Tensor> w_c;
        if (weight.has_value() && weight->defined()) w_c = ensure_dense(*weight);
        std::vector<int64_t> out_sizes =
            reduction == 0 ? t_c.sizes().vec() : std::vector<int64_t>{};
        Tensor out = make_like_device(s_c, out_sizes, s_c.dtype());
        Tensor total_w = make_like_device(s_c, {}, s_c.dtype());
        TensorView out_v(out), tw_v(total_w), s_v(s_c), t_v(t_c), w_v(w_c);
        auto outs = std::forward_as_tuple(
            static_cast<topsatenTensor&>(out_v),
            static_cast<topsatenTensor&>(tw_v));
        if (ok(topsatenNllLoss2dForward(outs, s_v, t_v, w_v, reduction, ignore_index, vendor::stream()))) {
            return std::make_tuple(out, total_w);
        }
    }
#endif
    return cpu_fallback::kernel<"nll_loss2d_forward", sig::nll_loss2d_forward>(
        self, target, weight, reduction, ignore_index);
}

Tensor nll_loss2d_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Tensor& target, const std::optional<Tensor>& weight,
                                  int64_t reduction, int64_t ignore_index,
                                  const Tensor& total_weight) {
    return cpu_fallback::kernel<"nll_loss2d_backward", sig::nll_loss2d_backward>(
        grad_output, self, target, weight, reduction, ignore_index, total_weight);
}

template <typename Sig>
struct NllLossAdapter;

template <>
struct NllLossAdapter<Tensor(const Tensor&, const Tensor&, const std::optional<Tensor>&, int64_t, int64_t)> {
    static Tensor call1d(const Tensor& self, const Tensor& target,
                         const std::optional<Tensor>& weight, int64_t reduction,
                         int64_t ignore_index) {
        return std::get<0>(nll_loss_forward_kernel(self, target, weight, reduction, ignore_index));
    }
    static Tensor call2d(const Tensor& self, const Tensor& target,
                         const std::optional<Tensor>& weight, int64_t reduction,
                         int64_t ignore_index) {
        return std::get<0>(nll_loss2d_forward_kernel(self, target, weight, reduction, ignore_index));
    }
};

template <>
struct NllLossAdapter<std::tuple<Tensor, Tensor>(const Tensor&, const Tensor&, const std::optional<Tensor>&, int64_t, int64_t)> {
    static std::tuple<Tensor, Tensor> call1d(const Tensor& self, const Tensor& target,
                                             const std::optional<Tensor>& weight, int64_t reduction,
                                             int64_t ignore_index) {
        return nll_loss_forward_kernel(self, target, weight, reduction, ignore_index);
    }
    static std::tuple<Tensor, Tensor> call2d(const Tensor& self, const Tensor& target,
                                             const std::optional<Tensor>& weight, int64_t reduction,
                                             int64_t ignore_index) {
        return nll_loss2d_forward_kernel(self, target, weight, reduction, ignore_index);
    }
};

Tensor cross_entropy_loss_kernel(const Tensor& self, const Tensor& target,
                                 const std::optional<Tensor>& weight, int64_t reduction,
                                 int64_t ignore_index, double label_smoothing) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(target)) {
        Tensor s_c = ensure_dense(self);
        const bool is_class_indices =
            target.dtype() == ScalarType::Int64 || target.dtype() == ScalarType::Int32;
        Tensor t_c = (is_class_indices && is_gcu300())
            ? to_int32_index(target) : ensure_dense(target);
        std::optional<Tensor> w_c;
        if (weight.has_value() && weight->defined()) w_c = ensure_dense(*weight);
        std::vector<int64_t> out_sizes;
        if (reduction == 0) {
            if (is_class_indices) {
                out_sizes = t_c.sizes().vec();
            } else if (s_c.dim() >= 2) {
                out_sizes.push_back(s_c.sizes()[0]);
                for (int64_t d = 2; d < s_c.dim(); ++d) out_sizes.push_back(s_c.sizes()[d]);
            }
        }
        Tensor out = make_like_device(s_c, out_sizes, s_c.dtype());
        TensorView out_v(out), s_v(s_c), t_v(t_c), w_v(w_c);
        if (ok(topsatenCrossEntropyLoss(out_v, s_v, t_v, w_v, reduction, ignore_index,
                                        label_smoothing, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"cross_entropy_loss", sig::cross_entropy_loss>(
        self, target, weight, reduction, ignore_index, label_smoothing);
}

Tensor smooth_l1_loss_kernel(const Tensor& self, const Tensor& target,
                             int64_t reduction, double beta) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(target)) {
        Tensor s_c = ensure_dense(self);
        Tensor t_c = ensure_dense(target);
        std::vector<int64_t> out_sizes =
            reduction == 0 ? s_c.sizes().vec() : std::vector<int64_t>{};
        Tensor out = make_like_device(s_c, out_sizes, s_c.dtype());
        TensorView out_v(out), s_v(s_c), t_v(t_c);
        if (ok(topsatenSmoothL1Loss(out_v, s_v, t_v, reduction, beta, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"smooth_l1_loss", sig::smooth_l1_loss>(
        self, target, reduction, beta);
}

Tensor huber_loss_kernel(const Tensor& self, const Tensor& target,
                         int64_t reduction, double delta) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(target)) {
        Tensor s_c = ensure_dense(self);
        Tensor t_c = ensure_dense(target);
        std::vector<int64_t> out_sizes =
            reduction == 0 ? s_c.sizes().vec() : std::vector<int64_t>{};
        Tensor out = make_like_device(s_c, out_sizes, s_c.dtype());
        TensorView out_v(out), s_v(s_c), t_v(t_c);
        if (ok(topsatenHuberLoss(out_v, s_v, t_v, reduction, delta, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"huber_loss", sig::huber_loss>(
        self, target, reduction, delta);
}

Tensor binary_cross_entropy_kernel(const Tensor& self, const Tensor& target,
                                   const std::optional<Tensor>& weight,
                                   int64_t reduction) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(target)) {
        Tensor s_c = ensure_dense(self);
        Tensor t_c = ensure_dense(target);
        std::optional<Tensor> w_c;
        if (weight.has_value() && weight->defined()) w_c = ensure_dense(*weight);
        std::vector<int64_t> out_sizes =
            reduction == 0 ? s_c.sizes().vec() : std::vector<int64_t>{};
        Tensor out = make_like_device(s_c, out_sizes, s_c.dtype());
        TensorView out_v(out), s_v(s_c), t_v(t_c), w_v(w_c);
        if (ok(topsatenBinaryCrossEntropy(out_v, s_v, t_v, w_v, reduction, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"binary_cross_entropy", sig::binary_cross_entropy>(
        self, target, weight, reduction);
}

Tensor multi_margin_loss_kernel(const Tensor& self, const Tensor& target,
                                const Scalar& p, const Scalar& margin,
                                const std::optional<Tensor>& weight,
                                int64_t reduction) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(target)) {
        Tensor s_c = ensure_dense(self);
        Tensor t_c = is_gcu300() ? to_int32_index(target) : ensure_dense(target);
        std::optional<Tensor> w_c;
        if (weight.has_value() && weight->defined()) w_c = ensure_dense(*weight);
        std::vector<int64_t> out_sizes =
            reduction == 0 ? t_c.sizes().vec() : std::vector<int64_t>{};
        Tensor out = make_like_device(s_c, out_sizes, s_c.dtype());
        TensorView out_v(out), s_v(s_c), t_v(t_c), w_v(w_c);
        if (ok(topsatenMultiMarginLoss(out_v, s_v, t_v,
                                       scalar_of(p.toDouble(), ScalarType::Int64),
                                       scalar_of(margin.toDouble(), s_c.dtype()),
                                       w_v, reduction, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"multi_margin_loss", sig::multi_margin_loss>(
        self, target, p, margin, weight, reduction);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuNnKernels) {
    m.impl("native_group_norm",
           static_cast<sig::native_group_norm*>(&native_group_norm_kernel));
    m.impl("group_norm", static_cast<sig::group_norm*>(&group_norm_kernel));
    m.impl("native_layer_norm_backward",
           static_cast<sig::native_layer_norm_backward*>(&native_layer_norm_backward_kernel));
    m.impl("native_batch_norm_backward",
           static_cast<sig::native_batch_norm_backward*>(&native_batch_norm_backward_kernel));
    m.impl("_native_batch_norm_legit",
           static_cast<sig::_native_batch_norm_legit*>(&native_batch_norm_legit_kernel));
    m.impl("_native_batch_norm_legit.no_stats",
           static_cast<sig::_native_batch_norm_legit__no_stats*>(
               &native_batch_norm_legit_no_stats_kernel));
    m.impl("native_dropout_backward",
           static_cast<sig::native_dropout_backward*>(&native_dropout_backward_kernel));
    m.impl("embedding_dense_backward",
           static_cast<sig::embedding_dense_backward*>(&embedding_dense_backward_kernel));
    m.impl("mse_loss", static_cast<sig::mse_loss*>(&mse_loss_kernel));
    m.impl("mse_loss_backward",
           static_cast<sig::mse_loss_backward*>(&mse_loss_backward_kernel));
    m.impl("nll_loss",
           static_cast<sig::nll_loss*>(&NllLossAdapter<sig::nll_loss>::call1d));
    m.impl("nll_loss_forward",
           static_cast<sig::nll_loss_forward*>(&nll_loss_forward_kernel));
    m.impl("nll_loss_backward",
           static_cast<sig::nll_loss_backward*>(&nll_loss_backward_kernel));
    m.impl("nll_loss2d",
           static_cast<sig::nll_loss2d*>(&NllLossAdapter<sig::nll_loss2d>::call2d));
    m.impl("nll_loss2d_forward",
           static_cast<sig::nll_loss2d_forward*>(&nll_loss2d_forward_kernel));
    m.impl("nll_loss2d_backward",
           static_cast<sig::nll_loss2d_backward*>(&nll_loss2d_backward_kernel));
    m.impl("cross_entropy_loss",
           static_cast<sig::cross_entropy_loss*>(&cross_entropy_loss_kernel));
    m.impl("smooth_l1_loss", static_cast<sig::smooth_l1_loss*>(&smooth_l1_loss_kernel));
    m.impl("huber_loss", static_cast<sig::huber_loss*>(&huber_loss_kernel));
    m.impl("binary_cross_entropy",
           static_cast<sig::binary_cross_entropy*>(&binary_cross_entropy_kernel));
    m.impl("multi_margin_loss",
           static_cast<sig::multi_margin_loss*>(&multi_margin_loss_kernel));
}

} // namespace gcu
} // namespace tensorplay
