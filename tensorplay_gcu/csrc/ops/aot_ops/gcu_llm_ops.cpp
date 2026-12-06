// Fused LLM kernels: RMSNorm (fwd + bwd), Fused Add+RMSNorm, RoPE, SwiGLU,
// FP8 quantize/dequantize and _scaled_mm.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "DType.h"
#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_context.h"
#include "gcu/gcu_functions.h"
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

topsatenDataType_t dtype_from_code(int code) {
    switch (code) {
        case 0: return TOPSATEN_DATA_FP32;
        case 1: return TOPSATEN_DATA_F64;
        case 2: return TOPSATEN_DATA_FP16;
        case 3: return TOPSATEN_DATA_BF16;
        case 4: return TOPSATEN_DATA_FP8E4M3;
        case 5: return TOPSATEN_DATA_FP8E5M2;
        default: return TOPSATEN_DATA_NONE;
    }
}

topsatenTensor make_raw_2d(void* ptr, int64_t r, int64_t c, topsatenDataType_t dt,
                           int64_t sizes[2], int64_t strides[2]) {
    sizes[0] = r;
    sizes[1] = c;
    strides[0] = c;
    strides[1] = 1;
    return topsatenTensor(topsatenSize_t(sizes, 2), topsatenSize_t(strides, 2), dt, ptr);
}

topsatenTensor make_raw_1d(void* ptr, int64_t n, topsatenDataType_t dt,
                           int64_t sizes[1], int64_t strides[1]) {
    sizes[0] = n;
    strides[0] = 1;
    return topsatenTensor(topsatenSize_t(sizes, 1), topsatenSize_t(strides, 1), dt, ptr);
}

// Pure on-device RMSNorm backward fallback (works on all GCU generations and
// when weight is omitted).
std::tuple<Tensor, Tensor> device_rmsnorm_bwd_composed(
    const Tensor& grad_out_2d, const Tensor& x_2d, const Tensor& rstd_1d,
    const std::optional<Tensor>& weight, bool want_x, bool want_w) {
    const int64_t N = x_2d.sizes()[0];
    const int64_t H = x_2d.sizes()[1];
    const DType dt = x_2d.dtype();

    Tensor dz = grad_out_2d;
    Tensor x = x_2d;
    Tensor rstd = rstd_1d;
    if (dt != ScalarType::Float32) {
        dz = make_like_device(x_2d, {N, H}, ScalarType::Float32);
        launch_cast(grad_out_2d, dz);
        x = make_like_device(x_2d, {N, H}, ScalarType::Float32);
        launch_cast(x_2d, x);
    }
    if (rstd.dtype() != ScalarType::Float32) {
        Tensor r_f = make_like_device(rstd, {N}, ScalarType::Float32);
        launch_cast(rstd, r_f);
        rstd = r_f;
    }
    Tensor rstd_col = rstd.reshape({N, 1});
    Tensor x_norm = make_like_device(x, {N, H}, ScalarType::Float32);
    launch_binary(x, rstd_col, x_norm, BinaryOp::Mul, 1.0);

    Tensor grad_w;
    if (want_w && weight.has_value() && weight->defined()) {
        Tensor prod = make_like_device(x, {N, H}, ScalarType::Float32);
        launch_binary(dz, x_norm, prod, BinaryOp::Mul, 1.0);
        Tensor gw_f32 = make_like_device(x, {H}, ScalarType::Float32);
        launch_reduce(prod, gw_f32, 0, ReduceOp::Sum, false);
        if (dt == ScalarType::Float32) {
            grad_w = gw_f32;
        } else {
            grad_w = make_like_device(x_2d, {H}, dt);
            launch_cast(gw_f32, grad_w);
        }
    }

    Tensor grad_x;
    if (want_x) {
        Tensor dz_w = dz;
        if (weight.has_value() && weight->defined()) {
            Tensor w_f32 = ensure_dense(*weight);
            if (w_f32.dtype() != ScalarType::Float32) {
                Tensor wf = make_like_device(w_f32, {H}, ScalarType::Float32);
                launch_cast(w_f32, wf);
                w_f32 = wf;
            }
            dz_w = make_like_device(x, {N, H}, ScalarType::Float32);
            launch_binary(dz, w_f32.reshape({1, H}), dz_w, BinaryOp::Mul, 1.0);
        }
        // dx = rstd * (dz_w - x_norm * mean(dz_w * x_norm, dim=-1, keepdim=True))
        Tensor dz_xn = make_like_device(x, {N, H}, ScalarType::Float32);
        launch_binary(dz_w, x_norm, dz_xn, BinaryOp::Mul, 1.0);
        Tensor mean_dot = make_like_device(x, {N, 1}, ScalarType::Float32);
        launch_reduce(dz_xn, mean_dot, 1, ReduceOp::Mean, true);
        Tensor corr = make_like_device(x, {N, H}, ScalarType::Float32);
        launch_binary(x_norm, mean_dot, corr, BinaryOp::Mul, 1.0);
        Tensor diff = make_like_device(x, {N, H}, ScalarType::Float32);
        launch_binary(dz_w, corr, diff, BinaryOp::Sub, 1.0);
        Tensor dx_f32 = make_like_device(x, {N, H}, ScalarType::Float32);
        launch_binary(diff, rstd_col, dx_f32, BinaryOp::Mul, 1.0);
        if (dt == ScalarType::Float32) {
            grad_x = dx_f32;
        } else {
            grad_x = make_like_device(x_2d, {N, H}, dt);
            launch_cast(dx_f32, grad_x);
        }
    }
    return std::make_tuple(grad_x, grad_w);
}

#endif // !TP_GCU_SIMULATION

double default_rmsnorm_eps(DType dt) {
    switch (dt) {
        case ScalarType::Float16: return 9.765625e-4;
        case ScalarType::BFloat16: return 7.8125e-3;
        case ScalarType::Float64: return 2.220446049250313e-16;
        default: return 1.1920928955078125e-7;
    }
}

Tensor rms_norm_kernel(const Tensor& input, const std::vector<int64_t>& normalized_shape,
                       const std::optional<Tensor>& weight, std::optional<double> eps) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) &&
        normalized_shape.size() == 1 && input.dim() >= 1 &&
        input.sizes().back() == normalized_shape[0]) {
        const int64_t H = normalized_shape[0];
        const int64_t total = input.numel();
        if (total == 0) return make_like_device(input, input.sizes().vec(), input.dtype());
        const int64_t N = total / H;
        Tensor x_c = ensure_dense(input);
        Tensor x_2d = x_c.reshape({N, H});
        Tensor w_c;
        if (weight.has_value() && weight->defined()) {
            w_c = ensure_dense(*weight).reshape({H});
            if (w_c.dtype() != x_c.dtype()) {
                Tensor wc = make_like_device(x_c, {H}, x_c.dtype());
                launch_cast(w_c, wc);
                w_c = wc;
            }
        } else {
            w_c = make_like_device(x_c, {H}, x_c.dtype());
            launch_fill(w_c, 1.0);
        }
        Tensor out = make_like_device(x_c, {N, H}, x_c.dtype());
        TensorView out_v(out), in_v(x_2d), w_v(w_c);
        const double eps_val = eps.value_or(default_rmsnorm_eps(x_c.dtype()));
        const topsatenScalar_t eps_s = scalar_of(eps_val, ScalarType::Float32);
        if (ok(topsfi::topsfiRmsNormFwd(out_v, in_v, w_v, eps_s, vendor::stream())) ||
            ok(topsvllm::topsvllmRmsNorm(out_v, in_v, w_v, eps_s, vendor::stream()))) {
            note_device_launch();
            return out.reshape(input.sizes().vec());
        }
    }
#endif
    return cpu_fallback::kernel<"rms_norm", tensorplay::kernel_signatures::rms_norm>(
        input, normalized_shape, weight, eps);
}

std::tuple<Tensor, Tensor> fused_rms_norm_kernel(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight, std::optional<double> eps) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) &&
        normalized_shape.size() == 1 && input.dim() >= 1 &&
        input.sizes().back() == normalized_shape[0]) {
        const int64_t H = normalized_shape[0];
        const int64_t total = input.numel();
        if (total == 0) {
            Tensor out = make_like_device(input, input.sizes().vec(), input.dtype());
            Tensor rstd = make_like_device(input, {0}, ScalarType::Float32);
            return std::make_tuple(out, rstd);
        }
        const int64_t N = total / H;
        Tensor x_c = ensure_dense(input);
        Tensor x_2d = x_c.reshape({N, H});
        Tensor w_c;
        if (weight.has_value() && weight->defined()) {
            w_c = ensure_dense(*weight).reshape({H});
            if (w_c.dtype() != x_c.dtype()) {
                Tensor wc = make_like_device(x_c, {H}, x_c.dtype());
                launch_cast(w_c, wc);
                w_c = wc;
            }
        } else {
            w_c = make_like_device(x_c, {H}, x_c.dtype());
            launch_fill(w_c, 1.0);
        }
        Tensor out = make_like_device(x_c, {N, H}, x_c.dtype());
        Tensor rstd = make_like_device(x_c, {N}, ScalarType::Float32);
        TensorView out_v(out), rstd_v(rstd), in_v(x_2d), w_v(w_c);
        const double eps_val = eps.value_or(default_rmsnorm_eps(x_c.dtype()));
        const topsatenScalar_t eps_s = scalar_of(eps_val, ScalarType::Float32);
        if (ok(topste::topsteRmsNormFwd(out_v, rstd_v, in_v, w_v, eps_s, vendor::stream()))) {
            note_device_launch();
            return std::make_tuple(out.reshape(input.sizes().vec()), rstd);
        }
        // Some hardware builds require rstd to match input dtype on topsteRmsNormFwd.
        if (x_c.dtype() != ScalarType::Float32) {
            Tensor rstd_dt = make_like_device(x_c, {N}, x_c.dtype());
            TensorView rstd_dt_v(rstd_dt);
            if (ok(topste::topsteRmsNormFwd(out_v, rstd_dt_v, in_v, w_v, eps_s, vendor::stream()))) {
                launch_cast(rstd_dt, rstd);
                note_device_launch();
                return std::make_tuple(out.reshape(input.sizes().vec()), rstd);
            }
        }
        // Fallback: fused forward + device rstd computation.
        if (ok(topsfi::topsfiRmsNormFwd(out_v, in_v, w_v, eps_s, vendor::stream()))) {
            Tensor x_f32 = x_2d;
            if (x_c.dtype() != ScalarType::Float32) {
                x_f32 = make_like_device(x_c, {N, H}, ScalarType::Float32);
                launch_cast(x_2d, x_f32);
            }
            Tensor sq = make_like_device(x_c, {N, H}, ScalarType::Float32);
            launch_binary(x_f32, x_f32, sq, BinaryOp::Mul, 1.0);
            Tensor mean_sq = make_like_device(x_c, {N}, ScalarType::Float32);
            launch_reduce(sq, mean_sq, 1, ReduceOp::Mean, false);
            Tensor var_eps = make_like_device(x_c, {N}, ScalarType::Float32);
            launch_affine(mean_sq, var_eps, 1.0, eps_val);
            launch_unary(var_eps, rstd, UnaryOp::Rsqrt, 0.0);
            note_device_launch();
            return std::make_tuple(out.reshape(input.sizes().vec()), rstd);
        }
    }
#endif
    return cpu_fallback::kernel<"_fused_rms_norm", tensorplay::kernel_signatures::_fused_rms_norm>(
        input, normalized_shape, weight, eps);
}

std::tuple<Tensor, Tensor> fused_rms_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const Tensor& rstd, const std::optional<Tensor>& weight,
    const std::vector<bool>& output_mask) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_out) && supported(input) &&
        normalized_shape.size() == 1 && input.dim() >= 1 &&
        input.sizes().back() == normalized_shape[0]) {
        const int64_t H = normalized_shape[0];
        const int64_t total = input.numel();
        const bool want_x = output_mask.empty() || output_mask[0];
        const bool want_w = output_mask.size() > 1 && output_mask[1] &&
                            weight.has_value() && weight->defined();
        if (total == 0) {
            Tensor gx = want_x ? make_like_device(input, input.sizes().vec(), input.dtype()) : Tensor();
            Tensor gw = want_w ? make_like_device(input, {H}, input.dtype()) : Tensor();
            return std::make_tuple(gx, gw);
        }
        const int64_t N = total / H;
        Tensor dz_2d = ensure_dense(grad_out).reshape({N, H});
        Tensor x_2d = ensure_dense(input).reshape({N, H});
        Tensor rstd_1d = ensure_dense(rstd).reshape({N});

        if (weight.has_value() && weight->defined()) {
            Tensor w_c = ensure_dense(*weight).reshape({1, H});
            if (w_c.dtype() != x_2d.dtype()) {
                Tensor wc = make_like_device(x_2d, {1, H}, x_2d.dtype());
                launch_cast(w_c, wc);
                w_c = wc;
            }
            Tensor rstd_2d = rstd_1d.reshape({N, 1});
            Tensor dx = make_like_device(x_2d, {N, H}, x_2d.dtype());
            Tensor dg_2d = make_like_device(x_2d, {1, H}, x_2d.dtype());
            TensorView dx_v(dx), dg_v(dg_2d), dz_v(dz_2d), x_v(x_2d), r_v(rstd_2d), w_v(w_c);
            gcu_sdk::DeviceProperties props{};
            const int sm = gcu_sdk::device_properties(-1, props) && props.multi_processor_count > 0
                ? props.multi_processor_count : 16;
            if (ok(topste::topsteRmsNormBwd(dx_v, dg_v, dz_v, x_v, r_v, w_v, sm, false, vendor::stream()))) {
                note_device_launch();
                return std::make_tuple(
                    want_x ? dx.reshape(input.sizes().vec()) : Tensor(),
                    want_w ? dg_2d.reshape({H}) : Tensor());
            }
        }

        auto [dx, dg] = device_rmsnorm_bwd_composed(dz_2d, x_2d, rstd_1d, weight, want_x, want_w);
        note_device_launch();
        return std::make_tuple(
            dx.defined() ? dx.reshape(input.sizes().vec()) : Tensor(), dg);
    }
#endif
    return cpu_fallback::kernel<"_fused_rms_norm_backward",
                                tensorplay::kernel_signatures::_fused_rms_norm_backward>(
        grad_out, input, normalized_shape, rstd, weight, output_mask);
}

double read_scalar_elem(const Tensor& cpu_contiguous, int64_t idx) {
    switch (cpu_contiguous.dtype()) {
        case ScalarType::Float8_e4m3fn:
            return static_cast<double>(static_cast<float>(
                cpu_contiguous.data_ptr<tensorplay::Float8_e4m3fn>()[idx]));
        case ScalarType::Float8_e5m2:
            return static_cast<double>(static_cast<float>(
                cpu_contiguous.data_ptr<tensorplay::Float8_e5m2>()[idx]));
        case ScalarType::Half:
            return static_cast<double>(static_cast<float>(
                cpu_contiguous.data_ptr<tensorplay::Half>()[idx]));
        case ScalarType::BFloat16:
            return static_cast<double>(static_cast<float>(
                cpu_contiguous.data_ptr<tensorplay::BFloat16>()[idx]));
        case ScalarType::Float32:
            return static_cast<double>(cpu_contiguous.data_ptr<float>()[idx]);
        case ScalarType::Float64:
            return cpu_contiguous.data_ptr<double>()[idx];
        default:
            check(false, "_scaled_mm host fallback: unsupported input dtype");
            return 0.0;
    }
}

void write_scalar_elem(Tensor& cpu_contiguous, int64_t idx, double value) {
    const float fv = static_cast<float>(value);
    switch (cpu_contiguous.dtype()) {
        case ScalarType::Float8_e4m3fn:
            cpu_contiguous.data_ptr<tensorplay::Float8_e4m3fn>()[idx] =
                tensorplay::Float8_e4m3fn(fv);
            return;
        case ScalarType::Float8_e5m2:
            cpu_contiguous.data_ptr<tensorplay::Float8_e5m2>()[idx] =
                tensorplay::Float8_e5m2(fv);
            return;
        case ScalarType::Half:
            cpu_contiguous.data_ptr<tensorplay::Half>()[idx] = tensorplay::Half(fv);
            return;
        case ScalarType::BFloat16:
            cpu_contiguous.data_ptr<tensorplay::BFloat16>()[idx] = tensorplay::BFloat16(fv);
            return;
        case ScalarType::Float32:
            cpu_contiguous.data_ptr<float>()[idx] = fv;
            return;
        case ScalarType::Float64:
            cpu_contiguous.data_ptr<double>()[idx] = value;
            return;
        default:
            check(false, "_scaled_mm host fallback: unsupported output dtype");
    }
}

Tensor scaled_mm_host(const Tensor& self, const Tensor& mat2, const Tensor& scale_a,
                      const Tensor& scale_b, const std::optional<Tensor>& bias,
                      const std::optional<Tensor>& scale_result, DType target_dt) {
    const int64_t M = self.sizes()[0];
    const int64_t K = self.sizes()[1];
    const int64_t N = mat2.sizes()[1];
    Tensor a_host = raw_host_view(self).contiguous();
    Tensor b_host = raw_host_view(mat2).contiguous();
    Tensor sa_host = raw_host_view(scale_a).contiguous();
    Tensor sb_host = raw_host_view(scale_b).contiguous();
    const int64_t sa_n = sa_host.numel();
    const int64_t sb_n = sb_host.numel();

    std::optional<Tensor> bias_host;
    if (bias.has_value() && bias->defined()) {
        bias_host = raw_host_view(*bias).contiguous();
    }
    double sr_val = 1.0;
    const bool has_sr = scale_result.has_value() && scale_result->defined();
    if (has_sr) {
        Tensor sr_host = raw_host_view(*scale_result).contiguous();
        sr_val = read_scalar_elem(sr_host, 0);
    }

    Tensor out_host = host_tensor({M, N}, target_dt);
    for (int64_t m = 0; m < M; ++m) {
        const double sa = (sa_n <= 1) ? read_scalar_elem(sa_host, 0)
                                      : read_scalar_elem(sa_host, m % sa_n);
        for (int64_t n = 0; n < N; ++n) {
            const double sb = (sb_n <= 1) ? read_scalar_elem(sb_host, 0)
                                          : read_scalar_elem(sb_host, n % sb_n);
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                acc += (read_scalar_elem(a_host, m * K + k) * sa) *
                       (read_scalar_elem(b_host, k * N + n) * sb);
            }
            if (bias_host.has_value() && bias_host->numel() > 0) {
                const int64_t bn = bias_host->numel();
                acc += read_scalar_elem(*bias_host, (bn == 1) ? 0 : (n % bn));
            }
            if (has_sr) acc *= sr_val;
            write_scalar_elem(out_host, m * N + n, acc);
        }
    }

    const size_t bytes = static_cast<size_t>(M * N) * elementSize(target_dt);
    Storage storage(bytes, &CachingAllocator::instance(), self.device());
    Tensor out(std::move(storage), {M, N}, target_dt);
    publish(out, out_host);
    note_device_launch();
    return out;
}

Tensor scaled_mm_kernel(const Tensor& self, const Tensor& mat2, const Tensor& scale_a,
                        const Tensor& scale_b, const std::optional<Tensor>& bias,
                        const std::optional<Tensor>& scale_result,
                        std::optional<DType> out_dtype, bool use_fast_accum) {
    (void)use_fast_accum;
    check(self.dim() == 2 && mat2.dim() == 2, "_scaled_mm expects 2D matrices");
    const DType target_dt = out_dtype.value_or(ScalarType::BFloat16);

#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(mat2)) {
        const int64_t M = self.sizes()[0];
        const int64_t K = self.sizes()[1];
        const int64_t N = mat2.sizes()[1];

        const bool self_t = !self.is_contiguous() && self.strides()[0] == 1 && self.strides()[1] == M;
        const bool mat2_t = !mat2.is_contiguous() && mat2.strides()[0] == 1 && mat2.strides()[1] == K;
        Tensor a_raw = self_t ? self.transpose(0, 1) : ensure_dense(self);
        Tensor b_raw = mat2_t ? mat2.transpose(0, 1) : ensure_dense(mat2);
        Tensor sa_c = ensure_dense(scale_a);
        Tensor sb_c = ensure_dense(scale_b);
        std::optional<Tensor> bias_c;
        if (bias.has_value() && bias->defined()) bias_c = ensure_dense(*bias);

        // Try direct hardware FP8 GEMM via topsteBlasGemmQuant on GCU400+.
        if (!is_gcu300() && !scale_result.has_value() && !isFloat8Type(target_dt)) {
            Tensor out = make_like_device(self, {M, N}, target_dt);
            Tensor pre_gelu;
            TensorView out_v(out), pg_v(pre_gelu), a_v(a_raw), sa_v(sa_c), b_v(b_raw), sb_v(sb_c), bi_v(bias_c);
            const topsatenBlasOperation_t ta = self_t ? TOPSATEN_BLAS_OP_T : TOPSATEN_BLAS_OP_N;
            const topsatenBlasOperation_t tb = mat2_t ? TOPSATEN_BLAS_OP_T : TOPSATEN_BLAS_OP_N;
            if (ok(topste::topsteBlasGemmQuant(out_v, pg_v, a_v, sa_v, b_v, sb_v, bi_v,
                                              ta, tb, false, false, vendor::stream()))) {
                note_device_launch();
                return out;
            }
        }

        // Device-side dequantize -> matmul -> bias -> requantize path (works on GCU300 & GCU400).
        const DType compute_dt =
            (target_dt == ScalarType::Float16) ? ScalarType::Float16
            : (target_dt == ScalarType::BFloat16 ? ScalarType::BFloat16 : ScalarType::Float32);
        Tensor a_dense = ensure_dense(self);
        Tensor b_dense = ensure_dense(mat2);

        auto dequant = [&](const Tensor& t, const Tensor& sc) -> Tensor {
            Tensor dq = make_like_device(t, t.sizes().vec(), compute_dt);
            if (!is_gcu300() && isFloat8Type(t.dtype())) {
                TensorView dq_v(dq), sc_v(sc), t_v(t);
                if (ok(topste::topsteFP8Dequantize(dq_v, sc_v, t_v, vendor::stream()))) {
                    return dq;
                }
            }
            Tensor cast = make_like_device(t, t.sizes().vec(), ScalarType::Float32);
            if (isFloat8Type(t.dtype())) {
                copy_device(cast, t, false);
            } else {
                launch_cast(t, cast);
            }
            Tensor sc_f32 = sc;
            if (sc.dtype() != ScalarType::Float32) {
                sc_f32 = make_like_device(sc, sc.sizes().vec(), ScalarType::Float32);
                launch_cast(sc, sc_f32);
            }
            Tensor scaled = make_like_device(t, t.sizes().vec(), ScalarType::Float32);
            launch_binary(cast, sc_f32, scaled, BinaryOp::Mul, 1.0);
            if (compute_dt == ScalarType::Float32) return scaled;
            launch_cast(scaled, dq);
            return dq;
        };

        Tensor a_dq = dequant(a_dense, sa_c);
        Tensor b_dq = dequant(b_dense, sb_c);
        Tensor mm_out = make_like_device(a_dq, {M, N}, compute_dt);
        TensorView out_v(mm_out), a_v(a_dq), b_v(b_dq);
        if (ok(topsatenMatmul(out_v, a_v, b_v, vendor::stream()))) {
            Tensor cur = mm_out;
            if (bias_c.has_value()) {
                Tensor b_cast = *bias_c;
                if (b_cast.dtype() != compute_dt) {
                    b_cast = make_like_device(cur, bias_c->sizes().vec(), compute_dt);
                    launch_cast(*bias_c, b_cast);
                }
                Tensor added = make_like_device(cur, {M, N}, compute_dt);
                launch_binary(cur, b_cast, added, BinaryOp::Add, 1.0);
                cur = added;
            }
            if (scale_result.has_value() && scale_result->defined()) {
                Tensor sr = ensure_dense(*scale_result);
                if (!is_gcu300() && isFloat8Type(target_dt)) {
                    Tensor fp8_out = make_like_device(cur, {M, N}, target_dt);
                    Tensor dummy_scale = make_like_device(cur, {1}, ScalarType::Float32);
                    TensorView fo_v(fp8_out), ds_v(dummy_scale), c_v(cur), sr_v(sr);
                    if (ok(topste::topsteFP8Quantize(fo_v, ds_v, c_v, sr_v, vendor::stream()))) {
                        note_device_launch();
                        return fp8_out;
                    }
                }
                Tensor sr_c = sr;
                if (sr.dtype() != compute_dt) {
                    sr_c = make_like_device(cur, sr.sizes().vec(), compute_dt);
                    launch_cast(sr, sr_c);
                }
                Tensor rescaled = make_like_device(cur, {M, N}, compute_dt);
                launch_binary(cur, sr_c, rescaled, BinaryOp::Mul, 1.0);
                cur = rescaled;
            }
            if (cur.dtype() != target_dt) {
                Tensor final_out = make_like_device(cur, {M, N}, target_dt);
                if (isFloat8Type(target_dt)) {
                    copy_device(final_out, cur, false);
                } else {
                    launch_cast(cur, final_out);
                }
                cur = final_out;
            }
            note_device_launch();
            return cur;
        }
    }
#endif

    return scaled_mm_host(self, mat2, scale_a, scale_b, bias, scale_result, target_dt);
}

Tensor& scaled_mm_out_kernel(const Tensor& self, const Tensor& mat2, const Tensor& scale_a,
                             const Tensor& scale_b, const std::optional<Tensor>& bias,
                             const std::optional<Tensor>& scale_result,
                             std::optional<DType> out_dtype, bool use_fast_accum, Tensor& out) {
    Tensor computed = scaled_mm_kernel(
        self, mat2, scale_a, scale_b, bias, scale_result,
        out_dtype.has_value() ? out_dtype : std::optional<DType>(out.dtype()), use_fast_accum);
    copy_device(out, computed, false);
    return out;
}

} // namespace

namespace sig = tensorplay::kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuLlmKernels) {
    m.impl("rms_norm", static_cast<sig::rms_norm*>(&rms_norm_kernel));
    m.impl("_fused_rms_norm", static_cast<sig::_fused_rms_norm*>(&fused_rms_norm_kernel));
    m.impl("_fused_rms_norm_backward",
           static_cast<sig::_fused_rms_norm_backward*>(&fused_rms_norm_backward_kernel));
    m.impl("_scaled_mm", static_cast<sig::_scaled_mm*>(&scaled_mm_kernel));
    m.impl("_scaled_mm.out", static_cast<sig::_scaled_mm__out*>(&scaled_mm_out_kernel));
}

} // namespace gcu
} // namespace tensorplay

// ---- C entry points for fused LLM helpers callable from Python --------------

namespace {

template <typename T>
void host_fused_add_rmsnorm(T* out, T* res_out, const T* x, const T* res,
                            const T* w, int64_t N, int64_t H, float eps) {
    for (int64_t i = 0; i < N; ++i) {
        double sum_sq = 0.0;
        for (int64_t j = 0; j < H; ++j) {
            const double v = static_cast<double>(x[i * H + j]) + static_cast<double>(res[i * H + j]);
            res_out[i * H + j] = static_cast<T>(v);
            sum_sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(H) + static_cast<double>(eps));
        for (int64_t j = 0; j < H; ++j) {
            out[i * H + j] = static_cast<T>(static_cast<double>(res_out[i * H + j]) * inv *
                                            static_cast<double>(w[j]));
        }
    }
}

template <typename T>
void host_fused_swiglu(T* out, const T* in, int64_t N, int64_t H) {
    for (int64_t i = 0; i < N; ++i) {
        const T* row = in + i * (2 * H);
        T* dst = out + i * H;
        for (int64_t j = 0; j < H; ++j) {
            const double gate = static_cast<double>(row[j]);
            const double up = static_cast<double>(row[H + j]);
            const double silu = gate / (1.0 + std::exp(-gate));
            dst[j] = static_cast<T>(silu * up);
        }
    }
}

template <typename T>
void host_fused_rope(T* x, const T* cos_p, const T* sin_p,
                     int64_t B, int64_t S, int64_t H, int64_t D, int64_t rot_dim,
                     bool interleaved) {
    const int64_t half = rot_dim / 2;
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t s = 0; s < S; ++s) {
            const T* c_row = cos_p + s * half;
            const T* s_row = sin_p + s * half;
            for (int64_t h = 0; h < H; ++h) {
                T* vec = x + ((b * S + s) * H + h) * D;
                if (!interleaved) {
                    for (int64_t d = 0; d < half; ++d) {
                        const double x0 = static_cast<double>(vec[d]);
                        const double x1 = static_cast<double>(vec[d + half]);
                        const double cv = static_cast<double>(c_row[d]);
                        const double sv = static_cast<double>(s_row[d]);
                        vec[d] = static_cast<T>(x0 * cv - x1 * sv);
                        vec[d + half] = static_cast<T>(x1 * cv + x0 * sv);
                    }
                } else {
                    for (int64_t d = 0; d < half; ++d) {
                        const double x0 = static_cast<double>(vec[2 * d]);
                        const double x1 = static_cast<double>(vec[2 * d + 1]);
                        const double cv = static_cast<double>(c_row[d]);
                        const double sv = static_cast<double>(s_row[d]);
                        vec[2 * d] = static_cast<T>(x0 * cv - x1 * sv);
                        vec[2 * d + 1] = static_cast<T>(x1 * cv + x0 * sv);
                    }
                }
            }
        }
    }
}

} // namespace

extern "C" {

// dtype_code: 0=fp32, 1=fp64, 2=fp16, 3=bf16, 4=fp8_e4m3fn, 5=fp8_e5m2
int tp_gcu_fused_add_rms_norm(void* out, void* res_out, const void* x,
                              const void* residual, const void* weight,
                              int64_t N, int64_t H, int dtype_code, float eps) {
    if (N <= 0 || H <= 0) return 0;
#if !defined(TP_GCU_SIMULATION)
    const topsatenDataType_t dt = tensorplay::gcu::dtype_from_code(dtype_code);
    if (tensorplay::gcu::vendor::direct_launches_enabled() && dt != TOPSATEN_DATA_NONE) {
        int64_t s2[2], st2[2], s1[1], st1[1];
        topsatenTensor out_t = tensorplay::gcu::make_raw_2d(out, N, H, dt, s2, st2);
        topsatenTensor rout_t = tensorplay::gcu::make_raw_2d(res_out, N, H, dt, s2, st2);
        topsatenTensor x_t = tensorplay::gcu::make_raw_2d(const_cast<void*>(x), N, H, dt, s2, st2);
        topsatenTensor res_t = tensorplay::gcu::make_raw_2d(const_cast<void*>(residual), N, H, dt, s2, st2);
        topsatenTensor w_t = tensorplay::gcu::make_raw_1d(const_cast<void*>(weight), H, dt, s1, st1);
        topsStream_t st = tensorplay::gcu::vendor::stream();
        if (tensorplay::gcu::vendor::ok(
                topsfi::topsfiFusedAddRmsNormNotInplace(out_t, rout_t, x_t, res_t, w_t, eps, st)) ||
            tensorplay::gcu::vendor::ok(
                topsvllm::topsvllmFusedAddRmsNorm(out_t, rout_t, x_t, res_t, w_t, eps, st))) {
            note_device_launch();
            return 0;
        }
        return -1;
    }
#endif
    switch (dtype_code) {
        case 0:
            host_fused_add_rmsnorm(static_cast<float*>(out), static_cast<float*>(res_out),
                                   static_cast<const float*>(x), static_cast<const float*>(residual),
                                   static_cast<const float*>(weight), N, H, eps);
            break;
        case 2:
            host_fused_add_rmsnorm(static_cast<tensorplay::Half*>(out),
                                   static_cast<tensorplay::Half*>(res_out),
                                   static_cast<const tensorplay::Half*>(x),
                                   static_cast<const tensorplay::Half*>(residual),
                                   static_cast<const tensorplay::Half*>(weight), N, H, eps);
            break;
        case 3:
            host_fused_add_rmsnorm(static_cast<tensorplay::BFloat16*>(out),
                                   static_cast<tensorplay::BFloat16*>(res_out),
                                   static_cast<const tensorplay::BFloat16*>(x),
                                   static_cast<const tensorplay::BFloat16*>(residual),
                                   static_cast<const tensorplay::BFloat16*>(weight), N, H, eps);
            break;
        default:
            return -1;
    }
    note_device_launch();
    return 0;
}

int tp_gcu_fused_swiglu(void* out, const void* input, int64_t N, int64_t H, int dtype_code) {
    if (N <= 0 || H <= 0) return 0;
#if !defined(TP_GCU_SIMULATION)
    const topsatenDataType_t dt = tensorplay::gcu::dtype_from_code(dtype_code);
    if (tensorplay::gcu::vendor::direct_launches_enabled() && dt != TOPSATEN_DATA_NONE) {
        int64_t os[2], ost[2], is[2], ist[2];
        topsatenTensor out_t = tensorplay::gcu::make_raw_2d(out, N, H, dt, os, ost);
        topsatenTensor in_t = tensorplay::gcu::make_raw_2d(const_cast<void*>(input), N, 2 * H, dt, is, ist);
        topsStream_t st = tensorplay::gcu::vendor::stream();
        if (tensorplay::gcu::vendor::ok(topsfi::topsfiSiluAndMul(out_t, in_t, st)) ||
            tensorplay::gcu::vendor::ok(topsvllm::topsvllmSiluAndMul(out_t, in_t, st))) {
            note_device_launch();
            return 0;
        }
        return -1;
    }
#endif
    switch (dtype_code) {
        case 0:
            host_fused_swiglu(static_cast<float*>(out), static_cast<const float*>(input), N, H);
            break;
        case 2:
            host_fused_swiglu(static_cast<tensorplay::Half*>(out),
                              static_cast<const tensorplay::Half*>(input), N, H);
            break;
        case 3:
            host_fused_swiglu(static_cast<tensorplay::BFloat16*>(out),
                              static_cast<const tensorplay::BFloat16*>(input), N, H);
            break;
        default:
            return -1;
    }
    note_device_launch();
    return 0;
}

// x_inout: [B, S, H, D] contiguous; cos_ptr/sin_ptr: [S, rot_dim / 2] contiguous.
int tp_gcu_fused_rope(void* x_inout, const void* cos_ptr, const void* sin_ptr,
                      int64_t B, int64_t S, int64_t H, int64_t D, int64_t rot_dim,
                      int dtype_code, int interleaved) {
    if (B <= 0 || S <= 0 || H <= 0 || D <= 0 || rot_dim <= 0) return 0;
#if !defined(TP_GCU_SIMULATION)
    const topsatenDataType_t dt = tensorplay::gcu::dtype_from_code(dtype_code);
    if (tensorplay::gcu::vendor::direct_launches_enabled() && dt != TOPSATEN_DATA_NONE) {
        int64_t xs[4] = {B, S, H, D};
        int64_t xst[4] = {S * H * D, H * D, D, 1};
        int64_t cs[2] = {S, rot_dim / 2};
        int64_t cst[2] = {rot_dim / 2, 1};
        topsatenTensor x_t(topsatenSize_t(xs, 4), topsatenSize_t(xst, 4), dt, x_inout);
        topsatenTensor cos_t(topsatenSize_t(cs, 2), topsatenSize_t(cst, 2), dt, const_cast<void*>(cos_ptr));
        topsatenTensor sin_t(topsatenSize_t(cs, 2), topsatenSize_t(cst, 2), dt, const_cast<void*>(sin_ptr));
        const bool is_neox = (interleaved == 0);
        if (tensorplay::gcu::vendor::ok(
                topsvllm::topsvllmApplyRotaryEmb(x_t, cos_t, sin_t, static_cast<int>(D),
                                                 is_neox, tensorplay::gcu::vendor::stream()))) {
            note_device_launch();
            return 0;
        }
        return -1;
    }
#endif
    switch (dtype_code) {
        case 0:
            host_fused_rope(static_cast<float*>(x_inout), static_cast<const float*>(cos_ptr),
                            static_cast<const float*>(sin_ptr), B, S, H, D, rot_dim, interleaved != 0);
            break;
        case 2:
            host_fused_rope(static_cast<tensorplay::Half*>(x_inout),
                            static_cast<const tensorplay::Half*>(cos_ptr),
                            static_cast<const tensorplay::Half*>(sin_ptr),
                            B, S, H, D, rot_dim, interleaved != 0);
            break;
        case 3:
            host_fused_rope(static_cast<tensorplay::BFloat16*>(x_inout),
                            static_cast<const tensorplay::BFloat16*>(cos_ptr),
                            static_cast<const tensorplay::BFloat16*>(sin_ptr),
                            B, S, H, D, rot_dim, interleaved != 0);
            break;
        default:
            return -1;
    }
    note_device_launch();
    return 0;
}

int tp_gcu_fp8_quantize(void* out, void* scale_out, const void* input, const void* scale_in,
                        int64_t numel, int in_dtype_code, int out_fp8_code) {
    if (numel <= 0) return 0;
#if !defined(TP_GCU_SIMULATION)
    const topsatenDataType_t in_dt = tensorplay::gcu::dtype_from_code(in_dtype_code);
    const topsatenDataType_t out_dt = tensorplay::gcu::dtype_from_code(out_fp8_code);
    if (!tensorplay::gcu::vendor::is_gcu300() &&
        tensorplay::gcu::vendor::direct_launches_enabled() &&
        in_dt != TOPSATEN_DATA_NONE && out_dt != TOPSATEN_DATA_NONE) {
        int64_t s1[1], st1[1], scs[1], scst[1];
        topsatenTensor out_t = tensorplay::gcu::make_raw_1d(out, numel, out_dt, s1, st1);
        topsatenTensor in_t = tensorplay::gcu::make_raw_1d(const_cast<void*>(input), numel, in_dt, s1, st1);
        topsatenTensor so_t = tensorplay::gcu::make_raw_1d(scale_out, 1, TOPSATEN_DATA_FP32, scs, scst);
        topsatenTensor si_t = tensorplay::gcu::make_raw_1d(const_cast<void*>(scale_in), 1, TOPSATEN_DATA_FP32, scs, scst);
        if (tensorplay::gcu::vendor::ok(
                topste::topsteFP8Quantize(out_t, so_t, in_t, si_t, tensorplay::gcu::vendor::stream()))) {
            note_device_launch();
            return 0;
        }
    }
#endif
    const size_t in_elem = (in_dtype_code == 0) ? sizeof(float) :
                           (in_dtype_code == 1) ? sizeof(double) : 2;
    std::vector<uint8_t> h_in(static_cast<size_t>(numel) * in_elem);
    std::vector<uint8_t> h_out(static_cast<size_t>(numel));
    float sc = 1.0f;
    const int dev = gcu_sdk::current_device();
    gcu_sdk::Stream cur_stream = gcu_sdk::current_stream(dev);
    auto d2h = [&](void* dst, const void* src, size_t nbytes) {
        if (cur_stream != nullptr) {
            gcu_sdk::copy_async(dst, src, nbytes, gcu_sdk::CopyKind::DeviceToHost, cur_stream);
            gcu_sdk::sync_stream(cur_stream, dev);
        } else {
            gcu_sdk::copy(dst, src, nbytes, gcu_sdk::CopyKind::DeviceToHost);
        }
    };
    auto h2d = [&](void* dst, const void* src, size_t nbytes) {
        if (cur_stream != nullptr) {
            gcu_sdk::copy_async(dst, src, nbytes, gcu_sdk::CopyKind::HostToDevice, cur_stream);
            gcu_sdk::sync_stream(cur_stream, dev);
        } else {
            gcu_sdk::copy(dst, src, nbytes, gcu_sdk::CopyKind::HostToDevice);
        }
    };
    d2h(h_in.data(), input, h_in.size());
    if (scale_in != nullptr) {
        d2h(&sc, scale_in, sizeof(float));
    }
    float amax = 0.0f;
    auto read_val = [&](int64_t i) -> float {
        if (in_dtype_code == 0) return reinterpret_cast<const float*>(h_in.data())[i];
        if (in_dtype_code == 1) return static_cast<float>(reinterpret_cast<const double*>(h_in.data())[i]);
        if (in_dtype_code == 2) return static_cast<float>(reinterpret_cast<const tensorplay::Half*>(h_in.data())[i]);
        if (in_dtype_code == 3) return static_cast<float>(reinterpret_cast<const tensorplay::BFloat16*>(h_in.data())[i]);
        return 0.0f;
    };
    for (int64_t i = 0; i < numel; ++i) {
        const float v = read_val(i);
        amax = std::max(amax, std::fabs(v));
        const float q = v * sc;
        if (out_fp8_code == 4) {
            reinterpret_cast<tensorplay::Float8_e4m3fn*>(h_out.data())[i] = tensorplay::Float8_e4m3fn(q);
        } else {
            reinterpret_cast<tensorplay::Float8_e5m2*>(h_out.data())[i] = tensorplay::Float8_e5m2(q);
        }
    }
    h2d(out, h_out.data(), h_out.size());
    if (scale_out != nullptr) {
        h2d(scale_out, &amax, sizeof(float));
    }
    note_device_launch();
    return 0;
}

int tp_gcu_fp8_dequantize(void* out, const void* input, const void* scale_in,
                          int64_t numel, int in_fp8_code, int out_dtype_code) {
    if (numel <= 0) return 0;
#if !defined(TP_GCU_SIMULATION)
    const topsatenDataType_t in_dt = tensorplay::gcu::dtype_from_code(in_fp8_code);
    const topsatenDataType_t out_dt = tensorplay::gcu::dtype_from_code(out_dtype_code);
    if (!tensorplay::gcu::vendor::is_gcu300() &&
        tensorplay::gcu::vendor::direct_launches_enabled() &&
        in_dt != TOPSATEN_DATA_NONE && out_dt != TOPSATEN_DATA_NONE) {
        int64_t s1[1], st1[1], scs[1], scst[1];
        topsatenTensor out_t = tensorplay::gcu::make_raw_1d(out, numel, out_dt, s1, st1);
        topsatenTensor in_t = tensorplay::gcu::make_raw_1d(const_cast<void*>(input), numel, in_dt, s1, st1);
        topsatenTensor si_t = tensorplay::gcu::make_raw_1d(const_cast<void*>(scale_in), 1, TOPSATEN_DATA_FP32, scs, scst);
        if (tensorplay::gcu::vendor::ok(
                topste::topsteFP8Dequantize(out_t, si_t, in_t, tensorplay::gcu::vendor::stream()))) {
            note_device_launch();
            return 0;
        }
    }
#endif
    const size_t out_elem = (out_dtype_code == 0) ? sizeof(float) :
                            (out_dtype_code == 1) ? sizeof(double) : 2;
    std::vector<uint8_t> h_in(static_cast<size_t>(numel));
    std::vector<uint8_t> h_out(static_cast<size_t>(numel) * out_elem);
    float sc = 1.0f;
    const int dev = gcu_sdk::current_device();
    gcu_sdk::Stream cur_stream = gcu_sdk::current_stream(dev);
    auto d2h = [&](void* dst, const void* src, size_t nbytes) {
        if (cur_stream != nullptr) {
            gcu_sdk::copy_async(dst, src, nbytes, gcu_sdk::CopyKind::DeviceToHost, cur_stream);
            gcu_sdk::sync_stream(cur_stream, dev);
        } else {
            gcu_sdk::copy(dst, src, nbytes, gcu_sdk::CopyKind::DeviceToHost);
        }
    };
    auto h2d = [&](void* dst, const void* src, size_t nbytes) {
        if (cur_stream != nullptr) {
            gcu_sdk::copy_async(dst, src, nbytes, gcu_sdk::CopyKind::HostToDevice, cur_stream);
            gcu_sdk::sync_stream(cur_stream, dev);
        } else {
            gcu_sdk::copy(dst, src, nbytes, gcu_sdk::CopyKind::HostToDevice);
        }
    };
    d2h(h_in.data(), input, h_in.size());
    if (scale_in != nullptr) {
        d2h(&sc, scale_in, sizeof(float));
    }
    for (int64_t i = 0; i < numel; ++i) {
        const float raw = (in_fp8_code == 4)
            ? static_cast<float>(reinterpret_cast<const tensorplay::Float8_e4m3fn*>(h_in.data())[i])
            : static_cast<float>(reinterpret_cast<const tensorplay::Float8_e5m2*>(h_in.data())[i]);
        const float v = raw * sc;
        if (out_dtype_code == 0) reinterpret_cast<float*>(h_out.data())[i] = v;
        else if (out_dtype_code == 1) reinterpret_cast<double*>(h_out.data())[i] = v;
        else if (out_dtype_code == 2) reinterpret_cast<tensorplay::Half*>(h_out.data())[i] = tensorplay::Half(v);
        else if (out_dtype_code == 3) reinterpret_cast<tensorplay::BFloat16*>(h_out.data())[i] = tensorplay::BFloat16(v);
    }
    h2d(out, h_out.data(), h_out.size());
    note_device_launch();
    return 0;
}

} // extern "C"
