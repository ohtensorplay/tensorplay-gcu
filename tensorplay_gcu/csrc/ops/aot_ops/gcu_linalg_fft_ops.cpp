// Linear algebra, RNN cell, anti-aliased/exact upsampling, fused add-relu and
// special mathematical kernels dispatched directly to the vendor library.

#include <algorithm>
#include <optional>
#include <string>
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

topsatenScalar_t opt_scale_c(std::optional<double> val) {
    if (!val.has_value()) return topsatenScalar_t{TOPSATEN_DATA_NONE, {}};
    return scalar_of(*val, ScalarType::Float32);
}
#endif

// Linear algebra
std::tuple<Tensor, Tensor> linalg_qr_kernel(const Tensor& A, const std::string& mode) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(A) && A.dim() >= 2) {
        Tensor a_c = ensure_dense(A);
        const int64_t m = a_c.sizes()[a_c.dim() - 2];
        const int64_t n = a_c.sizes()[a_c.dim() - 1];
        const int64_t k = std::min(m, n);
        std::vector<int64_t> q_sizes = a_c.sizes().vec();
        std::vector<int64_t> r_sizes = a_c.sizes().vec();
        if (mode == "complete") {
            q_sizes[q_sizes.size() - 2] = m;
            q_sizes[q_sizes.size() - 1] = m;
            r_sizes[r_sizes.size() - 2] = m;
            r_sizes[r_sizes.size() - 1] = n;
        } else if (mode == "r") {
            q_sizes = {0};
            r_sizes[r_sizes.size() - 2] = k;
            r_sizes[r_sizes.size() - 1] = n;
        } else {
            q_sizes[q_sizes.size() - 2] = m;
            q_sizes[q_sizes.size() - 1] = k;
            r_sizes[r_sizes.size() - 2] = k;
            r_sizes[r_sizes.size() - 1] = n;
        }
        Tensor Q = make_like_device(a_c, q_sizes, a_c.dtype());
        Tensor R = make_like_device(a_c, r_sizes, a_c.dtype());
        TensorView q_v(Q), r_v(R), a_v(a_c);
        auto outs = std::forward_as_tuple(
            static_cast<topsatenTensor&>(q_v),
            static_cast<topsatenTensor&>(r_v));
        if (ok(topsatenLinalgQr(outs, a_v, mode.c_str(), vendor::stream()))) {
            return std::make_tuple(Q, R);
        }
    }
#endif
    return cpu_fallback::kernel<"linalg_qr", sig::linalg_qr>(A, mode);
}

std::tuple<Tensor, Tensor, Tensor> linalg_lu_factor_ex_kernel(
    const Tensor& A, bool pivot, bool check_errors) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(A) && A.dim() >= 2) {
        Tensor a_c = ensure_dense(A);
        const int64_t m = a_c.sizes()[a_c.dim() - 2];
        const int64_t n = a_c.sizes()[a_c.dim() - 1];
        const int64_t k = std::min(m, n);
        std::vector<int64_t> batch(a_c.sizes().begin(), a_c.sizes().end() - 2);
        std::vector<int64_t> piv_sizes = batch;
        piv_sizes.push_back(k);
        Tensor LU = make_like_device(a_c, a_c.sizes().vec(), a_c.dtype());
        Tensor pivots = make_like_device(a_c, piv_sizes, ScalarType::Int32);
        Tensor info = make_like_device(a_c, batch, ScalarType::Int32);
        TensorView lu_v(LU), piv_v(pivots), info_v(info), a_v(a_c);
        if (ok(topsatenLinalgLuFactorEx(lu_v, piv_v, info_v, a_v, pivot, check_errors, vendor::stream()))) {
            return std::make_tuple(LU, pivots, info);
        }
    }
#endif
    return cpu_fallback::kernel<"linalg_lu_factor_ex", sig::linalg_lu_factor_ex>(
        A, pivot, check_errors);
}

Tensor linalg_lu_solve_kernel(const Tensor& LU, const Tensor& pivots, const Tensor& B,
                              bool left, bool adjoint) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(LU) && supported(pivots) && supported(B)) {
        Tensor lu_c = ensure_dense(LU);
        Tensor piv_c = ensure_dense(pivots);
        Tensor b_c = ensure_dense(B);
        Tensor out = make_like_device(b_c, b_c.sizes().vec(), b_c.dtype());
        TensorView out_v(out), lu_v(lu_c), piv_v(piv_c), b_v(b_c);
        if (ok(topsatenLinalgLuSolve(out_v, lu_v, piv_v, b_v, left, adjoint, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"linalg_lu_solve", sig::linalg_lu_solve>(
        LU, pivots, B, left, adjoint);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_solve_ex_kernel(
    const Tensor& A, const Tensor& B, bool left, bool check_errors) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(A) && supported(B) && A.dim() >= 2) {
        Tensor a_c = ensure_dense(A);
        Tensor b_c = ensure_dense(B);
        const int64_t n = a_c.sizes()[a_c.dim() - 1];
        std::vector<int64_t> batch(a_c.sizes().begin(), a_c.sizes().end() - 2);
        std::vector<int64_t> piv_sizes = batch;
        piv_sizes.push_back(n);
        Tensor out = make_like_device(b_c, b_c.sizes().vec(), b_c.dtype());
        Tensor LU = make_like_device(a_c, a_c.sizes().vec(), a_c.dtype());
        Tensor pivots = make_like_device(a_c, piv_sizes, ScalarType::Int32);
        Tensor info = make_like_device(a_c, batch, ScalarType::Int32);
        TensorView out_v(out), lu_v(LU), piv_v(pivots), info_v(info), a_v(a_c), b_v(b_c);
        if (ok(topsatenLinalgSolveEx_(out_v, lu_v, piv_v, info_v, a_v, b_v,
                                      left, check_errors, vendor::stream()))) {
            return std::make_tuple(out, LU, pivots, info);
        }
    }
#endif
    return cpu_fallback::kernel<"_linalg_solve_ex", sig::_linalg_solve_ex>(
        A, B, left, check_errors);
}

Tensor cholesky_kernel(const Tensor& self, bool upper) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() >= 2) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenCholesky(out_v, in_v, upper, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"cholesky", sig::cholesky>(self, upper);
}

// RNN LSTM cell
std::tuple<Tensor, Tensor> lstm_cell_kernel(
    const Tensor& input, const Tensor& hx, const Tensor& cx,
    const Tensor& w_ih, const Tensor& w_hh,
    const std::optional<Tensor>& b_ih, const std::optional<Tensor>& b_hh) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) && supported(hx) &&
        supported(cx) && supported(w_ih) && supported(w_hh)) {
        Tensor in_c = ensure_dense(input);
        Tensor hx_c = ensure_dense(hx);
        Tensor cx_c = ensure_dense(cx);
        Tensor wih_c = ensure_dense(w_ih);
        Tensor whh_c = ensure_dense(w_hh);
        std::optional<Tensor> bih_c, bhh_c;
        if (b_ih.has_value() && b_ih->defined()) bih_c = ensure_dense(*b_ih);
        if (b_hh.has_value() && b_hh->defined()) bhh_c = ensure_dense(*b_hh);
        Tensor hy = make_like_device(hx_c, hx_c.sizes().vec(), hx_c.dtype());
        Tensor cy = make_like_device(cx_c, cx_c.sizes().vec(), cx_c.dtype());
        TensorView hy_v(hy), cy_v(cy), in_v(in_c), hx_v(hx_c), cx_v(cx_c),
            wih_v(wih_c), whh_v(whh_c), bih_v(bih_c), bhh_v(bhh_c);
        std::vector<topsatenTensor> outs{hy_v.tensor, cy_v.tensor};
        std::vector<topsatenTensor> hidden{hx_v.tensor, cx_v.tensor};
        if (ok(topsatenLstmCell(outs, in_v, hidden, wih_v, whh_v, bih_v, bhh_v, vendor::stream()))) {
            return std::make_tuple(hy, cy);
        }
    }
#endif
    return cpu_fallback::kernel<"lstm_cell", sig::lstm_cell>(
        input, hx, cx, w_ih, w_hh, b_ih, b_hh);
}

// Anti-aliased and exact upsampling
Tensor upsample_bilinear2d_aa_kernel(const Tensor& self,
                                     const std::vector<int64_t>& output_size,
                                     bool align_corners, std::optional<double> scales_h,
                                     std::optional<double> scales_w) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 4 &&
        output_size.size() == 2) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(
            in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0], output_size[1]},
            in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleBilinear2dAa(out_v, in_v, size_of(output_size),
                                            align_corners, opt_scale_c(scales_h),
                                            opt_scale_c(scales_w), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"_upsample_bilinear2d_aa", sig::_upsample_bilinear2d_aa>(
        self, output_size, align_corners, scales_h, scales_w);
}

Tensor upsample_bicubic2d_aa_kernel(const Tensor& self,
                                    const std::vector<int64_t>& output_size,
                                    bool align_corners, std::optional<double> scales_h,
                                    std::optional<double> scales_w) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 4 &&
        output_size.size() == 2) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(
            in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0], output_size[1]},
            in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleBicubic2dAa(out_v, in_v, size_of(output_size),
                                           align_corners, opt_scale_c(scales_h),
                                           opt_scale_c(scales_w), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"_upsample_bicubic2d_aa", sig::_upsample_bicubic2d_aa>(
        self, output_size, align_corners, scales_h, scales_w);
}

Tensor upsample_nearest_exact1d_kernel(const Tensor& self,
                                       const std::vector<int64_t>& output_size,
                                       std::optional<double> scales) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 3 &&
        output_size.size() == 1) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(
            in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0]}, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleNearestExact1d(out_v, in_v, size_of(output_size),
                                              opt_scale_c(scales), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"_upsample_nearest_exact1d", sig::_upsample_nearest_exact1d>(
        self, output_size, scales);
}

Tensor upsample_nearest_exact2d_kernel(const Tensor& self,
                                       const std::vector<int64_t>& output_size,
                                       std::optional<double> scales_h,
                                       std::optional<double> scales_w) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 4 &&
        output_size.size() == 2) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(
            in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0], output_size[1]},
            in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleNearestExact2d(out_v, in_v, size_of(output_size),
                                              opt_scale_c(scales_h), opt_scale_c(scales_w), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"_upsample_nearest_exact2d", sig::_upsample_nearest_exact2d>(
        self, output_size, scales_h, scales_w);
}

Tensor upsample_nearest_exact3d_kernel(const Tensor& self,
                                       const std::vector<int64_t>& output_size,
                                       std::optional<double> scales_d,
                                       std::optional<double> scales_h,
                                       std::optional<double> scales_w) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 5 &&
        output_size.size() == 3) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(
            in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0], output_size[1], output_size[2]},
            in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleNearestExact3d(out_v, in_v, size_of(output_size),
                                              opt_scale_c(scales_d), opt_scale_c(scales_h),
                                              opt_scale_c(scales_w), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"_upsample_nearest_exact3d", sig::_upsample_nearest_exact3d>(
        self, output_size, scales_d, scales_h, scales_w);
}

// Fused add-relu, weight norm, special ops
Tensor add_relu_tensor_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(other)) {
        Tensor a_c = ensure_dense(self);
        Tensor b_c = ensure_dense(other);
        const auto shape = broadcast_sizes(a_c.sizes().vec(), b_c.sizes().vec());
        Tensor out = make_like_device(a_c, shape, a_c.dtype());
        TensorView out_v(out), a_v(a_c), b_v(b_c);
        if (ok(topsatenAddRelu(out_v, a_v, b_v, scalar_of(alpha.toDouble(), out.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"_add_relu.Tensor", sig::_add_relu__Tensor>(
        self, other, alpha);
}

Tensor& add_relu_inplace_tensor_kernel(Tensor& self, const Tensor& other,
                                       const Scalar& alpha) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(other) &&
        self.is_contiguous()) {
        Tensor b_c = ensure_dense(other);
        TensorView a_v(self), b_v(b_c);
        if (ok(topsatenAddRelu(a_v, a_v, b_v, scalar_of(alpha.toDouble(), self.dtype()), vendor::stream()))) {
            return self;
        }
    }
#endif
    return cpu_fallback::kernel<"_add_relu_.Tensor", sig::_add_relu___Tensor>(
        self, other, alpha);
}

Tensor& floor_divide_inplace_tensor_kernel(Tensor& self, const Tensor& other) {
    Tensor out = self.clone();
    launch_binary(self, other, out, BinaryOp::FloorDivide, 1.0);
    copy_device(self, out);
    return self;
}

std::tuple<Tensor, Tensor> weight_norm_interface_kernel(
    const Tensor& v, const Tensor& g, int64_t dim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(v) && supported(g)) {
        Tensor v_c = ensure_dense(v);
        Tensor g_c = ensure_dense(g);
        Tensor w = make_like_device(v_c, v_c.sizes().vec(), v_c.dtype());
        Tensor norm = make_like_device(g_c, g_c.sizes().vec(), g_c.dtype());
        TensorView w_v(w), n_v(norm), v_v(v_c), g_v(g_c);
        if (ok(topsatenWeightNormInterface(w_v, n_v, v_v, g_v, static_cast<int>(dim), vendor::stream()))) {
            return std::make_tuple(w, norm);
        }
    }
#endif
    return cpu_fallback::kernel<"_weight_norm_interface", sig::_weight_norm_interface>(
        v, g, dim);
}

Tensor igammac_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(other)) {
        Tensor a_c = ensure_dense(self);
        Tensor b_c = ensure_dense(other);
        const auto shape = broadcast_sizes(a_c.sizes().vec(), b_c.sizes().vec());
        Tensor out = make_like_device(a_c, shape, a_c.dtype());
        TensorView out_v(out), a_v(a_c), b_v(b_c);
        if (ok(topsatenIgammac(out_v, a_v, b_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"igammac", sig::igammac>(self, other);
}

std::tuple<Tensor, Tensor> frexp_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor mantissa = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        Tensor exponent = make_like_device(in_c, in_c.sizes().vec(), ScalarType::Int32);
        TensorView m_v(mantissa), e_v(exponent), in_v(in_c);
        if (ok(topsatenFrexp(m_v, e_v, in_v, vendor::stream()))) return std::make_tuple(mantissa, exponent);
    }
#endif
    return cpu_fallback::kernel<"frexp.Tensor", sig::frexp__Tensor>(self);
}

Tensor angle_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenAngle(out_v, in_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"angle", sig::angle>(self);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuLinalgSpecialKernels) {
    m.impl("linalg_qr", static_cast<sig::linalg_qr*>(&linalg_qr_kernel));
    m.impl("linalg_lu_factor_ex",
           static_cast<sig::linalg_lu_factor_ex*>(&linalg_lu_factor_ex_kernel));
    m.impl("linalg_lu_solve", static_cast<sig::linalg_lu_solve*>(&linalg_lu_solve_kernel));
    m.impl("_linalg_solve_ex", static_cast<sig::_linalg_solve_ex*>(&linalg_solve_ex_kernel));
    m.impl("cholesky", static_cast<sig::cholesky*>(&cholesky_kernel));
    m.impl("lstm_cell", static_cast<sig::lstm_cell*>(&lstm_cell_kernel));
    m.impl("_upsample_bilinear2d_aa",
           static_cast<sig::_upsample_bilinear2d_aa*>(&upsample_bilinear2d_aa_kernel));
    m.impl("_upsample_bicubic2d_aa",
           static_cast<sig::_upsample_bicubic2d_aa*>(&upsample_bicubic2d_aa_kernel));
    m.impl("_upsample_nearest_exact1d",
           static_cast<sig::_upsample_nearest_exact1d*>(&upsample_nearest_exact1d_kernel));
    m.impl("_upsample_nearest_exact2d",
           static_cast<sig::_upsample_nearest_exact2d*>(&upsample_nearest_exact2d_kernel));
    m.impl("_upsample_nearest_exact3d",
           static_cast<sig::_upsample_nearest_exact3d*>(&upsample_nearest_exact3d_kernel));
    m.impl("_add_relu.Tensor", static_cast<sig::_add_relu__Tensor*>(&add_relu_tensor_kernel));
    m.impl("_add_relu_.Tensor",
           static_cast<sig::_add_relu___Tensor*>(&add_relu_inplace_tensor_kernel));
    m.impl("floor_divide_.Tensor",
           static_cast<sig::floor_divide___Tensor*>(&floor_divide_inplace_tensor_kernel));
    m.impl("_weight_norm_interface",
           static_cast<sig::_weight_norm_interface*>(&weight_norm_interface_kernel));
    m.impl("igammac", static_cast<sig::igammac*>(&igammac_kernel));
    m.impl("frexp", static_cast<sig::frexp*>(&frexp_kernel));
    m.impl("frexp.Tensor", static_cast<sig::frexp__Tensor*>(&frexp_kernel));
    m.impl("angle", static_cast<sig::angle*>(&angle_kernel));
}

} // namespace gcu
} // namespace tensorplay
