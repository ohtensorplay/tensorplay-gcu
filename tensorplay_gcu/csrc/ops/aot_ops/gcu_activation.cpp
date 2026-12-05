// Activation forward, in-place and backward kernels on the vendor library.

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
#endif

Tensor& relu_inplace_kernel(Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.is_contiguous()) {
        TensorView v(self);
        if (ok(topsatenRelu(v, v, vendor::stream()))) return self;
    }
#endif
    Tensor out = self.clone();
    launch_unary(self, out, UnaryOp::Relu);
    copy_device(self, out);
    return self;
}

Tensor& hardswish_inplace_kernel(Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.is_contiguous()) {
        TensorView v(self);
        if (ok(topsatenHardswish(v, v, vendor::stream()))) return self;
    }
#endif
    Tensor out = self.clone();
    launch_unary(self, out, UnaryOp::Hardswish);
    copy_device(self, out);
    return self;
}

Tensor hardtanh_kernel(const Tensor& self, const Scalar& min_val, const Scalar& max_val) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenHardtanh(out_v, in_v, scalar_of(min_val.toDouble(), in_c.dtype()),
                                scalar_of(max_val.toDouble(), in_c.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"hardtanh", sig::hardtanh>(self, min_val, max_val);
}

Tensor& hardtanh_inplace_kernel(Tensor& self, const Scalar& min_val, const Scalar& max_val) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.is_contiguous()) {
        TensorView v(self);
        if (ok(topsatenHardtanh(v, v, scalar_of(min_val.toDouble(), self.dtype()),
                                scalar_of(max_val.toDouble(), self.dtype()), vendor::stream()))) {
            return self;
        }
    }
#endif
    Tensor out = hardtanh_kernel(self, min_val, max_val);
    copy_device(self, out);
    return self;
}

Tensor hardshrink_kernel(const Tensor& self, const Scalar& lambd) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenHardshrink(out_v, in_v, scalar_of(lambd.toDouble(), in_c.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"hardshrink", sig::hardshrink>(self, lambd);
}

Tensor threshold_kernel(const Tensor& self, const Scalar& threshold, const Scalar& value) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenThreshold(out_v, in_v,
                                 scalar_of(threshold.toDouble(), in_c.dtype()),
                                 scalar_of(value.toDouble(), in_c.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"threshold", sig::threshold>(self, threshold, value);
}

Tensor logit_kernel(const Tensor& self, const std::optional<Scalar>& eps) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        topsatenScalar_t eps_s{TOPSATEN_DATA_NONE, {}};
        if (eps.has_value()) eps_s = scalar_of(eps->toDouble(), in_c.dtype());
        if (ok(topsatenLogit(out_v, in_v, eps_s, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"logit", sig::logit>(self, eps);
}

Tensor& logit_inplace_kernel(Tensor& self, const std::optional<Scalar>& eps) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.is_contiguous()) {
        TensorView v(self);
        topsatenScalar_t eps_s{TOPSATEN_DATA_NONE, {}};
        if (eps.has_value()) eps_s = scalar_of(eps->toDouble(), self.dtype());
        if (ok(topsatenLogit(v, v, eps_s, vendor::stream()))) return self;
    }
#endif
    Tensor out = logit_kernel(self, eps);
    copy_device(self, out);
    return self;
}

Tensor glu_kernel(const Tensor& self, int64_t dim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() > 0) {
        int64_t d = dim < 0 ? dim + self.dim() : dim;
        if (d >= 0 && d < self.dim() && (self.sizes()[d] % 2) == 0) {
            std::vector<int64_t> out_sizes = self.sizes().vec();
            out_sizes[d] /= 2;
            Tensor in_c = ensure_dense(self);
            Tensor out = make_like_device(in_c, out_sizes, in_c.dtype());
            TensorView out_v(out), in_v(in_c);
            if (ok(topsatenGlu(out_v, in_v, static_cast<int32_t>(d), vendor::stream()))) return out;
        }
    }
#endif
    return cpu_fallback::kernel<"glu", sig::glu>(self, dim);
}

Tensor prelu_kernel(const Tensor& self, const Tensor& weight) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(weight)) {
        Tensor in_c = ensure_dense(self);
        Tensor w_c = ensure_dense(weight);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c), w_v(w_c);
        if (ok(topsatenPreluKernel(out_v, in_v, w_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"_prelu_kernel", sig::_prelu_kernel>(self, weight);
}

std::tuple<Tensor, Tensor> log_sigmoid_forward_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        Tensor buf = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), buf_v(buf), in_v(in_c);
        auto outs = std::forward_as_tuple(
            static_cast<topsatenTensor&>(out_v),
            static_cast<topsatenTensor&>(buf_v));
        if (ok(topsatenLogSigmoidForward(outs, in_v, vendor::stream()))) {
            return std::make_tuple(out, buf);
        }
    }
#endif
    return cpu_fallback::kernel<"log_sigmoid_forward", sig::log_sigmoid_forward>(self);
}

Tensor gelu_backward_kernel(const Tensor& grad_output, const Tensor& self,
                            const std::string& approximate) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && supported(self)) {
        Tensor go_c = ensure_dense(grad_output);
        Tensor in_c = ensure_dense(self);
        Tensor gi = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView gi_v(gi), go_v(go_c), in_v(in_c);
        if (ok(topsatenGeluBackward(gi_v, go_v, in_v, approximate.c_str(), vendor::stream()))) return gi;
    }
#endif
    return cpu_fallback::kernel<"gelu_backward", sig::gelu_backward>(
        grad_output, self, approximate);
}

Tensor silu_backward_kernel(const Tensor& grad_output, const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && supported(self)) {
        Tensor go_c = ensure_dense(grad_output);
        Tensor in_c = ensure_dense(self);
        Tensor gi = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView gi_v(gi), go_v(go_c), in_v(in_c);
        if (ok(topsatenSiluBackward(gi_v, go_v, in_v, vendor::stream()))) return gi;
    }
#endif
    return cpu_fallback::kernel<"silu_backward", sig::silu_backward>(grad_output, self);
}

Tensor sigmoid_backward_kernel(const Tensor& grad_output, const Tensor& output) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && supported(output)) {
        Tensor go_c = ensure_dense(grad_output);
        Tensor out_c = ensure_dense(output);
        Tensor gi = make_like_device(out_c, out_c.sizes().vec(), out_c.dtype());
        TensorView gi_v(gi), go_v(go_c), out_v(out_c);
        if (ok(topsatenSigmoidBackward(gi_v, go_v, out_v, vendor::stream()))) return gi;
    }
#endif
    return cpu_fallback::kernel<"sigmoid_backward", sig::sigmoid_backward>(
        grad_output, output);
}

Tensor tanh_backward_kernel(const Tensor& grad_output, const Tensor& output) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && supported(output)) {
        Tensor go_c = ensure_dense(grad_output);
        Tensor out_c = ensure_dense(output);
        Tensor gi = make_like_device(out_c, out_c.sizes().vec(), out_c.dtype());
        TensorView gi_v(gi), go_v(go_c), out_v(out_c);
        if (ok(topsatenTanhBackward(gi_v, go_v, out_v, vendor::stream()))) return gi;
    }
#endif
    return cpu_fallback::kernel<"tanh_backward", sig::tanh_backward>(grad_output, output);
}

Tensor elu_backward_kernel(const Tensor& grad_output, const Scalar& alpha,
                           const Scalar& scale, const Scalar& input_scale,
                           bool is_result, const Tensor& self_or_result) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && supported(self_or_result)) {
        Tensor go_c = ensure_dense(grad_output);
        Tensor sr_c = ensure_dense(self_or_result);
        Tensor gi = make_like_device(sr_c, sr_c.sizes().vec(), sr_c.dtype());
        TensorView gi_v(gi), go_v(go_c), sr_v(sr_c);
        if (ok(topsatenEluBackward(gi_v, go_v,
                                   scalar_of(alpha.toDouble(), sr_c.dtype()),
                                   scalar_of(scale.toDouble(), sr_c.dtype()),
                                   scalar_of(input_scale.toDouble(), sr_c.dtype()),
                                   is_result, sr_v, vendor::stream()))) {
            return gi;
        }
    }
#endif
    return cpu_fallback::kernel<"elu_backward", sig::elu_backward>(
        grad_output, alpha, scale, input_scale, is_result, self_or_result);
}

Tensor softmax_backward_kernel(const Tensor& grad_output, const Tensor& output,
                               int64_t dim, DType input_dtype) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && supported(output)) {
        const DType out_dt = resolve_dtype(input_dtype, output.dtype());
        Tensor go_c = ensure_dense(grad_output);
        Tensor out_c = ensure_dense(output);
        Tensor gi = make_like_device(out_c, out_c.sizes().vec(), out_dt);
        TensorView gi_v(gi), go_v(go_c), out_v(out_c);
        if (ok(topsatenSoftmaxBackwardData(gi_v, go_v, out_v, dim, dtype_of(out_dt), vendor::stream()))) {
            return gi;
        }
    }
#endif
    return cpu_fallback::kernel<"_softmax_backward_data", sig::_softmax_backward_data>(
        grad_output, output, dim, input_dtype);
}

Tensor log_softmax_backward_kernel(const Tensor& grad_output, const Tensor& output,
                                   int64_t dim, DType input_dtype) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && supported(output)) {
        const DType out_dt = resolve_dtype(input_dtype, output.dtype());
        Tensor go_c = ensure_dense(grad_output);
        Tensor out_c = ensure_dense(output);
        Tensor gi = make_like_device(out_c, out_c.sizes().vec(), out_dt);
        TensorView gi_v(gi), go_v(go_c), out_v(out_c);
        if (ok(topsatenLogSoftmaxBackwardData(gi_v, go_v, out_v, dim, dtype_of(out_dt), vendor::stream()))) {
            return gi;
        }
    }
#endif
    return cpu_fallback::kernel<"_log_softmax_backward_data",
                                sig::_log_softmax_backward_data>(
        grad_output, output, dim, input_dtype);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuActivationKernels) {
    m.impl("relu_", static_cast<sig::relu_*>(&relu_inplace_kernel));
    m.impl("hardswish_", static_cast<sig::hardswish_*>(&hardswish_inplace_kernel));
    m.impl("hardtanh", static_cast<sig::hardtanh*>(&hardtanh_kernel));
    m.impl("hardtanh_", static_cast<sig::hardtanh_*>(&hardtanh_inplace_kernel));
    m.impl("hardshrink", static_cast<sig::hardshrink*>(&hardshrink_kernel));
    m.impl("threshold", static_cast<sig::threshold*>(&threshold_kernel));
    m.impl("logit", static_cast<sig::logit*>(&logit_kernel));
    m.impl("logit_", static_cast<sig::logit_*>(&logit_inplace_kernel));
    m.impl("glu", static_cast<sig::glu*>(&glu_kernel));
    m.impl("_prelu_kernel", static_cast<sig::_prelu_kernel*>(&prelu_kernel));
    m.impl("log_sigmoid_forward",
           static_cast<sig::log_sigmoid_forward*>(&log_sigmoid_forward_kernel));
    m.impl("gelu_backward", static_cast<sig::gelu_backward*>(&gelu_backward_kernel));
    m.impl("silu_backward", static_cast<sig::silu_backward*>(&silu_backward_kernel));
    m.impl("sigmoid_backward",
           static_cast<sig::sigmoid_backward*>(&sigmoid_backward_kernel));
    m.impl("tanh_backward", static_cast<sig::tanh_backward*>(&tanh_backward_kernel));
    m.impl("elu_backward", static_cast<sig::elu_backward*>(&elu_backward_kernel));
    m.impl("_softmax_backward_data",
           static_cast<sig::_softmax_backward_data*>(&softmax_backward_kernel));
    m.impl("_log_softmax_backward_data",
           static_cast<sig::_log_softmax_backward_data*>(&log_softmax_backward_kernel));
}

} // namespace gcu
} // namespace tensorplay
