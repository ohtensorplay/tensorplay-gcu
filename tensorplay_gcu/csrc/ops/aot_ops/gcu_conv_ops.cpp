// Convolution and im2col/col2im kernels dispatched to the vendor library.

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

std::vector<int64_t> expand_param(const std::vector<int64_t>& param, size_t spatial) {
    if (param.size() == spatial) return param;
    if (param.size() == 1) return std::vector<int64_t>(spatial, param[0]);
    return param;
}

std::optional<std::vector<int64_t>> conv_output_shape(
    const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool transposed,
    const std::vector<int64_t>& output_padding, int64_t groups) {
    if (input.dim() < 3 || weight.dim() != input.dim()) return std::nullopt;
    const size_t spatial = static_cast<size_t>(input.dim() - 2);
    const auto st = expand_param(stride, spatial);
    const auto pd = expand_param(padding, spatial);
    const auto dl = expand_param(dilation, spatial);
    const auto op = expand_param(output_padding, spatial);
    if (st.size() != spatial || pd.size() != spatial || dl.size() != spatial) {
        return std::nullopt;
    }
    if (transposed && op.size() != spatial) return std::nullopt;
    std::vector<int64_t> out(input.dim());
    out[0] = input.sizes()[0];
    out[1] = transposed ? weight.sizes()[1] * groups : weight.sizes()[0];
    for (size_t i = 0; i < spatial; ++i) {
        const int64_t in_dim = input.sizes()[2 + i];
        const int64_t k_dim = weight.sizes()[2 + i];
        if (transposed) {
            out[2 + i] = (in_dim - 1) * st[i] - 2 * pd[i] + dl[i] * (k_dim - 1) + op[i] + 1;
        } else {
            out[2 + i] = (in_dim + 2 * pd[i] - dl[i] * (k_dim - 1) - 1) / st[i] + 1;
        }
        if (out[2 + i] <= 0) return std::nullopt;
    }
    return out;
}

std::optional<Tensor> vendor_convolution(
    const Tensor& input, const Tensor& weight, const std::optional<Tensor>& bias,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool transposed,
    const std::vector<int64_t>& output_padding, int64_t groups) {
    if (!direct_launches_enabled() || !supported(input) || !supported(weight)) {
        return std::nullopt;
    }
    const auto out_shape = conv_output_shape(input, weight, stride, padding, dilation,
                                             transposed, output_padding, groups);
    if (!out_shape.has_value()) return std::nullopt;
    const size_t spatial = static_cast<size_t>(input.dim() - 2);
    auto st = expand_param(stride, spatial);
    auto pd = expand_param(padding, spatial);
    auto dl = expand_param(dilation, spatial);
    auto op = expand_param(output_padding, spatial);
    if (op.empty()) op.assign(spatial, 0);

    Tensor in_c = ensure_dense(input);
    Tensor w_c = ensure_dense(weight);
    std::optional<Tensor> b_c;
    if (bias.has_value() && bias->defined()) b_c = ensure_dense(*bias);
    Tensor out = make_like_device(in_c, *out_shape, in_c.dtype());

    TensorView out_v(out), in_v(in_c), w_v(w_c), b_v(b_c);
    if (ok(topsatenConvolution(out_v, in_v, w_v, b_v, size_of(st), size_of(pd),
                               size_of(dl), transposed, size_of(op), groups, vendor::stream()))) {
        return out;
    }
    return std::nullopt;
}
#endif

Tensor convolution_kernel(
    const Tensor& input, const Tensor& weight, const std::optional<Tensor>& bias,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool transposed,
    const std::vector<int64_t>& output_padding, int64_t groups) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_convolution(input, weight, bias, stride, padding, dilation,
                                      transposed, output_padding, groups)) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"convolution", sig::convolution>(
        input, weight, bias, stride, padding, dilation, transposed, output_padding, groups);
}

Tensor _convolution_kernel(
    const Tensor& input, const Tensor& weight, const std::optional<Tensor>& bias,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool transposed,
    const std::vector<int64_t>& output_padding, int64_t groups,
    bool benchmark, bool deterministic, bool cudnn_enabled, bool allow_tf32) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) && supported(weight)) {
        if (auto out_shape = conv_output_shape(input, weight, stride, padding, dilation,
                                               transposed, output_padding, groups)) {
            const size_t spatial = static_cast<size_t>(input.dim() - 2);
            auto st = expand_param(stride, spatial);
            auto pd = expand_param(padding, spatial);
            auto dl = expand_param(dilation, spatial);
            auto op = expand_param(output_padding, spatial);
            if (op.empty()) op.assign(spatial, 0);
            Tensor in_c = ensure_dense(input);
            Tensor w_c = ensure_dense(weight);
            std::optional<Tensor> b_c;
            if (bias.has_value() && bias->defined()) b_c = ensure_dense(*bias);
            Tensor out = make_like_device(in_c, *out_shape, in_c.dtype());
            TensorView out_v(out), in_v(in_c), w_v(w_c), b_v(b_c);
            if (ok(_topsatenConvolution(out_v, in_v, w_v, b_v, size_of(st), size_of(pd),
                                        size_of(dl), transposed, size_of(op), groups,
                                        benchmark, deterministic, cudnn_enabled, allow_tf32))) {
                return out;
            }
        }
    }
#endif
    return cpu_fallback::kernel<"_convolution", sig::_convolution>(
        input, weight, bias, stride, padding, dilation, transposed, output_padding,
        groups, benchmark, deterministic, cudnn_enabled, allow_tf32);
}

Tensor conv2d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
    std::optional<Tensor> opt_bias;
    if (bias.defined()) opt_bias = bias;
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_convolution(input, weight, opt_bias, stride, padding, dilation,
                                      false, {0, 0}, groups)) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"conv2d", sig::conv2d>(
        input, weight, bias, stride, padding, dilation, groups);
}

std::tuple<Tensor, Tensor, Tensor> convolution_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::optional<std::vector<int64_t>>& bias_sizes,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool transposed,
    const std::vector<int64_t>& output_padding, int64_t groups,
    const std::vector<bool>& output_mask) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(grad_output) && supported(input) &&
        supported(weight) && output_mask.size() == 3) {
        const size_t spatial = static_cast<size_t>(input.dim() - 2);
        auto st = expand_param(stride, spatial);
        auto pd = expand_param(padding, spatial);
        auto dl = expand_param(dilation, spatial);
        auto op = expand_param(output_padding, spatial);
        if (op.empty()) op.assign(spatial, 0);
        std::vector<int64_t> b_sizes = bias_sizes.value_or(
            std::vector<int64_t>{grad_output.sizes()[1]});

        Tensor go_c = ensure_dense(grad_output);
        Tensor in_c = ensure_dense(input);
        Tensor w_c = ensure_dense(weight);
        Tensor grad_in = output_mask[0]
            ? make_like_device(in_c, in_c.sizes().vec(), in_c.dtype()) : Tensor();
        Tensor grad_w = output_mask[1]
            ? make_like_device(w_c, w_c.sizes().vec(), w_c.dtype()) : Tensor();
        Tensor grad_b = output_mask[2]
            ? make_like_device(go_c, b_sizes, go_c.dtype()) : Tensor();

        TensorView gi_v(grad_in), gw_v(grad_w), gb_v(grad_b);
        TensorView go_v(go_c), in_v(in_c), w_v(w_c);
        std::array<bool, 3> mask{output_mask[0], output_mask[1], output_mask[2]};
        auto outs = std::forward_as_tuple(
            static_cast<topsatenTensor&>(gi_v),
            static_cast<topsatenTensor&>(gw_v),
            static_cast<topsatenTensor&>(gb_v));
        if (ok(topsatenConvolutionBackward(outs, go_v, in_v, w_v, size_of(b_sizes),
                                           size_of(st), size_of(pd), size_of(dl),
                                           transposed, size_of(op), groups, mask, vendor::stream()))) {
            return std::make_tuple(grad_in, grad_w, grad_b);
        }
    }
#endif
    return cpu_fallback::kernel<"convolution_backward", sig::convolution_backward>(
        grad_output, input, weight, bias_sizes, stride, padding, dilation,
        transposed, output_padding, groups, output_mask);
}

Tensor im2col_kernel(const Tensor& self, const std::vector<int64_t>& kernel_size,
                     const std::vector<int64_t>& dilation,
                     const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& stride) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) &&
        (self.dim() == 3 || self.dim() == 4) &&
        kernel_size.size() == 2 && dilation.size() == 2 &&
        padding.size() == 2 && stride.size() == 2) {
        const bool batched = self.dim() == 4;
        const int64_t c = batched ? self.sizes()[1] : self.sizes()[0];
        const int64_t h = batched ? self.sizes()[2] : self.sizes()[1];
        const int64_t w = batched ? self.sizes()[3] : self.sizes()[2];
        const int64_t oh = (h + 2 * padding[0] - dilation[0] * (kernel_size[0] - 1) - 1) / stride[0] + 1;
        const int64_t ow = (w + 2 * padding[1] - dilation[1] * (kernel_size[1] - 1) - 1) / stride[1] + 1;
        if (oh > 0 && ow > 0) {
            std::vector<int64_t> out_sizes = batched
                ? std::vector<int64_t>{self.sizes()[0], c * kernel_size[0] * kernel_size[1], oh * ow}
                : std::vector<int64_t>{c * kernel_size[0] * kernel_size[1], oh * ow};
            Tensor in_c = ensure_dense(self);
            Tensor out = make_like_device(in_c, out_sizes, in_c.dtype());
            TensorView out_v(out), in_v(in_c);
            if (ok(topsatenIm2col(out_v, in_v, size_of(kernel_size), size_of(dilation),
                                  size_of(padding), size_of(stride), vendor::stream()))) {
                return out;
            }
        }
    }
#endif
    return cpu_fallback::kernel<"im2col", sig::im2col>(
        self, kernel_size, dilation, padding, stride);
}

Tensor col2im_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                     const std::vector<int64_t>& kernel_size,
                     const std::vector<int64_t>& dilation,
                     const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& stride) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) &&
        (self.dim() == 2 || self.dim() == 3) &&
        output_size.size() == 2 && kernel_size.size() == 2 &&
        dilation.size() == 2 && padding.size() == 2 && stride.size() == 2) {
        const bool batched = self.dim() == 3;
        const int64_t cols = batched ? self.sizes()[1] : self.sizes()[0];
        const int64_t k_area = kernel_size[0] * kernel_size[1];
        if (k_area > 0 && cols % k_area == 0) {
            const int64_t c = cols / k_area;
            std::vector<int64_t> out_sizes = batched
                ? std::vector<int64_t>{self.sizes()[0], c, output_size[0], output_size[1]}
                : std::vector<int64_t>{c, output_size[0], output_size[1]};
            Tensor in_c = ensure_dense(self);
            Tensor out = make_like_device(in_c, out_sizes, in_c.dtype());
            TensorView out_v(out), in_v(in_c);
            if (ok(topsatenCol2im(out_v, in_v, size_of(output_size), size_of(kernel_size),
                                  size_of(dilation), size_of(padding), size_of(stride), vendor::stream()))) {
                return out;
            }
        }
    }
#endif
    return cpu_fallback::kernel<"col2im", sig::col2im>(
        self, output_size, kernel_size, dilation, padding, stride);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuConvKernels) {
    m.impl("convolution", static_cast<sig::convolution*>(&convolution_kernel));
    m.impl("_convolution", static_cast<sig::_convolution*>(&_convolution_kernel));
    m.impl("conv2d", static_cast<sig::conv2d*>(&conv2d_kernel));
    m.impl("convolution_backward",
           static_cast<sig::convolution_backward*>(&convolution_backward_kernel));
    m.impl("im2col", static_cast<sig::im2col*>(&im2col_kernel));
    m.impl("col2im", static_cast<sig::col2im*>(&col2im_kernel));
}

} // namespace gcu
} // namespace tensorplay
