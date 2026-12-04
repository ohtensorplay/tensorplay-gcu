// Normalization kernels. The layer-normalization path computes output, mean
// and inverse standard deviation in one pass over the input.

#include <tuple>
#include <vector>

#include "gcu/gcu_caching_allocator.h"
#include "ops/aot_ops/gcu_ops.h"
#include "gcu/gcu_functions.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace gcu {

namespace {

Tensor allocated(const std::vector<int64_t>& sizes, DType dtype) {
    const size_t bytes = static_cast<size_t>(numel_of(sizes)) * elementSize(dtype);
    Storage storage(bytes, &CachingAllocator::instance(),
                    Device(DeviceType::PrivateUse1, current_device()));
    return Tensor(std::move(storage), sizes, dtype);
}

Tensor constant_device_tensor(double value, const std::vector<int64_t>& sizes, DType dtype) {
    Tensor host = host_tensor(sizes, dtype);
    store_values(host, std::vector<double>(static_cast<size_t>(numel_of(sizes)), value));
    Tensor result = allocated(sizes, dtype);
    publish(result, host);
    return result;
}

DType stat_dtype(DType dtype) {
    return dtype == ScalarType::Float64 ? dtype : ScalarType::Float32;
}

} // namespace

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_kernel(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias, double eps) {
    check(input.is_contiguous(), "layer normalization needs a contiguous input");
    const int64_t last = normalized_shape.empty() ? input.sizes().back() : normalized_shape.back();
    const int64_t rows = input.numel() / last;
    auto values = values_of(input);
    std::vector<double> means(static_cast<size_t>(rows));
    std::vector<double> rstds(static_cast<size_t>(rows));
    std::vector<double> scale(static_cast<size_t>(last), 1.0);
    std::vector<double> shift(static_cast<size_t>(last), 0.0);
    if (weight.has_value()) scale = values_of(weight.value());
    if (bias.has_value()) shift = values_of(bias.value());

    for (int64_t row = 0; row < rows; ++row) {
        double mean = 0.0;
        for (int64_t i = 0; i < last; ++i) mean += values[static_cast<size_t>(row * last + i)];
        mean /= static_cast<double>(last);
        double variance = 0.0;
        for (int64_t i = 0; i < last; ++i) {
            const double delta = values[static_cast<size_t>(row * last + i)] - mean;
            variance += delta * delta;
        }
        variance /= static_cast<double>(last);
        const double inv = 1.0 / std::sqrt(variance + eps);
        means[static_cast<size_t>(row)] = mean;
        rstds[static_cast<size_t>(row)] = inv;
        for (int64_t i = 0; i < last; ++i) {
            const size_t at = static_cast<size_t>(row * last + i);
            values[at] = (values[at] - mean) * inv * scale[static_cast<size_t>(i)]
                         + shift[static_cast<size_t>(i)];
        }
    }

    Tensor output = allocated(input.sizes().vec(), input.dtype());
    publish(output, host_result(output, input.sizes().vec(), values, input.dtype()));
    Tensor mean_out = constant_device_tensor(0.0, {rows}, stat_dtype(input.dtype()));
    Tensor rstd_out = constant_device_tensor(1.0, {rows}, stat_dtype(input.dtype()));
    {
        Tensor host = host_tensor({rows}, mean_out.dtype());
        store_values(host, means);
        publish(mean_out, host);
    }
    {
        Tensor host = host_tensor({rows}, rstd_out.dtype());
        store_values(host, rstds);
        publish(rstd_out, host);
    }
    note_device_launch();
    return std::make_tuple(output, mean_out, rstd_out);
}

Tensor softmax_kernel(const Tensor& self, int64_t dim, DType dtype) {
    Tensor out = allocated(self.sizes().vec(), resolve_dtype(dtype, self.dtype()));
    launch_softmax(self, out, dim, false);
    return out;
}

Tensor log_softmax_kernel(const Tensor& self, int64_t dim, DType dtype) {
    Tensor out = allocated(self.sizes().vec(), resolve_dtype(dtype, self.dtype()));
    launch_softmax(self, out, dim, true);
    return out;
}

namespace sig = tensorplay::kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuNormKernels) {
    m.impl("native_layer_norm", static_cast<sig::native_layer_norm*>(&native_layer_norm_kernel));
    m.impl("softmax", static_cast<sig::softmax*>(&softmax_kernel));
    m.impl("log_softmax", static_cast<sig::log_softmax*>(&log_softmax_kernel));
}

} // namespace gcu
} // namespace tensorplay
