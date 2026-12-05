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
    std::vector<int64_t> shape = normalized_shape;
    if (shape.empty()) shape.push_back(input.sizes().back());
    const int64_t last = shape.back();
    const int64_t rows = input.numel() / last;
    Tensor gamma = weight.has_value()
        ? weight.value() : constant_device_tensor(1.0, shape, input.dtype());
    Tensor beta = bias.has_value()
        ? bias.value() : constant_device_tensor(0.0, shape, input.dtype());

    Tensor output = allocated(input.sizes().vec(), input.dtype());
    const DType stat = stat_dtype(input.dtype());
    Tensor mean_out = allocated({rows}, stat);
    Tensor rstd_out = allocated({rows}, stat);
    launch_native_layer_norm(input, gamma, beta, output, mean_out, rstd_out, shape, eps);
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
