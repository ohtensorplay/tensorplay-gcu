// Matrix products implemented through the device operator library.

#include <vector>

#include "gcu/gcu_caching_allocator.h"
#include "ops/aot_ops/gcu_ops.h"
#include "gcu/gcu_functions.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace gcu {

namespace {

Tensor empty_shape(const std::vector<int64_t>& sizes, DType dtype) {
    const int index = current_device();
    const size_t bytes = static_cast<size_t>(numel_of(sizes)) * elementSize(dtype);
    Storage storage(bytes, &CachingAllocator::instance(), Device(DeviceType::PrivateUse1, index));
    return Tensor(std::move(storage), sizes, dtype);
}

Tensor gemm(const Tensor& a, const Tensor& b) {
    check(a.dim() == 2 && b.dim() == 2, "mm needs two-dimensional operands");
    check(a.sizes()[1] == b.sizes()[0], "mm shapes are not compatible");
    Tensor out = empty_shape({a.sizes()[0], b.sizes()[1]}, a.dtype());
    launch_matmul(a, b, out, false, false);
    return out;
}

} // namespace

Tensor mm_kernel(const Tensor& self, const Tensor& mat2) {
    return gemm(self, mat2);
}

Tensor bmm_kernel(const Tensor& self, const Tensor& mat2) {
    check(self.dim() == 3 && mat2.dim() == 3, "bmm needs three-dimensional operands");
    Tensor out = empty_shape({self.sizes()[0], self.sizes()[1], mat2.sizes()[2]}, self.dtype());
    launch_batched_matmul(self, mat2, out);
    return out;
}

Tensor matmul_kernel(const Tensor& self, const Tensor& other) {
    if (self.dim() == 2 && other.dim() == 2) return gemm(self, other);
    if (self.dim() == 3 && other.dim() == 3) return bmm_kernel(self, other);
    if (other.dim() == 1) {
        Tensor rhs = other.reshape({other.numel(), 1});
        return gemm(self, rhs).reshape({self.sizes()[0]});
    }
    if (self.dim() == 1) {
        Tensor lhs = self.reshape({1, self.numel()});
        return gemm(lhs, other).reshape({other.sizes()[1]});
    }
    // Batched broadcast over the leading dimensions.
    std::vector<int64_t> sizes = self.sizes().vec();
    sizes.back() = other.sizes()[other.dim() - 1];
    Tensor out = empty_shape(sizes, self.dtype());
    const int64_t batch = self.numel() / (self.sizes()[self.dim() - 2] * self.sizes()[self.dim() - 1]);
    Tensor lhs = self.reshape({batch, self.sizes()[self.dim() - 2], self.sizes()[self.dim() - 1]});
    Tensor rhs = other.reshape({batch, other.sizes()[other.dim() - 2], other.sizes()[other.dim() - 1]});
    Tensor batched = empty_shape({batch, lhs.sizes()[1], rhs.sizes()[2]}, self.dtype());
    launch_batched_matmul(lhs, rhs, batched);
    copy_device(out, batched.reshape(sizes));
    return out;
}

Tensor addmm_kernel(const Tensor& self, const Tensor& mat1, const Tensor& mat2,
                    const Scalar& beta, const Scalar& alpha) {
    Tensor product = gemm(mat1, mat2);
    Tensor scaled = empty_shape(self.sizes().vec(), self.dtype());
    launch_affine(self, scaled, beta.toDouble(), 0.0);
    Tensor out = empty_shape(product.sizes().vec(), product.dtype());
    launch_binary(scaled, product, out, BinaryOp::Add, alpha.toDouble());
    return out;
}

Tensor linear_kernel(const Tensor& input, const Tensor& weight,
                     const std::optional<Tensor>& bias) {
    Tensor result;
    if (input.dim() == 2) {
        result = gemm(input, weight.t());
    } else {
        std::vector<int64_t> sizes = input.sizes().vec();
        sizes.back() = weight.sizes()[0];
        const int64_t batch = input.numel() / input.sizes().back();
        Tensor lhs = input.reshape({batch, input.sizes().back()});
        Tensor rhs = weight.t();
        Tensor product = gemm(lhs, rhs);
        result = product.reshape(sizes);
    }
    if (bias.has_value()) {
        Tensor out = empty_shape(result.sizes().vec(), result.dtype());
        launch_binary(result, *bias, out, BinaryOp::Add, 1.0);
        return out;
    }
    return result;
}

namespace sig = tensorplay::kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuBlasKernels) {
    m.impl("mm", static_cast<sig::mm*>(&mm_kernel));
    m.impl("bmm", static_cast<sig::bmm*>(&bmm_kernel));
    m.impl("matmul", static_cast<sig::matmul*>(&matmul_kernel));
    m.impl("addmm", static_cast<sig::addmm*>(&addmm_kernel));
    m.impl("linear", static_cast<sig::linear*>(&linear_kernel));
}

} // namespace gcu
} // namespace tensorplay
