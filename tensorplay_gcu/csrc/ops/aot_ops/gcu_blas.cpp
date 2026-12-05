// Matrix products and linear layers implemented through the device operator library.

#include <optional>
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
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(mat1) && supported(mat2) &&
        mat1.dim() == 2 && mat2.dim() == 2) {
        Tensor out = empty_shape({mat1.sizes()[0], mat2.sizes()[1]}, mat1.dtype());
        Tensor s = ensure_dense(self);
        TensorView out_v(out), self_v(s), lhs_v(mat1), rhs_v(mat2);
        if (ok(topsatenAddmm(out_v, self_v, lhs_v, rhs_v,
                             scalar_of(beta.toDouble(), out.dtype()),
                             scalar_of(alpha.toDouble(), out.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    Tensor product = gemm(mat1, mat2);
    Tensor scaled = empty_shape(self.sizes().vec(), self.dtype());
    launch_affine(self, scaled, beta.toDouble(), 0.0);
    Tensor out = empty_shape(product.sizes().vec(), product.dtype());
    launch_binary(scaled, product, out, BinaryOp::Add, alpha.toDouble());
    return out;
}

Tensor addmv_kernel(const Tensor& self, const Tensor& mat, const Tensor& vec,
                    const Scalar& beta, const Scalar& alpha) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(mat) && supported(vec) &&
        mat.dim() == 2 && vec.dim() == 1) {
        Tensor out = empty_shape({mat.sizes()[0]}, mat.dtype());
        Tensor s = ensure_dense(self);
        Tensor m = ensure_dense(mat);
        Tensor v = ensure_dense(vec);
        TensorView out_v(out), self_v(s), mat_v(m), vec_v(v);
        if (ok(topsatenAddmv(out_v, self_v, mat_v, vec_v,
                             scalar_of(beta.toDouble(), out.dtype()),
                             scalar_of(alpha.toDouble(), out.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"addmv", sig::addmv>(self, mat, vec, beta, alpha);
}

Tensor baddbmm_kernel(const Tensor& self, const Tensor& batch1, const Tensor& batch2,
                      const Scalar& beta, const Scalar& alpha) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(batch1) && supported(batch2) &&
        batch1.dim() == 3 && batch2.dim() == 3) {
        Tensor out = empty_shape({batch1.sizes()[0], batch1.sizes()[1], batch2.sizes()[2]},
                                 batch1.dtype());
        Tensor s = ensure_dense(self);
        TensorView out_v(out), self_v(s), b1_v(batch1), b2_v(batch2);
        if (ok(topsatenBaddbmm(out_v, self_v, b1_v, b2_v,
                               scalar_of(beta.toDouble(), out.dtype()),
                               scalar_of(alpha.toDouble(), out.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"baddbmm", sig::baddbmm>(self, batch1, batch2, beta, alpha);
}

Tensor linear_kernel(const Tensor& input, const Tensor& weight,
                     const std::optional<Tensor>& bias) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) && supported(weight) &&
        weight.dim() == 2 && input.dim() >= 1) {
        std::vector<int64_t> out_sizes = input.sizes().vec();
        out_sizes.back() = weight.sizes()[0];
        Tensor out = empty_shape(out_sizes, input.dtype());
        Tensor in_c = ensure_dense(input);
        Tensor w_c = ensure_dense(weight);
        std::optional<Tensor> b_c;
        if (bias.has_value() && bias->defined()) b_c = ensure_dense(*bias);
        TensorView out_v(out), in_v(in_c), w_v(w_c), b_v(b_c);
        if (ok(topsatenLinear(out_v, in_v, w_v, b_v, vendor::stream()))) return out;
    }
#endif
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
    if (bias.has_value() && bias->defined()) {
        Tensor out = empty_shape(result.sizes().vec(), result.dtype());
        launch_binary(result, *bias, out, BinaryOp::Add, 1.0);
        return out;
    }
    return result;
}

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuBlasKernels) {
    m.impl("mm", static_cast<sig::mm*>(&mm_kernel));
    m.impl("bmm", static_cast<sig::bmm*>(&bmm_kernel));
    m.impl("matmul", static_cast<sig::matmul*>(&matmul_kernel));
    m.impl("addmm", static_cast<sig::addmm*>(&addmm_kernel));
    m.impl("addmv", static_cast<sig::addmv*>(&addmv_kernel));
    m.impl("baddbmm", static_cast<sig::baddbmm*>(&baddbmm_kernel));
    m.impl("linear", static_cast<sig::linear*>(&linear_kernel));
}

} // namespace gcu
} // namespace tensorplay
