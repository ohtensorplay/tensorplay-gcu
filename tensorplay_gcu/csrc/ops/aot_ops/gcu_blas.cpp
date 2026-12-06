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
    if (self.dim() == 3 && other.dim() == 3 && self.sizes()[0] == other.sizes()[0]) {
        return bmm_kernel(self, other);
    }
    if (other.dim() == 1) {
        const int64_t K = other.numel();
        Tensor rhs = other.reshape({K, 1});
        if (self.dim() == 1) {
            Tensor lhs = self.reshape({1, K});
            return gemm(lhs, rhs).reshape({});
        }
        std::vector<int64_t> out_sizes(self.sizes().begin(), self.sizes().end() - 1);
        const int64_t rows = self.numel() / K;
        return gemm(self.reshape({rows, K}), rhs).reshape(out_sizes);
    }
    if (self.dim() == 1) {
        const int64_t K = self.numel();
        Tensor lhs = self.reshape({1, K});
        if (other.dim() == 2) {
            return gemm(lhs, other).reshape({other.sizes()[1]});
        }
        const auto o_sizes = other.sizes();
        const int64_t k_dim = o_sizes[other.dim() - 2];
        const int64_t n_dim = o_sizes[other.dim() - 1];
        std::vector<int64_t> rhs_sizes = {1};
        rhs_sizes.insert(rhs_sizes.end(), o_sizes.begin(), o_sizes.end() - 2);
        std::vector<int64_t> out_sizes(o_sizes.begin(), o_sizes.end() - 2);
        out_sizes.push_back(n_dim);
        const int64_t batch = other.numel() / (k_dim * n_dim);
        Tensor rhs = other.reshape({batch, k_dim, n_dim});
        Tensor b_lhs = lhs.reshape({1, 1, K}).expand({batch, 1, K}).contiguous();
        Tensor out_b = empty_shape({batch, 1, n_dim}, self.dtype());
        launch_batched_matmul(b_lhs, rhs, out_b);
        return out_b.reshape(out_sizes);
    }
    if (self.dim() > 2 && other.dim() == 2) {
        const int64_t K = self.sizes()[self.dim() - 1];
        const int64_t N = other.sizes()[1];
        check(K == other.sizes()[0], "matmul shapes are not compatible");
        std::vector<int64_t> out_sizes = self.sizes().vec();
        out_sizes.back() = N;
        const int64_t rows = self.numel() / K;
        return gemm(self.reshape({rows, K}), other).reshape(out_sizes);
    }

    const int64_t s_rank = self.dim();
    const int64_t o_rank = other.dim();
    const int64_t m_dim = self.sizes()[s_rank - 2];
    const int64_t k_dim = self.sizes()[s_rank - 1];
    const int64_t n_dim = other.sizes()[o_rank - 1];
    check(k_dim == other.sizes()[o_rank - 2], "matmul shapes are not compatible");

    const int64_t sb_rank = s_rank - 2;
    const int64_t ob_rank = o_rank - 2;
    const int64_t b_rank = std::max(sb_rank, ob_rank);
    std::vector<int64_t> batch_dims(static_cast<size_t>(b_rank), 1);
    for (int64_t i = 0; i < b_rank; ++i) {
        const int64_t sd = (i >= b_rank - sb_rank) ? self.sizes()[i - (b_rank - sb_rank)] : 1;
        const int64_t od = (i >= b_rank - ob_rank) ? other.sizes()[i - (b_rank - ob_rank)] : 1;
        check(sd == od || sd == 1 || od == 1, "matmul batch dimensions cannot be broadcast");
        batch_dims[static_cast<size_t>(i)] = std::max(sd, od);
    }
    int64_t batch = 1;
    for (int64_t d : batch_dims) batch *= d;

    std::vector<int64_t> lhs_target = batch_dims;
    lhs_target.push_back(m_dim);
    lhs_target.push_back(k_dim);
    std::vector<int64_t> rhs_target = batch_dims;
    rhs_target.push_back(k_dim);
    rhs_target.push_back(n_dim);
    std::vector<int64_t> out_sizes = batch_dims;
    out_sizes.push_back(m_dim);
    out_sizes.push_back(n_dim);

    Tensor lhs = self.expand(lhs_target).contiguous().reshape({batch, m_dim, k_dim});
    Tensor rhs = other.expand(rhs_target).contiguous().reshape({batch, k_dim, n_dim});
    Tensor batched = empty_shape({batch, m_dim, n_dim}, self.dtype());
    launch_batched_matmul(lhs, rhs, batched);
    return batched.reshape(out_sizes);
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
