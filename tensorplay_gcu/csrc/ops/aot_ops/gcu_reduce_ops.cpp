// Reductions, softmax and their autograd-facing variants.

#include <vector>

#include "gcu/gcu_caching_allocator.h"
#include "ops/aot_ops/gcu_ops.h"
#include "gcu/gcu_functions.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace gcu {

namespace {

Tensor result_on(const Tensor& like, const std::vector<int64_t>& sizes, DType dtype) {
    const int index = like.device().is_privateuse1()
        ? static_cast<int>(like.device().index()) : current_device();
    const size_t bytes = static_cast<size_t>(numel_of(sizes)) * elementSize(dtype);
    Storage storage(bytes, &CachingAllocator::instance(), Device(DeviceType::PrivateUse1, index));
    return Tensor(std::move(storage), sizes, dtype);
}

Tensor reduced(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
               DType dtype, ReduceOp op) {
    if (dim.empty()) {
        Tensor out = result_on(self, {}, dtype);
        launch_reduce_all(self, out, op);
        return out;
    }
    std::vector<int64_t> sizes;
    const auto original = self.sizes().vec();
    for (size_t i = 0; i < original.size(); ++i) {
        bool reduced_axis = false;
        for (int64_t axis : dim) {
            int64_t resolved = axis < 0 ? axis + static_cast<int64_t>(original.size()) : axis;
            if (resolved == static_cast<int64_t>(i)) reduced_axis = true;
        }
        if (!reduced_axis) sizes.push_back(original[i]);
        else if (keepdim) sizes.push_back(1);
    }
    Tensor out = result_on(self, sizes, dtype);
    launch_reduce(self, out, dim[0], op, keepdim);
    return out;
}

Tensor softmax_like(const Tensor& self, int64_t dim, DType dtype, bool log) {
    Tensor out = result_on(self, self.sizes().vec(), dtype);
    launch_softmax(self, out, dim, log);
    return out;
}

} // namespace

Tensor sum_kernel(const Tensor& self, DType dtype) {
    return reduced(self, {}, false, resolve_dtype(dtype, self.dtype()), ReduceOp::Sum);
}

Tensor sum_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                      bool keepdim, DType dtype) {
    return reduced(self, dim, keepdim, resolve_dtype(dtype, self.dtype()), ReduceOp::Sum);
}

Tensor mean_kernel(const Tensor& self, DType dtype) {
    return reduced(self, {}, false, resolve_dtype(dtype, self.dtype()), ReduceOp::Mean);
}

Tensor mean_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                       bool keepdim, DType dtype) {
    return reduced(self, dim, keepdim, resolve_dtype(dtype, self.dtype()), ReduceOp::Mean);
}

Tensor amax_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    return reduced(self, dim, keepdim, self.dtype(), ReduceOp::Max);
}

Tensor amin_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    return reduced(self, dim, keepdim, self.dtype(), ReduceOp::Min);
}

Tensor softmax_kernel(const Tensor& self, int64_t dim, bool) {
    return softmax_like(self, dim, self.dtype(), false);
}

Tensor log_softmax_kernel(const Tensor& self, int64_t dim, bool) {
    return softmax_like(self, dim, self.dtype(), true);
}

namespace sig = tensorplay::kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuReduceKernels) {
    m.impl("sum", static_cast<sig::sum*>(&sum_kernel));
    m.impl("sum.dim_IntList", static_cast<sig::sum__dim_IntList*>(&sum_dim_kernel));
    m.impl("mean", static_cast<sig::mean*>(&mean_kernel));
    m.impl("mean.dim", static_cast<sig::mean__dim*>(&mean_dim_kernel));
    m.impl("amax", static_cast<sig::amax*>(&amax_kernel));
    m.impl("amin", static_cast<sig::amin*>(&amin_kernel));
    m.impl("_softmax", static_cast<sig::_softmax*>(&softmax_kernel));
    m.impl("_log_softmax", static_cast<sig::_log_softmax*>(&log_softmax_kernel));
}

} // namespace gcu
} // namespace tensorplay
