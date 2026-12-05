// Allocation, copies, casts and fills: the kernels every other kernel of the
// backend is built on.

#include <optional>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "gcu/gcu_caching_allocator.h"
#include "ops/aot_ops/gcu_ops.h"
#include "gcu/gcu_functions.h"
#include "LocalDispatchKeySet.h"
#include "TensorImpl.h"
#include "tensorplay/ops/KernelSignatures.h"
#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

namespace {

Tensor empty_on(const std::vector<int64_t>& sizes, DType dtype, int index) {
    const size_t bytes = static_cast<size_t>(numel_of(sizes)) * elementSize(dtype);
    const Device placed(DeviceType::PrivateUse1, index);
    Storage storage(bytes, &CachingAllocator::instance(), placed);
    return Tensor(std::move(storage), sizes, dtype);
}

Tensor empty_kernel(const std::vector<int64_t>& sizes, std::optional<DType> dtype,
                    std::optional<Device> device, bool pin_memory) {
    check(!pin_memory, "device tensors cannot be pinned host memory");
    return empty_on(sizes, resolve_dtype(dtype.value_or(ScalarType::Float32),
                                           ScalarType::Float32), index_of(device));
}

Tensor empty_memory_format_kernel(const std::vector<int64_t>& sizes,
                                  std::optional<DType> dtype,
                                  std::optional<int64_t>,
                                  std::optional<Device> device,
                                  std::optional<bool> pin_memory,
                                  std::optional<int64_t>) {
    return empty_kernel(sizes, dtype, device, pin_memory.value_or(false));
}

Tensor copy_out_on(const Tensor& self, int index) {
    return empty_on(self.sizes().vec(), self.dtype(), index);
}

Tensor& copy_kernel(Tensor& self, const Tensor& src, bool non_blocking) {
    if (self.numel() == 0) return self;
    const bool ours_dst = self.device().is_privateuse1();
    const bool ours_src = src.device().is_privateuse1();
    check(ours_dst || ours_src, "copy between two host tensors is not a device copy");
    check(self.sizes().vec() == src.sizes().vec(), "copy_ requires matching shapes");

    const bool same_dtype = self.dtype() == src.dtype();
    const bool both_contig = self.is_contiguous() && src.is_contiguous();
    const size_t nbytes = static_cast<size_t>(self.numel()) * elementSize(self.dtype());

    if (ours_dst && ours_src) {
        const int dst_idx = index_of(self.device());
        const int src_idx = index_of(src.device());
        if (dst_idx == src_idx) {
            if (same_dtype && both_contig) {
                if (self.data_ptr() != src.data_ptr()) {
                    gcu_sdk::copy_async(self.data_ptr(), src.data_ptr(), nbytes,
                                        gcu_sdk::CopyKind::DeviceToDevice, nullptr);
                }
                note_device_launch();
                return self;
            }
            if (same_dtype) {
                launch_strided_copy(self, src);
                return self;
            }
            if (both_contig) {
                launch_cast(src, self);
                return self;
            }
        } else if (same_dtype && both_contig) {
            gcu_sdk::copy_peer(self.data_ptr(), src.data_ptr(), nbytes, dst_idx, src_idx);
            note_device_launch();
            return self;
        }
    } else if (same_dtype && both_contig) {
        if (ours_dst) {
            gcu_sdk::copy(self.data_ptr(), src.data_ptr(), nbytes,
                          gcu_sdk::CopyKind::HostToDevice);
        } else {
            gcu_sdk::copy(self.data_ptr(), src.data_ptr(), nbytes,
                          gcu_sdk::CopyKind::DeviceToHost);
        }
        (void)non_blocking;
        note_device_launch();
        return self;
    }

    Tensor target_view = raw_host_view(self);
    Tensor source_view = raw_host_view(src);
    impl::ExcludeDispatchKeyGuard below(DispatchKeySet::autograd_keys());
    DispatchStub<Tensor&, Tensor&, const Tensor&, bool>::call(
        "copy_", DispatchKey::CPU, target_view, source_view, false);
    flush_raw_view(self, target_view);
    note_device_launch();
    return self;
}

Scalar item_kernel(const Tensor& self) {
    check(self.numel() == 1, "item() needs a one-element tensor");
    return to_host(self).item();
}

Tensor& fill_kernel(Tensor& self, const Scalar& value) {
    launch_fill(self, value.toDouble());
    return self;
}

Tensor& zero_kernel(Tensor& self) {
    launch_fill(self, 0.0);
    return self;
}

Tensor clone_kernel(const Tensor& self, std::optional<int64_t>) {
    Tensor result = empty_on(self.sizes().vec(), self.dtype(), index_of(self.device()));
    copy_kernel(result, self, false);
    return result;
}

Tensor contiguous_kernel(const Tensor& self, int64_t) {
    if (self.is_contiguous()) return self;
    Tensor result = empty_on(self.sizes().vec(), self.dtype(),
                             self.device().is_privateuse1()
                                 ? static_cast<int>(self.device().index()) : current_device());
    copy_kernel(result, self, false);
    return result;
}

Tensor full_like_kernel(const Tensor& self, const Scalar& fill_value, DType dtype,
                        std::optional<Device> device) {
    const int index = device ? index_of(device)
        : (self.device().is_privateuse1() ? static_cast<int>(self.device().index())
                                          : current_device());
    Tensor result = empty_on(self.sizes().vec(), resolve_dtype(dtype, self.dtype()), index);
    launch_fill(result, fill_value.toDouble());
    return result;
}

Tensor zeros_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    return full_like_kernel(self, Scalar(0.0), dtype, device);
}

Tensor ones_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    return full_like_kernel(self, Scalar(1.0), dtype, device);
}

} // namespace

Tensor& copy_device(Tensor& dst, const Tensor& src, bool non_blocking) {
    return copy_kernel(dst, src, non_blocking);
}

namespace sig = tensorplay::kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuCopyKernels) {
    m.impl("empty", static_cast<sig::empty*>(&empty_kernel));
    m.impl("empty.memory_format", static_cast<sig::empty__memory_format*>(&empty_memory_format_kernel));
    m.impl("zeros_like", static_cast<sig::zeros_like*>(&zeros_like_kernel));
    m.impl("ones_like", static_cast<sig::ones_like*>(&ones_like_kernel));
    m.impl("full_like", static_cast<sig::full_like*>(&full_like_kernel));
    m.impl("copy_", static_cast<sig::copy_*>(&copy_kernel));
    m.impl("item", static_cast<sig::item*>(&item_kernel));
    m.impl("_local_scalar_dense", static_cast<sig::_local_scalar_dense*>(&item_kernel));
    m.impl("fill_.Scalar", static_cast<sig::fill___Scalar*>(&fill_kernel));
    m.impl("zero_", static_cast<sig::zero_*>(&zero_kernel));
    m.impl("clone", static_cast<sig::clone*>(&clone_kernel));
    m.impl("contiguous", static_cast<sig::contiguous*>(&contiguous_kernel));
}

} // namespace gcu
} // namespace tensorplay
