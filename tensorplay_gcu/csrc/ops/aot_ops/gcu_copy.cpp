// Allocation, copies, casts and fills: the kernels every other kernel of the
// backend is built on.

#include <optional>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_caching_host_allocator.h"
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

inline bool is_fp8_dtype(DType dt) {
    return dt == ScalarType::Float8_e4m3fn || dt == ScalarType::Float8_e5m2 ||
           dt == ScalarType::Float8_e8m0fnu;
}

inline double read_host_elem(const Tensor& t, int64_t i) {
    switch (t.dtype()) {
        case ScalarType::Float8_e4m3fn:
            return static_cast<double>(static_cast<float>(t.data_ptr<tensorplay::Float8_e4m3fn>()[i]));
        case ScalarType::Float8_e5m2:
            return static_cast<double>(static_cast<float>(t.data_ptr<tensorplay::Float8_e5m2>()[i]));
        case ScalarType::Half:
            return static_cast<double>(static_cast<float>(t.data_ptr<tensorplay::Half>()[i]));
        case ScalarType::BFloat16:
            return static_cast<double>(static_cast<float>(t.data_ptr<tensorplay::BFloat16>()[i]));
        case ScalarType::Float32:
            return static_cast<double>(t.data_ptr<float>()[i]);
        case ScalarType::Float64:
            return t.data_ptr<double>()[i];
        case ScalarType::Int32:
            return static_cast<double>(t.data_ptr<int32_t>()[i]);
        case ScalarType::Int64:
            return static_cast<double>(t.data_ptr<int64_t>()[i]);
        case ScalarType::UInt8:
            return static_cast<double>(t.data_ptr<uint8_t>()[i]);
        case ScalarType::Bool:
            return t.data_ptr<bool>()[i] ? 1.0 : 0.0;
        default:
            check(false, "unsupported source dtype in FP8 conversion");
            return 0.0;
    }
}

inline void write_host_elem(Tensor& t, int64_t i, double v) {
    const float fv = static_cast<float>(v);
    switch (t.dtype()) {
        case ScalarType::Float8_e4m3fn:
            t.data_ptr<tensorplay::Float8_e4m3fn>()[i] = tensorplay::Float8_e4m3fn(fv);
            return;
        case ScalarType::Float8_e5m2:
            t.data_ptr<tensorplay::Float8_e5m2>()[i] = tensorplay::Float8_e5m2(fv);
            return;
        case ScalarType::Half:
            t.data_ptr<tensorplay::Half>()[i] = tensorplay::Half(fv);
            return;
        case ScalarType::BFloat16:
            t.data_ptr<tensorplay::BFloat16>()[i] = tensorplay::BFloat16(fv);
            return;
        case ScalarType::Float32:
            t.data_ptr<float>()[i] = fv;
            return;
        case ScalarType::Float64:
            t.data_ptr<double>()[i] = v;
            return;
        default:
            check(false, "unsupported destination dtype in FP8 conversion");
    }
}

void copy_fp8_host_fallback(Tensor& dst, const Tensor& src) {
    Tensor src_host = raw_host_view(src).contiguous();
    Tensor dst_host = host_tensor(dst.sizes().vec(), dst.dtype());
    const int64_t n = dst_host.numel();
    for (int64_t i = 0; i < n; ++i) {
        write_host_elem(dst_host, i, read_host_elem(src_host, i));
    }
    publish(dst, dst_host);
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
                                        gcu_sdk::CopyKind::DeviceToDevice,
                                        gcu_sdk::current_stream(dst_idx));
                }
                note_device_launch();
                return self;
            }
            if (same_dtype) {
                launch_strided_copy(self, src);
                return self;
            }
            if (both_contig) {
                if (is_fp8_dtype(src.dtype()) || is_fp8_dtype(self.dtype())) {
                    gcu_sdk::DeviceProperties props{};
                    if (!gcu_sdk::device_properties(-1, props) || props.major < 4) {
                        copy_fp8_host_fallback(self, src);
                        note_device_launch();
                        return self;
                    }
                }
                launch_cast(src, self);
                return self;
            }
        } else if (same_dtype && both_contig) {
            gcu_sdk::copy_peer(self.data_ptr(), src.data_ptr(), nbytes, dst_idx, src_idx);
            note_device_launch();
            return self;
        }
    } else if (same_dtype && both_contig) {
        const int dev = ours_dst ? index_of(self.device()) : index_of(src.device());
        gcu_sdk::Stream stream = gcu_sdk::current_stream(dev);
        const void* host_ptr = ours_dst ? src.data_ptr() : self.data_ptr();
        const bool pinned = CachingHostAllocator::instance().is_pinned_ptr(host_ptr);
        const gcu_sdk::CopyKind kind = ours_dst ? gcu_sdk::CopyKind::HostToDevice
                                                : gcu_sdk::CopyKind::DeviceToHost;
        if (non_blocking && pinned) {
            gcu_sdk::copy_async(self.data_ptr(), src.data_ptr(), nbytes, kind, stream);
        } else if (stream != nullptr) {
            gcu_sdk::copy_async(self.data_ptr(), src.data_ptr(), nbytes, kind, stream);
            gcu_sdk::sync_stream(stream, dev);
        } else {
            gcu_sdk::copy(self.data_ptr(), src.data_ptr(), nbytes, kind);
        }
        note_device_launch();
        return self;
    }

    if (!same_dtype && (is_fp8_dtype(src.dtype()) || is_fp8_dtype(self.dtype()))) {
        copy_fp8_host_fallback(self, src);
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

Tensor empty_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    const DType out_dt = resolve_dtype(dtype, self.dtype());
    if (device.has_value() && device->is_cpu()) {
        return host_tensor(self.sizes().vec(), out_dt);
    }
    const int index = device ? index_of(device)
        : (self.device().is_privateuse1() ? static_cast<int>(self.device().index())
                                          : current_device());
    return empty_on(self.sizes().vec(), out_dt, index);
}

Tensor& empty_like_out_kernel(const Tensor& self, DType dtype, std::optional<Device> device,
                              Tensor& out) {
    (void)device;
    const DType out_dt = resolve_dtype(dtype, self.dtype());
    check(out.sizes().vec() == self.sizes().vec() && out.dtype() == out_dt,
          "empty_like.out: output shape or dtype mismatch");
    return out;
}

Tensor zeros_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    return full_like_kernel(self, Scalar(0.0), dtype, device);
}

Tensor ones_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    return full_like_kernel(self, Scalar(1.0), dtype, device);
}

bool is_pinned_cpu_kernel(const Tensor& self, std::optional<Device> device) {
    check(!device.has_value() || device->is_cpu() || device->is_privateuse1(),
          "is_pinned expects a CPU or GCU device");
    if (!self.defined() || !self.device().is_cpu()) return false;
    return self.data_ptr() != nullptr &&
           CachingHostAllocator::instance().is_pinned_ptr(self.data_ptr());
}

Tensor pin_memory_cpu_kernel(const Tensor& self, std::optional<Device> device) {
    check(!device.has_value() || device->is_cpu() || device->is_privateuse1(),
          "pin_memory expects a CPU or GCU device");
    if (!self.defined()) return Tensor();
    check(self.device().is_cpu(), "cannot pin a non-CPU tensor");
    if (is_pinned_cpu_kernel(self, std::nullopt)) return self;
    const auto sizes = self.sizes().vec();
    const size_t nbytes = static_cast<size_t>(numel_of(sizes)) * elementSize(self.dtype());
    Storage storage(nbytes, &CachingHostAllocator::instance(), Device(DeviceType::CPU));
    Tensor result(std::move(storage), sizes, self.dtype());
    if (nbytes != 0) {
        impl::ExcludeDispatchKeyGuard below(DispatchKeySet::autograd_keys());
        DispatchStub<Tensor&, Tensor&, const Tensor&, bool>::call(
            "copy_", DispatchKey::CPU, result, self, false);
    }
    return result;
}

} // namespace

Tensor& copy_device(Tensor& dst, const Tensor& src, bool non_blocking) {
    return copy_kernel(dst, src, non_blocking);
}

namespace sig = tensorplay::kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuCopyKernels) {
    m.impl("empty", static_cast<sig::empty*>(&empty_kernel));
    m.impl("empty.memory_format", static_cast<sig::empty__memory_format*>(&empty_memory_format_kernel));
    m.impl("empty_like", static_cast<sig::empty_like*>(&empty_like_kernel));
    m.impl("empty_like.out", static_cast<sig::empty_like__out*>(&empty_like_out_kernel));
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

TENSORPLAY_LIBRARY_IMPL(CPU, GcuPinnedHostKernels) {
    m.impl("is_pinned", static_cast<sig::is_pinned*>(&is_pinned_cpu_kernel));
    m.impl("pin_memory", static_cast<sig::pin_memory*>(&pin_memory_cpu_kernel));
}

} // namespace gcu
} // namespace tensorplay
