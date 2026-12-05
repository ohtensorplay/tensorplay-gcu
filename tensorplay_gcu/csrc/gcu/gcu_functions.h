#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "Device.h"
#include "DType.h"
#include "Exception.h"
#include "Tensor.h"
#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

inline int device_count() { return gcu_sdk::device_count(); }
inline int current_device() { return gcu_sdk::current_device(); }
inline void set_device(int index) { gcu_sdk::set_device(index); }
inline void synchronize(int index = -1) {
    gcu_sdk::synchronize(index < 0 ? current_device() : index);
}

inline int index_of(std::optional<Device> device) {
    return device && device->index() >= 0 ? static_cast<int>(device->index()) : current_device();
}

inline Device placed(int index) {
    return Device(DeviceType::PrivateUse1, index);
}

[[noreturn]] inline void fail(const std::string& message) {
    TP_THROW(RuntimeError, "gcu: ", message);
}

inline void check(bool condition, const std::string& message) {
    if (!condition) fail(message);
}

// Number of elements of a shape.
inline int64_t numel_of(const std::vector<int64_t>& sizes) {
    int64_t count = 1;
    for (int64_t extent : sizes) {
        check(extent >= 0, "negative dimension in a requested shape");
        count *= extent;
    }
    return count;
}

inline Tensor host_tensor(const std::vector<int64_t>& sizes, DType dtype) {
    const size_t bytes = static_cast<size_t>(numel_of(sizes)) * elementSize(dtype);
    return Tensor(Storage(bytes), sizes, dtype);
}

// Move a contiguous tensor's bytes out of device memory, ordered on the active stream.
inline Tensor to_host(const Tensor& src) {
    if (src.device().is_cpu()) return src;
    check(src.is_contiguous(), "device-to-host copy needs a contiguous source");
    Tensor host = host_tensor(src.sizes().vec(), src.dtype());
    const size_t nbytes = static_cast<size_t>(src.numel()) * elementSize(src.dtype());
    if (nbytes != 0) {
        const int dev = src.device().index() >= 0 ? static_cast<int>(src.device().index())
                                                  : current_device();
        gcu_sdk::Stream s = gcu_sdk::current_stream(dev);
        if (s != nullptr) {
            gcu_sdk::copy_async(host.data_ptr(), src.data_ptr(), nbytes,
                                gcu_sdk::CopyKind::DeviceToHost, s);
            gcu_sdk::sync_stream(s, dev);
        } else {
            gcu_sdk::copy(host.data_ptr(), src.data_ptr(), nbytes,
                          gcu_sdk::CopyKind::DeviceToHost);
        }
    }
    return host;
}

// Move a contiguous host tensor's bytes into an allocated device tensor, ordered on the active stream.
inline void from_host(Tensor& dst, const Tensor& host) {
    if (dst.numel() == 0) return;
    check(host.is_contiguous(), "host-to-device copy needs a contiguous source");
    check(dst.is_contiguous(), "host-to-device copy needs a contiguous destination");
    const size_t nbytes = static_cast<size_t>(dst.numel()) * elementSize(dst.dtype());
    const int dev = dst.device().index() >= 0 ? static_cast<int>(dst.device().index())
                                              : current_device();
    gcu_sdk::Stream s = gcu_sdk::current_stream(dev);
    if (s != nullptr) {
        gcu_sdk::copy_async(dst.data_ptr(), host.data_ptr(), nbytes,
                            gcu_sdk::CopyKind::HostToDevice, s);
        gcu_sdk::sync_stream(s, dev);
    } else {
        gcu_sdk::copy(dst.data_ptr(), host.data_ptr(), nbytes,
                      gcu_sdk::CopyKind::HostToDevice);
    }
}

} // namespace gcu
} // namespace tensorplay
