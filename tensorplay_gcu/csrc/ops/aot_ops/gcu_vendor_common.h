// Shared helpers for the operator-library launch paths: dtype and descriptor
// translation, scalar construction and a small broadcast-shape calculator.

#pragma once

#if !defined(TP_GCU_SIMULATION)

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <vector>

#include <topsaten/topsaten.h>
#include <topsaten/topsaten_vision.h>

#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_context.h"
#include "gcu/gcu_functions.h"
#include "ops/aot_ops/gcu_ops.h"

namespace tensorplay {
namespace gcu {
namespace vendor {

using namespace topsaten;

// Direct launches run by default. They can be turned off to compare against
// the staged path, or on an accelerator configuration that needs a different
// stream setup.
inline bool direct_launches_enabled() {
    static const bool enabled = []() {
        const char* disabled = std::getenv("TP_GCU_DISABLE_TOPSATEN");
        if (disabled != nullptr && disabled[0] == '1') return false;
        topsatenInit();
        return true;
    }();
    return enabled;
}

inline topsStream_t stream(int device = -1) {
    return gcu_sdk::current_stream(device);
}

inline topsatenDataType_t dtype_of(DType dtype) {
    switch (dtype) {
        case ScalarType::Float64: return TOPSATEN_DATA_F64;
        case ScalarType::Float32: return TOPSATEN_DATA_FP32;
        case ScalarType::Float16: return TOPSATEN_DATA_FP16;
        case ScalarType::BFloat16: return TOPSATEN_DATA_BF16;
        case ScalarType::Float8_e4m3fn: return TOPSATEN_DATA_FP8E4M3;
        case ScalarType::Float8_e5m2: return TOPSATEN_DATA_FP8E5M2;
        case ScalarType::Float8_e8m0fnu: return TOPSATEN_DATA_FP8UE8M0;
        case ScalarType::Int64: return TOPSATEN_DATA_I64;
        case ScalarType::UInt64: return TOPSATEN_DATA_U64;
        case ScalarType::Int32: return TOPSATEN_DATA_I32;
        case ScalarType::UInt32: return TOPSATEN_DATA_U32;
        case ScalarType::Int16: return TOPSATEN_DATA_I16;
        case ScalarType::UInt16: return TOPSATEN_DATA_U16;
        case ScalarType::Int8: return TOPSATEN_DATA_I8;
        case ScalarType::UInt8: return TOPSATEN_DATA_U8;
        case ScalarType::Bool: return TOPSATEN_DATA_PRED;
        default: return TOPSATEN_DATA_NONE;
    }
}

inline topsatenDataType_t dtype_of(const Tensor& tensor) {
    return dtype_of(tensor.dtype());
}

inline bool supported(const Tensor& tensor) { return dtype_of(tensor) != TOPSATEN_DATA_NONE; }

inline topsatenTensor view_of(const Tensor& tensor, std::vector<int64_t>& sizes,
                             std::vector<int64_t>& strides) {
    sizes = tensor.sizes().vec();
    strides = tensor.strides();
    // A rank-zero tensor is described as a single-element vector: the operator
    // library rejects descriptors that carry no dimensions.
    if (sizes.empty()) {
        sizes.push_back(1);
        strides.push_back(1);
    }
    topsatenSize_t shape(sizes.data(), static_cast<int64_t>(sizes.size()));
    topsatenSize_t layout(strides.data(), static_cast<int64_t>(strides.size()));
    return topsatenTensor(shape, layout, dtype_of(tensor), tensor.data_ptr());
}

// Stack-backed descriptor avoiding heap allocations on the common launch path.
struct TensorView {
    static constexpr size_t kInline = 16;
    int64_t sizes_buf[kInline];
    int64_t strides_buf[kInline];
    std::vector<int64_t> sizes_overflow;
    std::vector<int64_t> strides_overflow;
    topsatenTensor tensor;

    TensorView() = default;

    explicit TensorView(const Tensor& src) {
        if (!src.defined()) return;
        const auto sz = src.sizes();
        const auto st = src.strides();
        const size_t rank = sz.size();
        int64_t* s_ptr = sizes_buf;
        int64_t* t_ptr = strides_buf;
        int64_t len = 1;
        if (rank == 0) {
            sizes_buf[0] = 1;
            strides_buf[0] = 1;
        } else if (rank <= kInline) {
            for (size_t i = 0; i < rank; ++i) {
                sizes_buf[i] = sz[i];
                strides_buf[i] = st[i];
            }
            len = static_cast<int64_t>(rank);
        } else {
            sizes_overflow = sz.vec();
            strides_overflow = st;
            s_ptr = sizes_overflow.data();
            t_ptr = strides_overflow.data();
            len = static_cast<int64_t>(rank);
        }
        topsatenSize_t shape(s_ptr, len);
        topsatenSize_t layout(t_ptr, len);
        tensor = topsatenTensor(shape, layout, dtype_of(src), src.data_ptr());
    }

    explicit TensorView(const std::optional<Tensor>& opt)
        : TensorView(opt.has_value() && opt->defined() ? *opt : Tensor()) {}

    operator topsatenTensor&() { return tensor; }
    operator const topsatenTensor&() const { return tensor; }
};

inline topsatenSize_t size_of(const std::vector<int64_t>& vec) {
    return topsatenSize_t(const_cast<int64_t*>(vec.data()),
                          static_cast<int64_t>(vec.size()));
}

inline Tensor make_like_device(const Tensor& like, const std::vector<int64_t>& sizes,
                               DType dtype) {
    const int index = like.device().is_privateuse1()
        ? static_cast<int>(like.device().index()) : current_device();
    const size_t bytes = static_cast<size_t>(numel_of(sizes)) * elementSize(dtype);
    Storage storage(bytes, &CachingAllocator::instance(),
                    Device(DeviceType::PrivateUse1, index));
    return Tensor(std::move(storage), sizes, dtype);
}

inline Tensor ensure_dense(const Tensor& tensor) {
    if (!tensor.defined() || tensor.is_contiguous()) return tensor;
    Tensor dense = make_like_device(tensor, tensor.sizes().vec(), tensor.dtype());
    if (vendor_launch_strided_copy(dense, tensor)) return dense;
    copy_device(dense, tensor);
    return dense;
}

inline Tensor to_int32_index(const Tensor& index) {
    Tensor dense = ensure_dense(index);
    if (dense.dtype() == ScalarType::Int32) return dense;
    Tensor narrowed = make_like_device(dense, dense.sizes().vec(), ScalarType::Int32);
    if (!vendor_launch_cast(dense, narrowed)) launch_cast(dense, narrowed);
    return narrowed;
}

inline Tensor to_int64_index(const Tensor& index) {
    if (index.dtype() == ScalarType::Int64) return index;
    Tensor widened = make_like_device(index, index.sizes().vec(), ScalarType::Int64);
    if (!vendor_launch_cast(index, widened)) launch_cast(index, widened);
    return widened;
}

inline topsatenScalar_t scalar_of(double value, DType dtype) {
    topsatenScalar_t result;
    switch (dtype) {
        case ScalarType::Int8:
        case ScalarType::UInt8:
        case ScalarType::Int16:
        case ScalarType::UInt16:
        case ScalarType::Int32:
        case ScalarType::UInt32:
        case ScalarType::Int64:
        case ScalarType::UInt64:
        case ScalarType::Bool:
            result.dtype = TOPSATEN_DATA_I64;
            result.ival = static_cast<int64_t>(value);
            break;
        default:
            result.dtype = TOPSATEN_DATA_FP32;
            result.fval = value;
            break;
    }
    return result;
}

inline bool ok(topsatenStatus_t status) { return status == TOPSATEN_STATUS_SUCCESS; }

inline bool is_gcu300() {
    static const bool narrow_hw = []() {
        gcu_sdk::DeviceProperties props{};
        return gcu_sdk::device_properties(-1, props) && props.major < 4;
    }();
    return narrow_hw;
}

// The shape a binary operator produces from two operand shapes.
inline std::vector<int64_t> broadcast_sizes(const std::vector<int64_t>& lhs,
                                            const std::vector<int64_t>& rhs) {
    const size_t rank = std::max(lhs.size(), rhs.size());
    std::vector<int64_t> out(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t left = i + lhs.size() >= rank
            ? lhs[i + lhs.size() - rank] : 1;
        const int64_t right = i + rhs.size() >= rank
            ? rhs[i + rhs.size() - rank] : 1;
        out[i] = left == 1 ? right : left;
    }
    return out;
}

} // namespace vendor
} // namespace gcu
} // namespace tensorplay

#endif // TP_GCU_SIMULATION
