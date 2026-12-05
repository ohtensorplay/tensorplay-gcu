// Shared helpers for the operator-library launch paths: dtype and descriptor
// translation, scalar construction and a small broadcast-shape calculator.

#pragma once

#if !defined(TP_GCU_SIMULATION)

#include <algorithm>
#include <cstdlib>
#include <vector>

#include <topsaten/topsaten_define.h>
#include <topsaten/topsaten_ops.h>

#include "gcu/gcu_context.h"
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

inline topsatenDataType_t dtype_of(const Tensor& tensor) {
    switch (tensor.dtype()) {
        case ScalarType::Float64: return TOPSATEN_DATA_F64;
        case ScalarType::Float32: return TOPSATEN_DATA_FP32;
        case ScalarType::Float16: return TOPSATEN_DATA_FP16;
        case ScalarType::BFloat16: return TOPSATEN_DATA_BF16;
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

    explicit TensorView(const Tensor& src) {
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

    operator topsatenTensor&() { return tensor; }
    operator const topsatenTensor&() const { return tensor; }
};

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
