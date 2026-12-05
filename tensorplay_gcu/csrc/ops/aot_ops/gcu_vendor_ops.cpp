// Operator-library launches for the vendor path. The staged host kernels stay
// the fallback for families without a direct call or unsupported shapes.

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
namespace {

using namespace topsaten;

// Direct launches are opt-in: some accelerator configurations need a stream
// setup that the staged kernels do not depend on.
bool direct_launches_enabled() {
    const char* value = std::getenv("TP_GCU_USE_TOPSATEN");
    if (value == nullptr || value[0] != '1') return false;
    static const bool initialized = []() {
        topsatenInit();
        return true;
    }();
    return initialized;
}

bool supported(const Tensor& tensor) {
    switch (tensor.dtype()) {
        case ScalarType::Float32:
        case ScalarType::Float16:
        case ScalarType::BFloat16:
            return true;
        default:
            return false;
    }
}

topsatenDataType_t dtype_of(const Tensor& tensor) {
    switch (tensor.dtype()) {
        case ScalarType::Float64: return TOPSATEN_DATA_F64;
        case ScalarType::Float16: return TOPSATEN_DATA_FP16;
        case ScalarType::BFloat16: return TOPSATEN_DATA_BF16;
        default: return TOPSATEN_DATA_FP32;
    }
}

topsatenTensor view_of(const Tensor& tensor, std::vector<int64_t>& sizes,
                       std::vector<int64_t>& strides) {
    sizes = tensor.sizes().vec();
    strides = tensor.strides();
    topsatenSize_t shape(sizes.data(), static_cast<int64_t>(sizes.size()));
    topsatenSize_t layout(strides.data(), static_cast<int64_t>(strides.size()));
    return topsatenTensor(shape, layout, dtype_of(tensor), tensor.data_ptr());
}

topsatenScalar_t scalar_of(double value) {
    topsatenScalar_t result;
    result.dtype = TOPSATEN_DATA_FP32;
    result.fval = value;
    return result;
}

bool same_shape(const Tensor& lhs, const Tensor& rhs, const Tensor& output) {
    return lhs.sizes().vec() == output.sizes().vec()
           && rhs.sizes().vec() == output.sizes().vec();
}

// Operator-library calls enqueue work on the device stream. The host kernels
// that follow may stage the result back immediately, so wait for completion
// before handing control back to the dispatcher.
void done() {
    gcu_sdk::synchronize(gcu_sdk::current_device());
    done();
}

} // namespace

bool vendor_launch_unary(const Tensor& input, Tensor& output, UnaryOp op, double scalar) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    std::vector<int64_t> in_sizes, in_strides, out_sizes, out_strides;
    topsatenTensor source = view_of(input, in_sizes, in_strides);
    topsatenTensor target = view_of(output, out_sizes, out_strides);
    topsatenStatus_t status = TOPSATEN_STATUS_SUCCESS;
    switch (op) {
        case UnaryOp::Abs: status = topsatenAbs(target, source); break;
        case UnaryOp::Neg: status = topsatenNeg(target, source); break;
        case UnaryOp::Exp: status = topsatenExp(target, source); break;
        case UnaryOp::Log: status = topsatenLog(target, source); break;
        case UnaryOp::Sqrt: status = topsatenSqrt(target, source); break;
        case UnaryOp::Rsqrt: status = topsatenRsqrt(target, source); break;
        case UnaryOp::Sin: status = topsatenSin(target, source); break;
        case UnaryOp::Cos: status = topsatenCos(target, source); break;
        case UnaryOp::Tanh: status = topsatenTanh(target, source); break;
        case UnaryOp::Relu:
            status = topsatenRelu(target, source, static_cast<topsStream_t>(nullptr));
            break;
        case UnaryOp::Sigmoid: status = topsatenSigmoid(target, source); break;
        default: return false;
    }
    if (status != TOPSATEN_STATUS_SUCCESS) return false;
    done();
    return true;
}

bool vendor_launch_pow_scalar(const Tensor&, Tensor&, double) { return false; }

bool vendor_launch_binary(const Tensor& lhs, const Tensor& rhs, Tensor& output,
                          BinaryOp op, double alpha) {
    if (!direct_launches_enabled()) return false;
    if (!supported(lhs) || !supported(rhs) || !supported(output)) return false;
    if (!lhs.is_contiguous() || !rhs.is_contiguous() || !output.is_contiguous()) return false;
    std::vector<int64_t> a_sizes, a_strides, b_sizes, b_strides, o_sizes, o_strides;
    topsatenTensor a = view_of(lhs, a_sizes, a_strides);
    topsatenTensor b = view_of(rhs, b_sizes, b_strides);
    topsatenTensor out = view_of(output, o_sizes, o_strides);
    topsatenStatus_t status = TOPSATEN_STATUS_SUCCESS;
    switch (op) {
        case BinaryOp::Add:
            status = topsatenAdd(out, a, b, scalar_of(alpha));
            break;
        case BinaryOp::Sub:
            if (alpha != 1.0) return false;
            status = topsatenSub(out, a, b, scalar_of(1.0));
            break;
        case BinaryOp::Mul:
            if (alpha != 1.0) return false;
            status = topsatenMul(out, a, b);
            break;
        case BinaryOp::Div:
            if (alpha != 1.0) return false;
            status = topsatenDiv(out, a, b, static_cast<const char*>(nullptr));
            break;
        case BinaryOp::Minimum:
            status = topsatenMinimum(out, a, b);
            break;
        case BinaryOp::Maximum:
            status = topsatenMaximum(out, a, b);
            break;
        default:
            return false;
    }
    if (status != TOPSATEN_STATUS_SUCCESS) return false;
    done();
    return true;
}

bool vendor_launch_affine(const Tensor&, Tensor&, double, double) { return false; }
bool vendor_launch_reduce(const Tensor&, Tensor&, int64_t, ReduceOp, bool) { return false; }
bool vendor_launch_reduce_all(const Tensor&, Tensor&, ReduceOp) { return false; }
bool vendor_launch_softmax(const Tensor&, Tensor&, int64_t, bool) { return false; }
bool vendor_launch_fill(Tensor&, double) { return false; }
bool vendor_launch_strided_copy(Tensor&, const Tensor&) { return false; }
bool vendor_launch_cast(const Tensor&, Tensor&) { return false; }

bool vendor_launch_matmul(const Tensor& a, const Tensor& b, Tensor& out,
                          bool transpose_a, bool transpose_b) {
    if (!direct_launches_enabled()) return false;
    if (!supported(a) || !supported(b) || !supported(out)) return false;
    if (transpose_a || transpose_b) return false;
    if (!a.is_contiguous() || !b.is_contiguous() || !out.is_contiguous()) return false;
    std::vector<int64_t> a_sizes, a_strides, b_sizes, b_strides, o_sizes, o_strides;
    topsatenTensor lhs = view_of(a, a_sizes, a_strides);
    topsatenTensor rhs = view_of(b, b_sizes, b_strides);
    topsatenTensor result = view_of(out, o_sizes, o_strides);
    if (topsatenMatmul(result, lhs, rhs) != TOPSATEN_STATUS_SUCCESS) return false;
    done();
    return true;
}

bool vendor_launch_batched_matmul(const Tensor& a, const Tensor& b, Tensor& out) {
    if (!direct_launches_enabled()) return false;
    if (!supported(a) || !supported(b) || !supported(out)) return false;
    if (!a.is_contiguous() || !b.is_contiguous() || !out.is_contiguous()) return false;
    const auto sizes = a.sizes().vec();
    if (sizes.size() != 3) return false;
    std::vector<int64_t> a_sizes, a_strides, b_sizes, b_strides, o_sizes, o_strides;
    topsatenTensor lhs = view_of(a, a_sizes, a_strides);
    topsatenTensor rhs = view_of(b, b_sizes, b_strides);
    topsatenTensor result = view_of(out, o_sizes, o_strides);
    for (int64_t n = 0; n < sizes[0]; ++n) {
        topsatenTensor lhs_batch(lhs);
        lhs_batch.SetOffset(n * sizes[1] * sizes[2]);
        topsatenTensor rhs_batch(rhs);
        rhs_batch.SetOffset(n * b.sizes()[1] * b.sizes()[2]);
        topsatenTensor out_batch(result);
        out_batch.SetOffset(n * out.sizes()[1] * out.sizes()[2]);
        if (topsatenMatmul(out_batch, lhs_batch, rhs_batch) != TOPSATEN_STATUS_SUCCESS) {
            return false;
        }
    }
    done();
    return true;
}

bool vendor_launch_layer_norm(const Tensor&, const Tensor&, const Tensor&, Tensor&,
                              const std::vector<int64_t>&, double) {
    return false;
}

} // namespace gcu
} // namespace tensorplay

#endif
