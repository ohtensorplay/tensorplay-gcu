// Operator-library launches for the vendor path. Each family maps onto the
// vendor operator of the same semantic; the staged host kernels stay the
// fallback for shapes or dtypes a family does not cover.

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

// Direct launches run by default. They can be turned off to compare against
// the staged path, or on an accelerator configuration that needs a different
// stream setup.
bool direct_launches_enabled() {
    const char* disabled = std::getenv("TP_GCU_DISABLE_TOPSATEN");
    if (disabled != nullptr && disabled[0] == '1') return false;
    static const bool initialized = []() {
        topsatenInit();
        return true;
    }();
    return initialized;
}

topsatenDataType_t dtype_of(const Tensor& tensor) {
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

bool supported(const Tensor& tensor) { return dtype_of(tensor) != TOPSATEN_DATA_NONE; }

topsatenTensor view_of(const Tensor& tensor, std::vector<int64_t>& sizes,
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

topsatenScalar_t scalar_of(double value, DType dtype) {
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

bool ok(topsatenStatus_t status) { return status == TOPSATEN_STATUS_SUCCESS; }

// On success the operator stays queued on the default stream, which is the
// same stream the copy path and the next launch use, so results stay ordered
// without a per-operator synchronization.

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
        case UnaryOp::Tan: status = topsatenTan(target, source); break;
        case UnaryOp::Tanh: status = topsatenTanh(target, source); break;
        case UnaryOp::Asin: status = topsatenAsin(target, source); break;
        case UnaryOp::Acos: status = topsatenAcos(target, source); break;
        case UnaryOp::Atan: status = topsatenAtan(target, source); break;
        case UnaryOp::Sinh: status = topsatenSinh(target, source); break;
        case UnaryOp::Cosh: status = topsatenCosh(target, source); break;
        case UnaryOp::Log1p: status = topsatenLog1p(target, source); break;
        case UnaryOp::Expm1: status = topsatenExpm1(target, source); break;
        case UnaryOp::Log2: status = topsatenLog2(target, source); break;
        case UnaryOp::Log10: status = topsatenLog10(target, source); break;
        case UnaryOp::Trunc: status = topsatenTrunc(target, source); break;
        case UnaryOp::Mish: status = topsatenMish(target, source); break;
        case UnaryOp::Hardswish: status = topsatenHardswish(target, source); break;
        case UnaryOp::Hardsigmoid: status = topsatenHardsigmoid(target, source); break;
        case UnaryOp::Selu: status = topsatenSelu(target, source); break;
        case UnaryOp::LogSigmoid: status = topsatenLogSigmoid(target, source); break;
        case UnaryOp::LeakyRelu:
            status = topsatenLeakyRelu(target, source, scalar_of(scalar, output.dtype()));
            break;
        case UnaryOp::Elu: {
            const topsatenScalar_t one = scalar_of(1.0, output.dtype());
            status = topsatenElu(target, source, scalar_of(scalar, output.dtype()),
                                 one, one);
            break;
        }
        case UnaryOp::Relu:
            status = topsatenRelu(target, source, static_cast<topsStream_t>(nullptr));
            break;
        case UnaryOp::Sigmoid: status = topsatenSigmoid(target, source); break;
        case UnaryOp::Silu: status = topsatenSilu(target, source); break;
        case UnaryOp::Gelu:
            status = topsatenGelu(target, source, "tanh");
            break;
        default: return false;
    }
    return ok(status);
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
            status = topsatenAdd(out, a, b, scalar_of(alpha, output.dtype()));
            break;
        case BinaryOp::Sub:
            if (alpha != 1.0) return false;
            status = topsatenSub(out, a, b, scalar_of(1.0, output.dtype()));
            break;
        case BinaryOp::Mul:
            if (alpha != 1.0) return false;
            status = topsatenMul(out, a, b);
            break;
        case BinaryOp::Div:
            if (alpha != 1.0) return false;
            status = topsatenDiv(out, a, b, static_cast<const char*>(nullptr));
            break;
        case BinaryOp::Minimum: status = topsatenMinimum(out, a, b); break;
        case BinaryOp::Maximum: status = topsatenMaximum(out, a, b); break;
        default:
            return false;
    }
    return ok(status);
}

bool vendor_launch_affine(const Tensor&, Tensor&, double, double) { return false; }

bool vendor_launch_reduce(const Tensor& input, Tensor& output, int64_t dim,
                          ReduceOp op, bool keepdim) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    if (dim < 0) dim += static_cast<int64_t>(input.dim());
    if (dim < 0 || dim >= static_cast<int64_t>(input.dim())) return false;
    std::vector<int64_t> in_sizes, in_strides, out_sizes, out_strides;
    topsatenTensor source = view_of(input, in_sizes, in_strides);
    topsatenTensor target = view_of(output, out_sizes, out_strides);
    const int32_t axis = static_cast<int32_t>(dim);
    int64_t axis_value = dim;
    topsatenSize_t dims(&axis_value, 1);
    const topsatenDataType_t data_type = dtype_of(output);
    topsatenStatus_t status = TOPSATEN_STATUS_SUCCESS;
    switch (op) {
        case ReduceOp::Sum:
            status = topsatenSum(target, source, dims, keepdim, data_type);
            break;
        case ReduceOp::Mean:
            status = topsatenMean(target, source, axis, keepdim, data_type);
            break;
        case ReduceOp::Max:
            status = topsatenMax(target, source, axis, keepdim);
            break;
        case ReduceOp::Min:
            status = topsatenMin(target, source, axis, keepdim);
            break;
        case ReduceOp::Prod:
            status = topsatenProd(target, source, axis, keepdim, data_type);
            break;
    }
    return ok(status);
}

bool vendor_launch_reduce_all(const Tensor& input, Tensor& output, ReduceOp op) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    std::vector<int64_t> in_sizes, in_strides, out_sizes, out_strides;
    topsatenTensor source = view_of(input, in_sizes, in_strides);
    topsatenTensor target = view_of(output, out_sizes, out_strides);
    const topsatenDataType_t data_type = dtype_of(output);
    topsatenStatus_t status = TOPSATEN_STATUS_SUCCESS;
    switch (op) {
        case ReduceOp::Sum: status = topsatenSum(target, source, data_type); break;
        case ReduceOp::Mean: status = topsatenMean(target, source, data_type); break;
        case ReduceOp::Max: status = topsatenMax(target, source); break;
        case ReduceOp::Min: status = topsatenMin(target, source); break;
        case ReduceOp::Prod: status = topsatenProd(target, source, data_type); break;
    }
    return ok(status);
}

bool vendor_launch_softmax(const Tensor& input, Tensor& output, int64_t dim, bool log) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    if (dim < 0) dim += static_cast<int64_t>(input.dim());
    if (dim < 0 || dim >= static_cast<int64_t>(input.dim())) return false;
    std::vector<int64_t> in_sizes, in_strides, out_sizes, out_strides;
    topsatenTensor source = view_of(input, in_sizes, in_strides);
    topsatenTensor target = view_of(output, out_sizes, out_strides);
    const topsatenStatus_t status = log
        ? topsatenLogSoftmaxForward(target, source, dim)
        : topsatenSoftmaxForward(target, source, dim);
    return ok(status);
}

bool vendor_launch_fill(Tensor& output, double value) {
    if (!direct_launches_enabled()) return false;
    if (!supported(output) || !output.is_contiguous()) return false;
    std::vector<int64_t> sizes, strides;
    topsatenTensor target = view_of(output, sizes, strides);
    return ok(topsatenFill_(target, scalar_of(value, output.dtype())));
}

bool vendor_launch_strided_copy(Tensor& dst, const Tensor& src) {
    if (!direct_launches_enabled()) return false;
    if (!supported(dst) || !supported(src)) return false;
    std::vector<int64_t> d_sizes, d_strides, s_sizes, s_strides;
    topsatenTensor target = view_of(dst, d_sizes, d_strides);
    topsatenTensor source = view_of(src, s_sizes, s_strides);
    return ok(topsatenCopy(target, source, /*non_blocking=*/false));
}

bool vendor_launch_cast(const Tensor& src, Tensor& dst) {
    if (!direct_launches_enabled()) return false;
    if (!supported(dst) || !supported(src)) return false;
    if (!src.is_contiguous() || !dst.is_contiguous()) return false;
    std::vector<int64_t> d_sizes, d_strides, s_sizes, s_strides;
    topsatenTensor target = view_of(dst, d_sizes, d_strides);
    topsatenTensor source = view_of(src, s_sizes, s_strides);
    topsatenDataType_t dtype = dtype_of(dst);
    return ok(topsatenTo(target, source, dtype, /*non_blocking=*/false,
                         /*copy=*/false, TOPSATEN_MEMORY_PRESERVE));
}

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
    if (!ok(topsatenMatmul(result, lhs, rhs))) return false;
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
    return ok(topsatenBmm(result, lhs, rhs));
}

bool vendor_launch_layer_norm(const Tensor& input, const Tensor& weight,
                              const Tensor& bias, Tensor& output,
                              const std::vector<int64_t>& normalized_shape, double eps) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    if (!supported(weight) || !supported(bias)) return false;
    std::vector<int64_t> in_sizes, in_strides, out_sizes, out_strides;
    std::vector<int64_t> w_sizes, w_strides, b_sizes, b_strides;
    topsatenTensor source = view_of(input, in_sizes, in_strides);
    topsatenTensor target = view_of(output, out_sizes, out_strides);
    topsatenTensor gamma = view_of(weight, w_sizes, w_strides);
    topsatenTensor beta = view_of(bias, b_sizes, b_strides);
    std::vector<int64_t> shape = normalized_shape;
    topsatenSize_t norm_shape(shape.data(), static_cast<int64_t>(shape.size()));
    topsatenScalar_t epsilon;
    epsilon.dtype = TOPSATEN_DATA_FP32;
    epsilon.fval = eps;
    return ok(topsatenLayerNorm(target, source, norm_shape, gamma, beta, epsilon));
}

bool vendor_launch_native_layer_norm(const Tensor& input, const Tensor& weight,
                                     const Tensor& bias, Tensor& output,
                                     Tensor& mean, Tensor& rstd,
                                     const std::vector<int64_t>& normalized_shape,
                                     double eps) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output) || !supported(mean) || !supported(rstd)) {
        return false;
    }
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    if (!weight.is_contiguous() || !bias.is_contiguous()) return false;
    std::vector<int64_t> in_sizes, in_strides, out_sizes, out_strides;
    std::vector<int64_t> w_sizes, w_strides, b_sizes, b_strides;
    std::vector<int64_t> m_sizes, m_strides, r_sizes, r_strides;
    topsatenTensor source = view_of(input, in_sizes, in_strides);
    topsatenTensor target = view_of(output, out_sizes, out_strides);
    topsatenTensor gamma = view_of(weight, w_sizes, w_strides);
    topsatenTensor beta = view_of(bias, b_sizes, b_strides);
    topsatenTensor mean_view = view_of(mean, m_sizes, m_strides);
    topsatenTensor rstd_view = view_of(rstd, r_sizes, r_strides);
    std::vector<int64_t> shape = normalized_shape;
    topsatenSize_t norm_shape(shape.data(), static_cast<int64_t>(shape.size()));
    topsatenScalar_t epsilon;
    epsilon.dtype = TOPSATEN_DATA_FP32;
    epsilon.fval = eps;
    return ok(topsatenNativeLayerNorm(target, mean_view, rstd_view, source,
                                      norm_shape, gamma, beta, epsilon));
}

} // namespace gcu
} // namespace tensorplay

#endif
