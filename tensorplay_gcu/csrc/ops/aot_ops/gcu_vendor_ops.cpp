// Operator-library launches for the vendor path. Each family maps onto the
// vendor operator of the same semantic; the staged host kernels stay the
// fallback for shapes or dtypes a family does not cover.

#if !defined(TP_GCU_SIMULATION)

#include <algorithm>
#include <cstdlib>
#include <vector>

#include <topsaten/topsaten_define.h>
#include <topsaten/topsaten_ops.h>

#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_context.h"
#include "gcu/gcu_functions.h"
#include "ops/aot_ops/gcu_ops.h"
#include "ops/aot_ops/gcu_vendor_common.h"

namespace tensorplay {
namespace gcu {
namespace {

using namespace topsaten;
using namespace vendor;

Tensor make_device_tensor(const Tensor& like, DType dtype) {
    const int index = like.device().is_privateuse1()
        ? static_cast<int>(like.device().index()) : current_device();
    const size_t bytes = static_cast<size_t>(like.numel()) * elementSize(dtype);
    Storage storage(bytes, &CachingAllocator::instance(),
                    Device(DeviceType::PrivateUse1, index));
    return Tensor(std::move(storage), like.sizes().vec(), dtype);
}

Tensor ensure_contiguous(const Tensor& tensor) {
    if (tensor.is_contiguous()) return tensor;
    Tensor dense = make_device_tensor(tensor, tensor.dtype());
    if (vendor_launch_strided_copy(dense, tensor)) return dense;
    copy_device(dense, tensor);
    return dense;
}

Tensor cast_device(const Tensor& src, DType dst_dtype) {
    if (src.dtype() == dst_dtype) return src;
    Tensor out = make_device_tensor(src, dst_dtype);
    if (!vendor_launch_cast(src, out)) launch_cast(src, out);
    return out;
}

} // namespace

bool vendor_launch_unary(const Tensor& input, Tensor& output, UnaryOp op, double scalar) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!output.is_contiguous()) return false;
    Tensor in_c = ensure_contiguous(input);
    if (is_gcu300() && in_c.dtype() == ScalarType::Int64 && output.dtype() == ScalarType::Int64) {
        Tensor in32 = cast_device(in_c, ScalarType::Int32);
        Tensor out32 = make_device_tensor(output, ScalarType::Int32);
        if (vendor_launch_unary(in32, out32, op, scalar)) {
            if (vendor_launch_cast(out32, output)) return true;
        }
        return false;
    }
    TensorView source(in_c);
    TensorView target(output);
    topsatenStatus_t status = TOPSATEN_STATUS_SUCCESS;
    switch (op) {
        case UnaryOp::Abs: status = topsatenAbs(target, source, vendor::stream()); break;
        case UnaryOp::Neg: status = topsatenNeg(target, source, vendor::stream()); break;
        case UnaryOp::Exp: status = topsatenExp(target, source, vendor::stream()); break;
        case UnaryOp::Log: status = topsatenLog(target, source, vendor::stream()); break;
        case UnaryOp::Sqrt: status = topsatenSqrt(target, source, vendor::stream()); break;
        case UnaryOp::Rsqrt: status = topsatenRsqrt(target, source, vendor::stream()); break;
        case UnaryOp::Sin: status = topsatenSin(target, source, vendor::stream()); break;
        case UnaryOp::Cos: status = topsatenCos(target, source, vendor::stream()); break;
        case UnaryOp::Tan: status = topsatenTan(target, source, vendor::stream()); break;
        case UnaryOp::Tanh: status = topsatenTanh(target, source, vendor::stream()); break;
        case UnaryOp::Asin: status = topsatenAsin(target, source, vendor::stream()); break;
        case UnaryOp::Acos: status = topsatenAcos(target, source, vendor::stream()); break;
        case UnaryOp::Atan: status = topsatenAtan(target, source, vendor::stream()); break;
        case UnaryOp::Sinh: status = topsatenSinh(target, source, vendor::stream()); break;
        case UnaryOp::Cosh: status = topsatenCosh(target, source, vendor::stream()); break;
        case UnaryOp::Log1p: status = topsatenLog1p(target, source, vendor::stream()); break;
        case UnaryOp::Expm1: status = topsatenExpm1(target, source, vendor::stream()); break;
        case UnaryOp::Log2: status = topsatenLog2(target, source, vendor::stream()); break;
        case UnaryOp::Log10: status = topsatenLog10(target, source, vendor::stream()); break;
        case UnaryOp::Trunc: status = topsatenTrunc(target, source, vendor::stream()); break;
        case UnaryOp::Sign: status = topsatenSign(target, source, vendor::stream()); break;
        case UnaryOp::Erf: status = topsatenErf(target, source, vendor::stream()); break;
        case UnaryOp::Ceil: status = topsatenCeil(target, source, vendor::stream()); break;
        case UnaryOp::Floor: status = topsatenFloor(target, source, vendor::stream()); break;
        case UnaryOp::Round: status = topsatenRound(target, source, vendor::stream()); break;
        case UnaryOp::Reciprocal: status = topsatenReciprocal(target, source, vendor::stream()); break;
        case UnaryOp::Softplus:
            status = topsatenSoftplus(target, source, scalar_of(1.0, input.dtype()),
                                      scalar_of(20.0, input.dtype()), vendor::stream());
            break;
        case UnaryOp::Hardtanh:
            status = topsatenHardtanh(target, source, scalar_of(-1.0, input.dtype()),
                                      scalar_of(1.0, input.dtype()), vendor::stream());
            break;
        case UnaryOp::Mish: status = topsatenMish(target, source, vendor::stream()); break;
        case UnaryOp::Hardswish: status = topsatenHardswish(target, source, vendor::stream()); break;
        case UnaryOp::Hardsigmoid: status = topsatenHardsigmoid(target, source, vendor::stream()); break;
        case UnaryOp::Selu: status = topsatenSelu(target, source, vendor::stream()); break;
        case UnaryOp::LogSigmoid: status = topsatenLogSigmoid(target, source, vendor::stream()); break;
        case UnaryOp::LeakyRelu:
            status = topsatenLeakyRelu(target, source, scalar_of(scalar, output.dtype()), vendor::stream());
            break;
        case UnaryOp::Elu: {
            const topsatenScalar_t one = scalar_of(1.0, output.dtype());
            status = topsatenElu(target, source, scalar_of(scalar, output.dtype()),
                                 one, one, vendor::stream());
            break;
        }
        case UnaryOp::Relu:
            status = topsatenRelu(target, source, vendor::stream());
            break;
        case UnaryOp::Sigmoid: status = topsatenSigmoid(target, source, vendor::stream()); break;
        case UnaryOp::Silu: status = topsatenSilu(target, source, vendor::stream()); break;
        case UnaryOp::Gelu:
            status = topsatenGelu(target, source, "tanh", vendor::stream());
            break;
        default: return false;
    }
    return ok(status);
}

bool vendor_launch_pow_scalar(const Tensor& input, Tensor& output, double exponent) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    TensorView source(input);
    TensorView target(output);
    return ok(topsatenPow(target, source, scalar_of(exponent, output.dtype()), vendor::stream()));
}

bool vendor_launch_binary(const Tensor& lhs, const Tensor& rhs, Tensor& output,
                          BinaryOp op, double alpha) {
    if (!direct_launches_enabled()) return false;
    if (!supported(lhs) || !supported(rhs) || !supported(output)) return false;
    if (!output.is_contiguous()) return false;
    Tensor lhs_c = ensure_contiguous(lhs);
    Tensor rhs_c = ensure_contiguous(rhs);
    // Third-generation hardware executes 32-bit integer arithmetic natively,
    // while 64-bit integer kernels fall back to slow software emulation.
    if (is_gcu300() && lhs_c.dtype() == ScalarType::Int64 &&
        rhs_c.dtype() == ScalarType::Int64 && output.dtype() == ScalarType::Int64) {
        Tensor lhs32 = cast_device(lhs_c, ScalarType::Int32);
        Tensor rhs32 = cast_device(rhs_c, ScalarType::Int32);
        Tensor out32 = make_device_tensor(output, ScalarType::Int32);
        if (vendor_launch_binary(lhs32, rhs32, out32, op, alpha)) {
            if (vendor_launch_cast(out32, output)) return true;
        }
        return false;
    }
    TensorView a(lhs_c);
    TensorView b(rhs_c);
    TensorView out(output);
    topsatenStatus_t status = TOPSATEN_STATUS_SUCCESS;
    switch (op) {
        case BinaryOp::Add:
            status = topsatenAdd(out, a, b, scalar_of(alpha, output.dtype()), vendor::stream());
            break;
        case BinaryOp::Sub:
            if (alpha != 1.0) return false;
            status = topsatenSub(out, a, b, scalar_of(1.0, output.dtype()), vendor::stream());
            break;
        case BinaryOp::Mul:
            if (alpha != 1.0) return false;
            status = topsatenMul(out, a, b, vendor::stream());
            break;
        case BinaryOp::Div:
            if (alpha != 1.0) return false;
            status = topsatenDiv(out, a, b, static_cast<const char*>(nullptr), vendor::stream());
            break;
        case BinaryOp::Pow:
            if (alpha != 1.0) return false;
            status = topsatenPow(out, a, b, vendor::stream());
            break;
        case BinaryOp::Atan2:
            if (alpha != 1.0) return false;
            status = topsatenAtan2(out, a, b, vendor::stream());
            break;
        case BinaryOp::Minimum: status = topsatenMinimum(out, a, b, vendor::stream()); break;
        case BinaryOp::Maximum: status = topsatenMaximum(out, a, b, vendor::stream()); break;
        case BinaryOp::Fmod:
            if (alpha != 1.0) return false;
            status = topsatenFmod(out, a, b, vendor::stream());
            break;
        case BinaryOp::Remainder:
            if (alpha != 1.0) return false;
            status = topsatenRemainder(out, a, b, vendor::stream());
            break;
        case BinaryOp::FloorDivide:
            if (alpha != 1.0) return false;
            status = topsatenFloorDivide(out, a, b, vendor::stream());
            break;
        default:
            return false;
    }
    return ok(status);
}

bool vendor_launch_affine(const Tensor& input, Tensor& output, double scale, double bias) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    TensorView source(input);
    TensorView target(output);
    const DType dt = output.dtype();
    if (scale == 1.0 && bias == 0.0) {
        return ok(topsatenCopy(target, source, false, vendor::stream()));
    }
    if (scale == 1.0) {
        return ok(topsatenAdd(target, source, scalar_of(bias, dt), scalar_of(1.0, dt), vendor::stream()));
    }
    if (bias == 0.0) {
        return ok(topsatenMul(target, source, scalar_of(scale, dt), vendor::stream()));
    }
    if (!ok(topsatenMul(target, source, scalar_of(scale, dt), vendor::stream()))) return false;
    return ok(topsatenAdd(target, target, scalar_of(bias, dt), scalar_of(1.0, dt), vendor::stream()));
}

bool vendor_launch_reduce(const Tensor& input, Tensor& output, int64_t dim,
                          ReduceOp op, bool keepdim) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    if (dim < 0) dim += static_cast<int64_t>(input.dim());
    if (dim < 0 || dim >= static_cast<int64_t>(input.dim())) return false;
    TensorView source(input);
    TensorView target(output);
    const int32_t axis = static_cast<int32_t>(dim);
    int64_t axis_value = dim;
    topsatenSize_t dims(&axis_value, 1);
    const topsatenDataType_t data_type = dtype_of(output);
    topsatenStatus_t status = TOPSATEN_STATUS_SUCCESS;
    switch (op) {
        case ReduceOp::Sum:
            status = topsatenSum(target, source, dims, keepdim, data_type, vendor::stream());
            break;
        case ReduceOp::Mean:
            status = topsatenMean(target, source, axis, keepdim, data_type, vendor::stream());
            break;
        case ReduceOp::Max:
            status = topsatenMax(target, source, axis, keepdim, vendor::stream());
            break;
        case ReduceOp::Min:
            status = topsatenMin(target, source, axis, keepdim, vendor::stream());
            break;
        case ReduceOp::Prod:
            status = topsatenProd(target, source, axis, keepdim, data_type, vendor::stream());
            break;
    }
    return ok(status);
}

bool vendor_launch_reduce_all(const Tensor& input, Tensor& output, ReduceOp op) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    TensorView source(input);
    TensorView target(output);
    const topsatenDataType_t data_type = dtype_of(output);
    topsatenStatus_t status = TOPSATEN_STATUS_SUCCESS;
    switch (op) {
        case ReduceOp::Sum: status = topsatenSum(target, source, data_type, vendor::stream()); break;
        case ReduceOp::Mean: status = topsatenMean(target, source, data_type, vendor::stream()); break;
        case ReduceOp::Max: status = topsatenMax(target, source, vendor::stream()); break;
        case ReduceOp::Min: status = topsatenMin(target, source, vendor::stream()); break;
        case ReduceOp::Prod: status = topsatenProd(target, source, data_type, vendor::stream()); break;
    }
    return ok(status);
}

bool vendor_launch_softmax(const Tensor& input, Tensor& output, int64_t dim, bool log) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    if (dim < 0) dim += static_cast<int64_t>(input.dim());
    if (dim < 0 || dim >= static_cast<int64_t>(input.dim())) return false;
    TensorView source(input);
    TensorView target(output);
    const topsatenStatus_t status = log
        ? topsatenLogSoftmaxForward(target, source, dim, vendor::stream())
        : topsatenSoftmaxForward(target, source, dim, vendor::stream());
    return ok(status);
}

bool vendor_launch_fill(Tensor& output, double value) {
    if (!direct_launches_enabled()) return false;
    if (!supported(output) || !output.is_contiguous()) return false;
    TensorView target(output);
    return ok(topsatenFill_(target, scalar_of(value, output.dtype()), vendor::stream()));
}

bool vendor_launch_strided_copy(Tensor& dst, const Tensor& src) {
    if (!direct_launches_enabled()) return false;
    if (!supported(dst) || !supported(src)) return false;
    TensorView target(dst);
    TensorView source(src);
    return ok(topsatenCopy(target, source, /*non_blocking=*/false, vendor::stream()));
}

bool vendor_launch_cast(const Tensor& src, Tensor& dst) {
    if (!direct_launches_enabled()) return false;
    if (is_gcu300() &&
        (src.dtype() == ScalarType::Float8_e4m3fn ||
         src.dtype() == ScalarType::Float8_e5m2 ||
         src.dtype() == ScalarType::Float8_e8m0fnu ||
         dst.dtype() == ScalarType::Float8_e4m3fn ||
         dst.dtype() == ScalarType::Float8_e5m2 ||
         dst.dtype() == ScalarType::Float8_e8m0fnu)) {
        return false;
    }
    if (!supported(dst) || !supported(src)) return false;
    if (!src.is_contiguous() || !dst.is_contiguous()) return false;
    TensorView target(dst);
    TensorView source(src);
    topsatenDataType_t dtype = dtype_of(dst);
    return ok(topsatenTo(target, source, dtype, /*non_blocking=*/false,
                         /*copy=*/false, TOPSATEN_MEMORY_PRESERVE, vendor::stream()));
}

bool vendor_launch_matmul(const Tensor& a, const Tensor& b, Tensor& out,
                          bool transpose_a, bool transpose_b) {
    if (!direct_launches_enabled()) return false;
    if (!supported(a) || !supported(b) || !supported(out)) return false;
    if (transpose_a || transpose_b) return false;
    if (!out.is_contiguous()) return false;
    TensorView lhs(a);
    TensorView rhs(b);
    TensorView result(out);
    if (ok(topsatenMatmul(result, lhs, rhs, vendor::stream()))) return true;
    Tensor ac = ensure_contiguous(a);
    Tensor bc = ensure_contiguous(b);
    TensorView lhs_c(ac);
    TensorView rhs_c(bc);
    return ok(topsatenMatmul(result, lhs_c, rhs_c, vendor::stream()));
}

bool vendor_launch_batched_matmul(const Tensor& a, const Tensor& b, Tensor& out) {
    if (!direct_launches_enabled()) return false;
    if (!supported(a) || !supported(b) || !supported(out)) return false;
    if (!out.is_contiguous() || a.dim() != 3 || b.dim() != 3) return false;
    TensorView lhs(a);
    TensorView rhs(b);
    TensorView result(out);
    if (ok(topsatenBmm(result, lhs, rhs, vendor::stream()))) return true;
    Tensor ac = ensure_contiguous(a);
    Tensor bc = ensure_contiguous(b);
    TensorView lhs_c(ac);
    TensorView rhs_c(bc);
    return ok(topsatenBmm(result, lhs_c, rhs_c, vendor::stream()));
}

bool vendor_launch_layer_norm(const Tensor& input, const Tensor& weight,
                              const Tensor& bias, Tensor& output,
                              const std::vector<int64_t>& normalized_shape, double eps) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    if (!supported(weight) || !supported(bias)) return false;
    TensorView source(input);
    TensorView target(output);
    TensorView gamma(weight);
    TensorView beta(bias);
    topsatenSize_t norm_shape(const_cast<int64_t*>(normalized_shape.data()),
                              static_cast<int64_t>(normalized_shape.size()));
    topsatenScalar_t epsilon;
    epsilon.dtype = TOPSATEN_DATA_FP32;
    epsilon.fval = eps;
    return ok(topsatenLayerNorm(target, source, norm_shape, gamma, beta, epsilon, vendor::stream()));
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
    TensorView source(input);
    TensorView target(output);
    TensorView gamma(weight);
    TensorView beta(bias);
    TensorView mean_view(mean);
    TensorView rstd_view(rstd);
    topsatenSize_t norm_shape(const_cast<int64_t*>(normalized_shape.data()),
                              static_cast<int64_t>(normalized_shape.size()));
    topsatenScalar_t epsilon;
    epsilon.dtype = TOPSATEN_DATA_FP32;
    epsilon.fval = eps;
    return ok(topsatenNativeLayerNorm(target, mean_view, rstd_view, source,
                                      norm_shape, gamma, beta, epsilon, vendor::stream()));
}

bool vendor_launch_arg_reduce(const Tensor& input, Tensor& output, int64_t dim,
                              bool keepdim, bool is_max) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    // Index results are 64-bit on the framework side; the operator library
    // reports them as 32-bit below the fourth accelerator generation.
    if (output.dtype() == ScalarType::Int64) {
        static const bool accepts_int64 = [] {
            gcu_sdk::DeviceProperties props{};
            return !gcu_sdk::device_properties(-1, props) || props.major >= 4;
        }();
        if (!accepts_int64) return false;
    }
    std::vector<int64_t> in_sizes, in_strides, out_sizes, out_strides;
    topsatenTensor source = view_of(input, in_sizes, in_strides);
    topsatenTensor target = view_of(output, out_sizes, out_strides);
    if (dim < 0) dim += static_cast<int64_t>(input.dim());
    topsatenScalar_t axis;
    if (dim < 0) {
        axis.dtype = TOPSATEN_DATA_NONE;
    } else {
        axis.dtype = TOPSATEN_DATA_I64;
        axis.ival = dim;
    }
    const topsatenStatus_t status = is_max
        ? topsatenArgmax(target, source, axis, keepdim, vendor::stream())
        : topsatenArgmin(target, source, axis, keepdim, vendor::stream());
    return ok(status);
}

bool vendor_launch_cumulative(const Tensor& input, Tensor& output, int64_t dim,
                              bool product) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    if (dim < 0) dim += static_cast<int64_t>(input.dim());
    if (dim < 0 || dim >= static_cast<int64_t>(input.dim())) return false;
    std::vector<int64_t> in_sizes, in_strides, out_sizes, out_strides;
    topsatenTensor source = view_of(input, in_sizes, in_strides);
    topsatenTensor target = view_of(output, out_sizes, out_strides);
    const int32_t axis = static_cast<int32_t>(dim);
    const topsatenDataType_t data_type = dtype_of(output);
    const topsatenStatus_t status = product
        ? topsatenCumprod(target, source, axis, data_type, vendor::stream())
        : topsatenCumsum(target, source, axis, data_type, vendor::stream());
    return ok(status);
}

bool vendor_launch_logsumexp(const Tensor& input, Tensor& output,
                             const std::vector<int64_t>& dim, bool keepdim) {
    if (!direct_launches_enabled()) return false;
    if (!supported(input) || !supported(output)) return false;
    if (!input.is_contiguous() || !output.is_contiguous()) return false;
    std::vector<int64_t> in_sizes, in_strides, out_sizes, out_strides;
    topsatenTensor source = view_of(input, in_sizes, in_strides);
    topsatenTensor target = view_of(output, out_sizes, out_strides);
    std::vector<int64_t> dims = dim;
    topsatenSize_t dimensions(dims.data(), static_cast<int64_t>(dims.size()));
    return ok(topsatenLogsumexp(target, source, dimensions, keepdim, vendor::stream()));
}

} // namespace gcu
} // namespace tensorplay

#endif
