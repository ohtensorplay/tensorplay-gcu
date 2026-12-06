// Elementwise kernels. Each operator is one device launch; the dispatch
// registration below names the operators that run natively on the device.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "gcu/gcu_caching_allocator.h"
#include "ops/aot_ops/gcu_ops.h"
#include "gcu/gcu_functions.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace gcu {

namespace {

Tensor make_result(const Tensor& like, DType dtype) {
    const int index = like.device().is_privateuse1()
        ? static_cast<int>(like.device().index()) : current_device();
    const size_t bytes = static_cast<size_t>(like.numel()) * elementSize(dtype);
    Storage storage(bytes, &CachingAllocator::instance(), Device(DeviceType::PrivateUse1, index));
    return Tensor(std::move(storage), like.sizes().vec(), dtype);
}

Tensor unary(const Tensor& self, UnaryOp op, double scalar = 0.0) {
    Tensor result = make_result(self, self.dtype());
    launch_unary(self, result, op, scalar);
    return result;
}

bool is_floating_dt(DType dt) {
    return dt == ScalarType::Float64 || dt == ScalarType::Float32 ||
           dt == ScalarType::Float16 || dt == ScalarType::BFloat16;
}

DType binary_dtype(const Tensor& lhs, const Tensor& rhs, bool scalar_float = false) {
    const DType a = lhs.dtype();
    const DType b = rhs.dtype();
    if (a == ScalarType::Float64 || b == ScalarType::Float64) return ScalarType::Float64;
    if (a == ScalarType::Float32 || b == ScalarType::Float32) return ScalarType::Float32;
    if ((a == ScalarType::Float16 && b == ScalarType::BFloat16) ||
        (a == ScalarType::BFloat16 && b == ScalarType::Float16)) {
        return ScalarType::Float32;
    }
    if (a == ScalarType::BFloat16 || b == ScalarType::BFloat16) return ScalarType::BFloat16;
    if (a == ScalarType::Float16 || b == ScalarType::Float16) return ScalarType::Float16;
    if (scalar_float) return ScalarType::Float32;
    if (a == ScalarType::Int64 || b == ScalarType::Int64) return ScalarType::Int64;
    if (a == ScalarType::Int32 || b == ScalarType::Int32) return ScalarType::Int32;
    return a;
}

std::vector<int64_t> broadcast_shape(const Tensor& a, const Tensor& b) {
    const auto as = a.sizes();
    const auto bs = b.sizes();
    const size_t rank = std::max(as.size(), bs.size());
    std::vector<int64_t> result(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t av = i + as.size() >= rank ? as[i + as.size() - rank] : 1;
        const int64_t bv = i + bs.size() >= rank ? bs[i + bs.size() - rank] : 1;
        result[i] = av == 1 ? bv : av;
    }
    return result;
}

bool same_sizes(const Tensor& a, const Tensor& b) {
    const auto as = a.sizes();
    const auto bs = b.sizes();
    if (as.size() != bs.size()) return false;
    for (size_t i = 0; i < as.size(); ++i) {
        if (as[i] != bs[i]) return false;
    }
    return true;
}

Tensor binary(const Tensor& lhs, const Tensor& rhs, BinaryOp op,
              DType dtype, double alpha = 1.0) {
    if (same_sizes(lhs, rhs)) {
        Tensor result = make_result(lhs, dtype);
        launch_binary(lhs, rhs, result, op, alpha);
        return result;
    }
    const auto shape = broadcast_shape(lhs, rhs);
    const size_t bytes = static_cast<size_t>(numel_of(shape)) * elementSize(dtype);
    const int index = lhs.device().is_privateuse1()
        ? static_cast<int>(lhs.device().index()) : current_device();
    Storage storage(bytes, &CachingAllocator::instance(),
                    Device(DeviceType::PrivateUse1, index));
    Tensor result(std::move(storage), shape, dtype);
    launch_binary(lhs, rhs, result, op, alpha);
    return result;
}

Tensor scalar_tensor(const Tensor& like, double value, DType dtype) {
    const int index = like.device().is_privateuse1()
        ? static_cast<int>(like.device().index()) : current_device();
    Storage storage(static_cast<size_t>(elementSize(dtype)), &CachingAllocator::instance(),
                    Device(DeviceType::PrivateUse1, index));
    Tensor scalar(std::move(storage), {}, dtype);
    launch_fill(scalar, value);
    return scalar;
}

Tensor scalar_binary(const Tensor& self, const Scalar& other, BinaryOp op,
                     bool scalar_on_left = false) {
    const DType dtype = binary_dtype(self, self, self.dtype() == ScalarType::Float64);
    Tensor operand = scalar_tensor(self, other.toDouble(), dtype);
    if (scalar_on_left) return binary(operand, self, op, dtype);
    return binary(self, operand, op, dtype);
}

Tensor& inplace(Tensor& self, const Tensor& value) {
    if (self.sizes().vec() != value.sizes().vec()) {
        copy_device(self, value.expand(self.sizes().vec()));
    } else {
        copy_device(self, value);
    }
    return self;
}

Tensor abs_kernel(const Tensor& self) { return unary(self, UnaryOp::Abs); }
Tensor neg_kernel(const Tensor& self) { return unary(self, UnaryOp::Neg); }
Tensor exp_kernel(const Tensor& self) { return unary(self, UnaryOp::Exp); }
Tensor log_kernel(const Tensor& self) { return unary(self, UnaryOp::Log); }
Tensor sqrt_kernel(const Tensor& self) { return unary(self, UnaryOp::Sqrt); }
Tensor rsqrt_kernel(const Tensor& self) { return unary(self, UnaryOp::Rsqrt); }
Tensor sin_kernel(const Tensor& self) { return unary(self, UnaryOp::Sin); }
Tensor cos_kernel(const Tensor& self) { return unary(self, UnaryOp::Cos); }
Tensor tanh_kernel(const Tensor& self) { return unary(self, UnaryOp::Tanh); }
Tensor relu_kernel(const Tensor& self) { return unary(self, UnaryOp::Relu); }
Tensor sigmoid_kernel(const Tensor& self) { return unary(self, UnaryOp::Sigmoid); }
Tensor erf_kernel(const Tensor& self) { return unary(self, UnaryOp::Erf); }
Tensor ceil_kernel(const Tensor& self) { return unary(self, UnaryOp::Ceil); }
Tensor floor_kernel(const Tensor& self) { return unary(self, UnaryOp::Floor); }
Tensor round_kernel(const Tensor& self) { return unary(self, UnaryOp::Round); }
Tensor sign_kernel(const Tensor& self) { return unary(self, UnaryOp::Sign); }
Tensor reciprocal_kernel(const Tensor& self) { return unary(self, UnaryOp::Reciprocal); }
Tensor silu_kernel(const Tensor& self) { return unary(self, UnaryOp::Silu); }
Tensor tan_kernel(const Tensor& self) { return unary(self, UnaryOp::Tan); }
Tensor asin_kernel(const Tensor& self) { return unary(self, UnaryOp::Asin); }
Tensor acos_kernel(const Tensor& self) { return unary(self, UnaryOp::Acos); }
Tensor atan_kernel(const Tensor& self) { return unary(self, UnaryOp::Atan); }
Tensor sinh_kernel(const Tensor& self) { return unary(self, UnaryOp::Sinh); }
Tensor cosh_kernel(const Tensor& self) { return unary(self, UnaryOp::Cosh); }
Tensor log1p_kernel(const Tensor& self) { return unary(self, UnaryOp::Log1p); }
Tensor expm1_kernel(const Tensor& self) { return unary(self, UnaryOp::Expm1); }
Tensor log2_kernel(const Tensor& self) { return unary(self, UnaryOp::Log2); }
Tensor log10_kernel(const Tensor& self) { return unary(self, UnaryOp::Log10); }
Tensor trunc_kernel(const Tensor& self) { return unary(self, UnaryOp::Trunc); }
Tensor mish_kernel(const Tensor& self) { return unary(self, UnaryOp::Mish); }
Tensor hardswish_kernel(const Tensor& self) { return unary(self, UnaryOp::Hardswish); }
Tensor hardsigmoid_kernel(const Tensor& self) { return unary(self, UnaryOp::Hardsigmoid); }
Tensor selu_kernel(const Tensor& self) { return unary(self, UnaryOp::Selu); }
Tensor log_sigmoid_kernel(const Tensor& self) { return unary(self, UnaryOp::LogSigmoid); }
Tensor leaky_relu_kernel(const Tensor& self, const Scalar& negative_slope) {
    return unary(self, UnaryOp::LeakyRelu, negative_slope.toDouble());
}
Tensor softplus_kernel(const Tensor& self, const Scalar&, const Scalar&) {
    return unary(self, UnaryOp::Softplus);
}
Tensor gelu_kernel(const Tensor& self, const std::string&) {
    return unary(self, UnaryOp::Gelu);
}

Tensor affine_kernel(const Tensor& self, double scale, double bias) {
    DType dtype = self.dtype();
    if (!is_floating_dt(dtype) && (scale != 1.0 || bias != std::floor(bias))) {
        dtype = ScalarType::Float32;
    }
    Tensor result = make_result(self, dtype);
    launch_affine(self, result, scale, bias);
    return result;
}

Tensor elu_kernel(const Tensor& self, const Scalar& alpha, const Scalar& scale,
                  const Scalar& input_scale) {
    Tensor input = input_scale.toDouble() == 1.0
        ? self
        : affine_kernel(self, input_scale.toDouble(), 0.0);
    Tensor out = unary(input, UnaryOp::Elu, alpha.toDouble());
    return scale.toDouble() == 1.0 ? out : affine_kernel(out, scale.toDouble(), 0.0);
}

Tensor add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    return affine_kernel(self, 1.0, other.toDouble() * alpha.toDouble());
}

Tensor sub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    return affine_kernel(self, 1.0, -other.toDouble() * alpha.toDouble());
}

Tensor mul_scalar_kernel(const Tensor& self, const Scalar& other) {
    return affine_kernel(self, other.toDouble(), 0.0);
}

Tensor div_scalar_kernel(const Tensor& self, const Scalar& other) {
    return affine_kernel(self, 1.0 / other.toDouble(), 0.0);
}

Tensor add_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    return binary(self, other, BinaryOp::Add, binary_dtype(self, other), alpha.toDouble());
}
Tensor sub_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    return binary(self, other, BinaryOp::Sub, binary_dtype(self, other), alpha.toDouble());
}
Tensor mul_kernel(const Tensor& self, const Tensor& other) {
    return binary(self, other, BinaryOp::Mul, binary_dtype(self, other));
}
Tensor div_kernel(const Tensor& self, const Tensor& other) {
    return binary(self, other, BinaryOp::Div, binary_dtype(self, other));
}
Tensor pow_kernel(const Tensor& self, const Tensor& exponent) {
    return binary(self, exponent, BinaryOp::Pow, binary_dtype(self, exponent));
}
Tensor pow_scalar_kernel(const Tensor& self, const Scalar& exponent) {
    Tensor result = make_result(self, binary_dtype(self, self, true));
    launch_pow_scalar(self, result, exponent.toDouble());
    return result;
}
Tensor minimum_kernel(const Tensor& self, const Tensor& other) {
    return binary(self, other, BinaryOp::Minimum, binary_dtype(self, other));
}
Tensor maximum_kernel(const Tensor& self, const Tensor& other) {
    return binary(self, other, BinaryOp::Maximum, binary_dtype(self, other));
}
Tensor atan2_kernel(const Tensor& self, const Tensor& other) {
    return binary(self, other, BinaryOp::Atan2, binary_dtype(self, other));
}
Tensor fmod_kernel(const Tensor& self, const Tensor& other) {
    return binary(self, other, BinaryOp::Fmod, binary_dtype(self, other));
}
Tensor fmod_scalar_kernel(const Tensor& self, const Scalar& other) {
    return scalar_binary(self, other, BinaryOp::Fmod);
}
Tensor remainder_kernel(const Tensor& self, const Tensor& other) {
    return binary(self, other, BinaryOp::Remainder, binary_dtype(self, other));
}
Tensor remainder_scalar_kernel(const Tensor& self, const Scalar& other) {
    return scalar_binary(self, other, BinaryOp::Remainder);
}
Tensor remainder_scalar_tensor_kernel(const Scalar& self, const Tensor& other) {
    return scalar_binary(other, self, BinaryOp::Remainder, true);
}
Tensor floor_divide_kernel(const Tensor& self, const Tensor& other) {
    return binary(self, other, BinaryOp::FloorDivide, binary_dtype(self, other));
}
Tensor floor_divide_scalar_kernel(const Tensor& self, const Scalar& other) {
    return scalar_binary(self, other, BinaryOp::FloorDivide);
}

Tensor& add_inplace(Tensor& self, const Tensor& other, const Scalar& alpha) {
    return inplace(self, add_kernel(self, other, alpha));
}
Tensor& sub_inplace(Tensor& self, const Tensor& other, const Scalar& alpha) {
    return inplace(self, sub_kernel(self, other, alpha));
}
Tensor& mul_inplace(Tensor& self, const Tensor& other) {
    return inplace(self, mul_kernel(self, other));
}
Tensor& div_inplace(Tensor& self, const Tensor& other) {
    return inplace(self, div_kernel(self, other));
}

} // namespace

namespace sig = tensorplay::kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuElementwiseKernels) {
    m.impl("abs", static_cast<sig::abs*>(&abs_kernel));
    m.impl("neg", static_cast<sig::neg*>(&neg_kernel));
    m.impl("exp", static_cast<sig::exp*>(&exp_kernel));
    m.impl("log", static_cast<sig::log*>(&log_kernel));
    m.impl("sqrt", static_cast<sig::sqrt*>(&sqrt_kernel));
    m.impl("rsqrt", static_cast<sig::rsqrt*>(&rsqrt_kernel));
    m.impl("sin", static_cast<sig::sin*>(&sin_kernel));
    m.impl("cos", static_cast<sig::cos*>(&cos_kernel));
    m.impl("tanh", static_cast<sig::tanh*>(&tanh_kernel));
    m.impl("relu", static_cast<sig::relu*>(&relu_kernel));
    m.impl("sigmoid", static_cast<sig::sigmoid*>(&sigmoid_kernel));
    m.impl("erf", static_cast<sig::erf*>(&erf_kernel));
    m.impl("ceil", static_cast<sig::ceil*>(&ceil_kernel));
    m.impl("floor", static_cast<sig::floor*>(&floor_kernel));
    m.impl("round", static_cast<sig::round*>(&round_kernel));
    m.impl("sign", static_cast<sig::sign*>(&sign_kernel));
    m.impl("reciprocal", static_cast<sig::reciprocal*>(&reciprocal_kernel));
    m.impl("silu", static_cast<sig::silu*>(&silu_kernel));
    m.impl("tan", static_cast<sig::tan*>(&tan_kernel));
    m.impl("asin", static_cast<sig::asin*>(&asin_kernel));
    m.impl("acos", static_cast<sig::acos*>(&acos_kernel));
    m.impl("atan", static_cast<sig::atan*>(&atan_kernel));
    m.impl("sinh", static_cast<sig::sinh*>(&sinh_kernel));
    m.impl("cosh", static_cast<sig::cosh*>(&cosh_kernel));
    m.impl("log1p", static_cast<sig::log1p*>(&log1p_kernel));
    m.impl("expm1", static_cast<sig::expm1*>(&expm1_kernel));
    m.impl("log2", static_cast<sig::log2*>(&log2_kernel));
    m.impl("log10", static_cast<sig::log10*>(&log10_kernel));
    m.impl("trunc", static_cast<sig::trunc*>(&trunc_kernel));
    m.impl("mish", static_cast<sig::mish*>(&mish_kernel));
    m.impl("hardswish", static_cast<sig::hardswish*>(&hardswish_kernel));
    m.impl("hardsigmoid", static_cast<sig::hardsigmoid*>(&hardsigmoid_kernel));
    m.impl("selu", static_cast<sig::selu*>(&selu_kernel));
    m.impl("log_sigmoid", static_cast<sig::log_sigmoid*>(&log_sigmoid_kernel));
    m.impl("leaky_relu", static_cast<sig::leaky_relu*>(&leaky_relu_kernel));
    m.impl("elu", static_cast<sig::elu*>(&elu_kernel));
    m.impl("softplus", static_cast<sig::softplus*>(&softplus_kernel));
    m.impl("gelu", static_cast<sig::gelu*>(&gelu_kernel));
    m.impl("add.Tensor", static_cast<sig::add__Tensor*>(&add_kernel));
    m.impl("add.Scalar", static_cast<sig::add__Scalar*>(&add_scalar_kernel));
    m.impl("sub.Scalar", static_cast<sig::sub__Scalar*>(&sub_scalar_kernel));
    m.impl("mul.Scalar", static_cast<sig::mul__Scalar*>(&mul_scalar_kernel));
    m.impl("div.Scalar", static_cast<sig::div__Scalar*>(&div_scalar_kernel));
    m.impl("sub.Tensor", static_cast<sig::sub__Tensor*>(&sub_kernel));
    m.impl("mul.Tensor", static_cast<sig::mul__Tensor*>(&mul_kernel));
    m.impl("div.Tensor", static_cast<sig::div__Tensor*>(&div_kernel));
    m.impl("pow.Tensor_Tensor", static_cast<sig::pow__Tensor_Tensor*>(&pow_kernel));
    m.impl("pow.Tensor_Scalar", static_cast<sig::pow__Tensor_Scalar*>(&pow_scalar_kernel));
    m.impl("minimum", static_cast<sig::minimum*>(&minimum_kernel));
    m.impl("maximum", static_cast<sig::maximum*>(&maximum_kernel));
    m.impl("atan2", static_cast<sig::atan2*>(&atan2_kernel));
    m.impl("fmod.Tensor", static_cast<sig::fmod__Tensor*>(&fmod_kernel));
    m.impl("fmod.Scalar", static_cast<sig::fmod__Scalar*>(&fmod_scalar_kernel));
    m.impl("remainder.Tensor", static_cast<sig::remainder__Tensor*>(&remainder_kernel));
    m.impl("remainder.Scalar", static_cast<sig::remainder__Scalar*>(&remainder_scalar_kernel));
    m.impl("remainder.Scalar_Tensor",
           static_cast<sig::remainder__Scalar_Tensor*>(&remainder_scalar_tensor_kernel));
    m.impl("floor_divide", static_cast<sig::floor_divide*>(&floor_divide_kernel));
    m.impl("floor_divide.Scalar",
           static_cast<sig::floor_divide__Scalar*>(&floor_divide_scalar_kernel));
    m.impl("add_.Tensor", static_cast<sig::add___Tensor*>(&add_inplace));
    m.impl("sub_.Tensor", static_cast<sig::sub___Tensor*>(&sub_inplace));
    m.impl("mul_.Tensor", static_cast<sig::mul___Tensor*>(&mul_inplace));
    m.impl("div_.Tensor", static_cast<sig::div___Tensor*>(&div_inplace));
}

} // namespace gcu
} // namespace tensorplay
