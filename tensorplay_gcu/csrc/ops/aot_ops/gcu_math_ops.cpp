// Extended elementwise math, logical, bitwise, predicate and ternary kernels
// dispatched directly to the vendor operator library.

#include <optional>
#include <vector>

#include "CpuFallback.h"
#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_functions.h"
#include "ops/aot_ops/gcu_ops.h"
#include "tensorplay/ops/KernelSignatures.h"

#if !defined(TP_GCU_SIMULATION)
#include "ops/aot_ops/gcu_vendor_common.h"
#endif

namespace tensorplay {
namespace gcu {

namespace sig = tensorplay::kernel_signatures;

namespace {

#if !defined(TP_GCU_SIMULATION)
using namespace vendor;

template <typename Fn>
std::optional<Tensor> unary_vendor(const Tensor& self, DType out_dtype, Fn&& fn) {
    if (!direct_launches_enabled() || !supported(self)) return std::nullopt;
    Tensor in_c = ensure_dense(self);
    Tensor out = make_like_device(in_c, in_c.sizes().vec(), out_dtype);
    TensorView out_v(out), in_v(in_c);
    if (ok(fn(out_v, in_v))) return out;
    return std::nullopt;
}

template <typename Fn>
std::optional<Tensor> binary_vendor(const Tensor& lhs, const Tensor& rhs,
                                    DType out_dtype, Fn&& fn) {
    if (!direct_launches_enabled() || !supported(lhs) || !supported(rhs)) {
        return std::nullopt;
    }
    Tensor a_c = ensure_dense(lhs);
    Tensor b_c = ensure_dense(rhs);
    const auto shape = broadcast_sizes(a_c.sizes().vec(), b_c.sizes().vec());
    if (is_gcu300() && a_c.dtype() == ScalarType::Int64 &&
        b_c.dtype() == ScalarType::Int64 && out_dtype == ScalarType::Int64) {
        Tensor a32 = to_int32_index(a_c);
        Tensor b32 = to_int32_index(b_c);
        Tensor out32 = make_like_device(a32, shape, ScalarType::Int32);
        TensorView out_v(out32), a_v(a32), b_v(b32);
        if (ok(fn(out_v, a_v, b_v))) return to_int64_index(out32);
        return std::nullopt;
    }
    Tensor out = make_like_device(a_c, shape, out_dtype);
    TensorView out_v(out), a_v(a_c), b_v(b_c);
    if (ok(fn(out_v, a_v, b_v))) return out;
    return std::nullopt;
}

template <typename Fn>
std::optional<Tensor> binary_scalar_vendor(const Tensor& lhs, const Scalar& rhs,
                                           DType out_dtype, Fn&& fn) {
    if (!direct_launches_enabled() || !supported(lhs)) return std::nullopt;
    Tensor a_c = ensure_dense(lhs);
    if (is_gcu300() && a_c.dtype() == ScalarType::Int64 && out_dtype == ScalarType::Int64) {
        Tensor a32 = to_int32_index(a_c);
        Tensor out32 = make_like_device(a32, a32.sizes().vec(), ScalarType::Int32);
        TensorView out_v(out32), a_v(a32);
        if (ok(fn(out_v, a_v, scalar_of(rhs.toDouble(), ScalarType::Int32)))) {
            return to_int64_index(out32);
        }
        return std::nullopt;
    }
    Tensor out = make_like_device(a_c, a_c.sizes().vec(), out_dtype);
    TensorView out_v(out), a_v(a_c);
    if (ok(fn(out_v, a_v, scalar_of(rhs.toDouble(), out_dtype)))) return out;
    return std::nullopt;
}

DType promote_float(const Tensor& self) {
    switch (self.dtype()) {
        case ScalarType::Float16:
        case ScalarType::BFloat16:
        case ScalarType::Float32:
        case ScalarType::Float64:
            return self.dtype();
        default:
            return ScalarType::Float32;
    }
}

DType promote_pair(const Tensor& a, const Tensor& b) {
    if (a.dtype() == b.dtype()) return a.dtype();
    if (a.dtype() == ScalarType::Float64 || b.dtype() == ScalarType::Float64) {
        return ScalarType::Float64;
    }
    if (a.dtype() == ScalarType::Float32 || b.dtype() == ScalarType::Float32) {
        return ScalarType::Float32;
    }
    if (a.dtype() == ScalarType::Float16 || b.dtype() == ScalarType::Float16) {
        return ScalarType::Float16;
    }
    if (a.dtype() == ScalarType::BFloat16 || b.dtype() == ScalarType::BFloat16) {
        return ScalarType::BFloat16;
    }
    return a.dtype();
}
#endif

// Logical operations
Tensor logical_and_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, other, ScalarType::Bool,
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenLogicalAnd(o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"logical_and", sig::logical_and>(self, other);
}

Tensor logical_or_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, other, ScalarType::Bool,
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenLogicalOr(o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"logical_or", sig::logical_or>(self, other);
}

Tensor logical_xor_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, other, ScalarType::Bool,
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenLogicalXor(o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"logical_xor", sig::logical_xor>(self, other);
}

Tensor logical_not_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = unary_vendor(self, ScalarType::Bool,
                                [](topsatenTensor& o, const topsatenTensor& a) {
                                    return topsatenLogicalNot(o, a, vendor::stream());
                                })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"logical_not", sig::logical_not>(self);
}

// Bitwise & shift operations
Tensor bitwise_and_tensor_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, other, promote_pair(self, other),
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenBitwiseAnd(o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"bitwise_and.Tensor", sig::bitwise_and__Tensor>(self, other);
}

Tensor bitwise_and_scalar_kernel(const Tensor& self, const Scalar& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_scalar_vendor(self, other, self.dtype(),
                                        [](topsatenTensor& o, const topsatenTensor& a,
                                           const topsatenScalar_t& b) {
                                            return topsatenBitwiseAnd(o, a, b, vendor::stream());
                                        })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"bitwise_and.Scalar", sig::bitwise_and__Scalar>(self, other);
}

Tensor bitwise_or_tensor_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, other, promote_pair(self, other),
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenBitwiseOr(o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"bitwise_or.Tensor", sig::bitwise_or__Tensor>(self, other);
}

Tensor bitwise_or_scalar_kernel(const Tensor& self, const Scalar& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_scalar_vendor(self, other, self.dtype(),
                                        [](topsatenTensor& o, const topsatenTensor& a,
                                           const topsatenScalar_t& b) {
                                            return topsatenBitwiseOr(o, a, b, vendor::stream());
                                        })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"bitwise_or.Scalar", sig::bitwise_or__Scalar>(self, other);
}

Tensor bitwise_xor_tensor_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, other, promote_pair(self, other),
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenBitwiseXor(o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"bitwise_xor.Tensor", sig::bitwise_xor__Tensor>(self, other);
}

Tensor bitwise_xor_scalar_kernel(const Tensor& self, const Scalar& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_scalar_vendor(self, other, self.dtype(),
                                        [](topsatenTensor& o, const topsatenTensor& a,
                                           const topsatenScalar_t& b) {
                                            return topsatenBitwiseXor(o, a, b, vendor::stream());
                                        })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"bitwise_xor.Scalar", sig::bitwise_xor__Scalar>(self, other);
}

Tensor bitwise_not_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        if (is_gcu300() && self.dtype() == ScalarType::Int64) {
            Tensor a32 = to_int32_index(self);
            Tensor out32 = make_like_device(a32, a32.sizes().vec(), ScalarType::Int32);
            TensorView out_v(out32), a_v(a32);
            if (ok(topsatenBitwiseNot(out_v, a_v, vendor::stream()))) return to_int64_index(out32);
        } else if (auto out = unary_vendor(self, self.dtype(),
                                           [](topsatenTensor& o, const topsatenTensor& a) {
                                               return topsatenBitwiseNot(o, a, vendor::stream());
                                           })) {
            return *out;
        }
    }
#endif
    return cpu_fallback::kernel<"bitwise_not", sig::bitwise_not>(self);
}

Tensor lshift_tensor_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, other, self.dtype(),
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenLShift(o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"bitwise_left_shift.Tensor",
                                sig::bitwise_left_shift__Tensor>(self, other);
}

Tensor lshift_scalar_kernel(const Tensor& self, const Scalar& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_scalar_vendor(self, other, self.dtype(),
                                        [](topsatenTensor& o, const topsatenTensor& a,
                                           const topsatenScalar_t& b) {
                                            return topsatenLShift(o, a, b, vendor::stream());
                                        })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"bitwise_left_shift.Tensor_Scalar",
                                sig::bitwise_left_shift__Tensor_Scalar>(self, other);
}

Tensor rshift_tensor_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, other, self.dtype(),
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenRShift(o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"bitwise_right_shift.Tensor",
                                sig::bitwise_right_shift__Tensor>(self, other);
}

Tensor rshift_scalar_kernel(const Tensor& self, const Scalar& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_scalar_vendor(self, other, self.dtype(),
                                        [](topsatenTensor& o, const topsatenTensor& a,
                                           const topsatenScalar_t& b) {
                                            return topsatenRShift(o, a, b, vendor::stream());
                                        })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"bitwise_right_shift.Tensor_Scalar",
                                sig::bitwise_right_shift__Tensor_Scalar>(self, other);
}

// Predicates & nan_to_num
Tensor isposinf_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = unary_vendor(self, ScalarType::Bool,
                                [](topsatenTensor& o, const topsatenTensor& a) {
                                    return topsatenIsposinf(o, a, vendor::stream());
                                })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"isposinf", sig::isposinf>(self);
}

Tensor isneginf_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = unary_vendor(self, ScalarType::Bool,
                                [](topsatenTensor& o, const topsatenTensor& a) {
                                    return topsatenIsneginf(o, a, vendor::stream());
                                })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"isneginf", sig::isneginf>(self);
}

Tensor isnan_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), ScalarType::Bool);
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenNe(out_v, in_v, in_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"isnan", sig::isnan>(self);
}

Tensor isinf_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor pos = make_like_device(in_c, in_c.sizes().vec(), ScalarType::Bool);
        Tensor neg = make_like_device(in_c, in_c.sizes().vec(), ScalarType::Bool);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), ScalarType::Bool);
        TensorView pos_v(pos), neg_v(neg), out_v(out), in_v(in_c);
        if (ok(topsatenIsposinf(pos_v, in_v, vendor::stream())) && ok(topsatenIsneginf(neg_v, in_v, vendor::stream())) &&
            ok(topsatenLogicalOr(out_v, pos_v, neg_v, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"isinf", sig::isinf>(self);
}

Tensor nan_to_num_kernel(const Tensor& self, const Scalar& nan,
                         const std::optional<Scalar>& posinf,
                         const std::optional<Scalar>& neginf) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        topsatenScalar_t nan_s = scalar_of(nan.toDouble(), in_c.dtype());
        topsatenScalar_t pos_s{TOPSATEN_DATA_NONE, {}};
        topsatenScalar_t neg_s{TOPSATEN_DATA_NONE, {}};
        if (posinf.has_value()) pos_s = scalar_of(posinf->toDouble(), in_c.dtype());
        if (neginf.has_value()) neg_s = scalar_of(neginf->toDouble(), in_c.dtype());
        if (ok(topsatenNanToNum(out_v, in_v, nan_s, pos_s, neg_s, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"nan_to_num", sig::nan_to_num>(self, nan, posinf, neginf);
}

// Special & unary math
#define DEFINE_FLOAT_UNARY_KERNEL(NAME, OP_STR, TOPSATEN_FN)                        \
    Tensor NAME##_kernel(const Tensor& self) {                                      \
        (void)0;                                                                    \
        return [&]() -> Tensor {                                                    \
            /* vendor fast path */                                                  \
            return cpu_fallback::kernel<OP_STR, sig::NAME>(self);                   \
        }();                                                                        \
    }

#undef DEFINE_FLOAT_UNARY_KERNEL

#if !defined(TP_GCU_SIMULATION)
#define DEFINE_MATH_UNARY(NAME, TOPSATEN_FN)                                        \
    Tensor NAME##_kernel(const Tensor& self) {                                      \
        if (auto out = unary_vendor(self, promote_float(self),                      \
                                    [](topsatenTensor& o, const topsatenTensor& a) {\
                                        return TOPSATEN_FN(o, a, vendor::stream()); \
                                    })) {                                           \
            return *out;                                                            \
        }                                                                           \
        return cpu_fallback::kernel<#NAME, sig::NAME>(self);                        \
    }
#else
#define DEFINE_MATH_UNARY(NAME, TOPSATEN_FN)                                        \
    Tensor NAME##_kernel(const Tensor& self) {                                      \
        return cpu_fallback::kernel<#NAME, sig::NAME>(self);                        \
    }
#endif

DEFINE_MATH_UNARY(erfc, topsatenErfc)
DEFINE_MATH_UNARY(erfinv, topsatenErfinv)
DEFINE_MATH_UNARY(exp2, topsatenExp2)
DEFINE_MATH_UNARY(frac, topsatenFrac)
DEFINE_MATH_UNARY(acosh, topsatenAcosh)
DEFINE_MATH_UNARY(asinh, topsatenAsinh)
DEFINE_MATH_UNARY(atanh, topsatenAtanh)
DEFINE_MATH_UNARY(sinc, topsatenSinc)
DEFINE_MATH_UNARY(lgamma, topsatenLgamma)
DEFINE_MATH_UNARY(digamma, topsatenDigamma)
DEFINE_MATH_UNARY(i0, topsateni0)

#undef DEFINE_MATH_UNARY

// Binary & ternary math
#if !defined(TP_GCU_SIMULATION)
#define DEFINE_MATH_BINARY(NAME, TOPSATEN_FN)                                       \
    Tensor NAME##_kernel(const Tensor& self, const Tensor& other) {                 \
        if (auto out = binary_vendor(self, other, promote_pair(self, other),        \
                                     [](topsatenTensor& o, const topsatenTensor& a, \
                                        const topsatenTensor& b) {                  \
                                         return TOPSATEN_FN(o, a, b, vendor::stream()); \
                                     })) {                                          \
            return *out;                                                            \
        }                                                                           \
        return cpu_fallback::kernel<#NAME, sig::NAME>(self, other);                 \
    }
#else
#define DEFINE_MATH_BINARY(NAME, TOPSATEN_FN)                                       \
    Tensor NAME##_kernel(const Tensor& self, const Tensor& other) {                 \
        return cpu_fallback::kernel<#NAME, sig::NAME>(self, other);                 \
    }
#endif

DEFINE_MATH_BINARY(fmax, topsatenFmax)
DEFINE_MATH_BINARY(fmin, topsatenFmin)
DEFINE_MATH_BINARY(hypot, topsatenHypot)
DEFINE_MATH_BINARY(logaddexp, topsatenLogaddexp)
DEFINE_MATH_BINARY(logaddexp2, topsatenLogaddexp2)
DEFINE_MATH_BINARY(gcd, topsatenGcd)
DEFINE_MATH_BINARY(lcm, topsatenLcm)

#undef DEFINE_MATH_BINARY

Tensor copysign_tensor_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, other, promote_pair(self, other),
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenCopysign(o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"copysign.Tensor", sig::copysign__Tensor>(self, other);
}

Tensor copysign_scalar_kernel(const Tensor& self, const Scalar& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_scalar_vendor(self, other, promote_float(self),
                                        [](topsatenTensor& o, const topsatenTensor& a,
                                           const topsatenScalar_t& b) {
                                            return topsatenCopysign(o, a, b, vendor::stream());
                                        })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"copysign.Scalar", sig::copysign__Scalar>(self, other);
}

Tensor xlogy_tensor_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, other, promote_pair(self, other),
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenXlogy(o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"xlogy.Tensor", sig::xlogy__Tensor>(self, other);
}

Tensor rsub_tensor_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(other, self, promote_pair(self, other),
                                 [&](topsatenTensor& o, const topsatenTensor& a,
                                     const topsatenTensor& b) {
                                     return topsatenSub(o, a, b,
                                                        scalar_of(alpha.toDouble(),
                                                                  promote_pair(self, other)), vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"rsub.Tensor", sig::rsub__Tensor>(self, other, alpha);
}

Tensor rsub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenRsub(out_v, in_v, scalar_of(other.toDouble(), in_c.dtype()),
                            scalar_of(alpha.toDouble(), in_c.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"rsub.Scalar", sig::rsub__Scalar>(self, other, alpha);
}

Tensor clamp_min_scalar_kernel(const Tensor& self, const Scalar& min) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenClampMin(out_v, in_v, scalar_of(min.toDouble(), in_c.dtype()),
                                vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"clamp_min", sig::clamp_min>(self, min);
}

Tensor clamp_min_tensor_kernel(const Tensor& self, const Tensor& min) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, min, promote_pair(self, min),
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenClampMin(
                                         o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"clamp_min.Tensor", sig::clamp_min__Tensor>(self, min);
}

Tensor clamp_max_scalar_kernel(const Tensor& self, const Scalar& max) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenClampMax(out_v, in_v, scalar_of(max.toDouble(), in_c.dtype()),
                                vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"clamp_max", sig::clamp_max>(self, max);
}

Tensor clamp_max_tensor_kernel(const Tensor& self, const Tensor& max) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = binary_vendor(self, max, promote_pair(self, max),
                                 [](topsatenTensor& o, const topsatenTensor& a,
                                    const topsatenTensor& b) {
                                     return topsatenClampMax(
                                         o, a, b, vendor::stream());
                                 })) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"clamp_max.Tensor", sig::clamp_max__Tensor>(self, max);
}

Tensor lerp_scalar_kernel(const Tensor& self, const Tensor& end, const Scalar& weight) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(end)) {
        Tensor a_c = ensure_dense(self);
        Tensor b_c = ensure_dense(end);
        const auto shape = broadcast_sizes(a_c.sizes().vec(), b_c.sizes().vec());
        const DType dt = promote_pair(a_c, b_c);
        Tensor out = make_like_device(a_c, shape, dt);
        TensorView out_v(out), a_v(a_c), b_v(b_c);
        if (ok(topsatenLerp(out_v, a_v, b_v, scalar_of(weight.toDouble(), dt), vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"lerp.Scalar", sig::lerp__Scalar>(self, end, weight);
}

Tensor lerp_tensor_kernel(const Tensor& self, const Tensor& end, const Tensor& weight) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(end) && supported(weight)) {
        Tensor a_c = ensure_dense(self);
        Tensor b_c = ensure_dense(end);
        Tensor w_c = ensure_dense(weight);
        const auto shape = broadcast_sizes(
            broadcast_sizes(a_c.sizes().vec(), b_c.sizes().vec()), w_c.sizes().vec());
        const DType dt = promote_pair(a_c, b_c);
        Tensor out = make_like_device(a_c, shape, dt);
        TensorView out_v(out), a_v(a_c), b_v(b_c), w_v(w_c);
        if (ok(topsatenLerp(out_v, a_v, b_v, w_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"lerp.Tensor", sig::lerp__Tensor>(self, end, weight);
}

Tensor addcmul_kernel(const Tensor& self, const Tensor& tensor1, const Tensor& tensor2,
                      const Scalar& value) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(tensor1) &&
        supported(tensor2)) {
        Tensor s_c = ensure_dense(self);
        Tensor t1_c = ensure_dense(tensor1);
        Tensor t2_c = ensure_dense(tensor2);
        const auto shape = broadcast_sizes(
            broadcast_sizes(s_c.sizes().vec(), t1_c.sizes().vec()), t2_c.sizes().vec());
        Tensor out = make_like_device(s_c, shape, s_c.dtype());
        TensorView out_v(out), s_v(s_c), t1_v(t1_c), t2_v(t2_c);
        if (ok(topsatenAddcmul(out_v, s_v, t1_v, t2_v,
                               scalar_of(value.toDouble(), out.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"addcmul", sig::addcmul>(self, tensor1, tensor2, value);
}

Tensor addcdiv_kernel(const Tensor& self, const Tensor& tensor1, const Tensor& tensor2,
                      const Scalar& value) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(tensor1) &&
        supported(tensor2)) {
        Tensor s_c = ensure_dense(self);
        Tensor t1_c = ensure_dense(tensor1);
        Tensor t2_c = ensure_dense(tensor2);
        const auto shape = broadcast_sizes(
            broadcast_sizes(s_c.sizes().vec(), t1_c.sizes().vec()), t2_c.sizes().vec());
        Tensor out = make_like_device(s_c, shape, s_c.dtype());
        TensorView out_v(out), s_v(s_c), t1_v(t1_c), t2_v(t2_c);
        if (ok(topsatenAddcdiv(out_v, s_v, t1_v, t2_v,
                               scalar_of(value.toDouble(), out.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"addcdiv", sig::addcdiv>(self, tensor1, tensor2, value);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuMathKernels) {
    m.impl("logical_and", static_cast<sig::logical_and*>(&logical_and_kernel));
    m.impl("logical_or", static_cast<sig::logical_or*>(&logical_or_kernel));
    m.impl("logical_xor", static_cast<sig::logical_xor*>(&logical_xor_kernel));
    m.impl("logical_not", static_cast<sig::logical_not*>(&logical_not_kernel));
    m.impl("bitwise_and.Tensor",
           static_cast<sig::bitwise_and__Tensor*>(&bitwise_and_tensor_kernel));
    m.impl("bitwise_and.Scalar",
           static_cast<sig::bitwise_and__Scalar*>(&bitwise_and_scalar_kernel));
    m.impl("bitwise_or.Tensor",
           static_cast<sig::bitwise_or__Tensor*>(&bitwise_or_tensor_kernel));
    m.impl("bitwise_or.Scalar",
           static_cast<sig::bitwise_or__Scalar*>(&bitwise_or_scalar_kernel));
    m.impl("bitwise_xor.Tensor",
           static_cast<sig::bitwise_xor__Tensor*>(&bitwise_xor_tensor_kernel));
    m.impl("bitwise_xor.Scalar",
           static_cast<sig::bitwise_xor__Scalar*>(&bitwise_xor_scalar_kernel));
    m.impl("bitwise_not", static_cast<sig::bitwise_not*>(&bitwise_not_kernel));
    m.impl("bitwise_left_shift.Tensor",
           static_cast<sig::bitwise_left_shift__Tensor*>(&lshift_tensor_kernel));
    m.impl("bitwise_left_shift.Tensor_Scalar",
           static_cast<sig::bitwise_left_shift__Tensor_Scalar*>(&lshift_scalar_kernel));
    m.impl("bitwise_right_shift.Tensor",
           static_cast<sig::bitwise_right_shift__Tensor*>(&rshift_tensor_kernel));
    m.impl("bitwise_right_shift.Tensor_Scalar",
           static_cast<sig::bitwise_right_shift__Tensor_Scalar*>(&rshift_scalar_kernel));
    m.impl("__lshift__.Tensor", static_cast<sig::__lshift____Tensor*>(&lshift_tensor_kernel));
    m.impl("__lshift__.Scalar", static_cast<sig::__lshift____Scalar*>(&lshift_scalar_kernel));
    m.impl("__rshift__.Tensor", static_cast<sig::__rshift____Tensor*>(&rshift_tensor_kernel));
    m.impl("__rshift__.Scalar", static_cast<sig::__rshift____Scalar*>(&rshift_scalar_kernel));
    m.impl("isnan", static_cast<sig::isnan*>(&isnan_kernel));
    m.impl("isinf", static_cast<sig::isinf*>(&isinf_kernel));
    m.impl("isposinf", static_cast<sig::isposinf*>(&isposinf_kernel));
    m.impl("isneginf", static_cast<sig::isneginf*>(&isneginf_kernel));
    m.impl("nan_to_num", static_cast<sig::nan_to_num*>(&nan_to_num_kernel));
    m.impl("erfc", static_cast<sig::erfc*>(&erfc_kernel));
    m.impl("erfinv", static_cast<sig::erfinv*>(&erfinv_kernel));
    m.impl("exp2", static_cast<sig::exp2*>(&exp2_kernel));
    m.impl("frac", static_cast<sig::frac*>(&frac_kernel));
    m.impl("acosh", static_cast<sig::acosh*>(&acosh_kernel));
    m.impl("asinh", static_cast<sig::asinh*>(&asinh_kernel));
    m.impl("atanh", static_cast<sig::atanh*>(&atanh_kernel));
    m.impl("sinc", static_cast<sig::sinc*>(&sinc_kernel));
    m.impl("lgamma", static_cast<sig::lgamma*>(&lgamma_kernel));
    m.impl("digamma", static_cast<sig::digamma*>(&digamma_kernel));
    m.impl("i0", static_cast<sig::i0*>(&i0_kernel));
    m.impl("fmax", static_cast<sig::fmax*>(&fmax_kernel));
    m.impl("fmin", static_cast<sig::fmin*>(&fmin_kernel));
    m.impl("copysign.Tensor", static_cast<sig::copysign__Tensor*>(&copysign_tensor_kernel));
    m.impl("copysign.Scalar", static_cast<sig::copysign__Scalar*>(&copysign_scalar_kernel));
    m.impl("hypot", static_cast<sig::hypot*>(&hypot_kernel));
    m.impl("logaddexp", static_cast<sig::logaddexp*>(&logaddexp_kernel));
    m.impl("logaddexp2", static_cast<sig::logaddexp2*>(&logaddexp2_kernel));
    m.impl("xlogy", static_cast<sig::xlogy*>(&xlogy_tensor_kernel));
    m.impl("xlogy.Tensor", static_cast<sig::xlogy__Tensor*>(&xlogy_tensor_kernel));
    m.impl("gcd", static_cast<sig::gcd*>(&gcd_kernel));
    m.impl("lcm", static_cast<sig::lcm*>(&lcm_kernel));
    m.impl("rsub.Tensor", static_cast<sig::rsub__Tensor*>(&rsub_tensor_kernel));
    m.impl("rsub.Scalar", static_cast<sig::rsub__Scalar*>(&rsub_scalar_kernel));
    m.impl("clamp_min", static_cast<sig::clamp_min*>(&clamp_min_scalar_kernel));
    m.impl("clamp_min.Tensor",
           static_cast<sig::clamp_min__Tensor*>(&clamp_min_tensor_kernel));
    m.impl("clamp_max", static_cast<sig::clamp_max*>(&clamp_max_scalar_kernel));
    m.impl("clamp_max.Tensor",
           static_cast<sig::clamp_max__Tensor*>(&clamp_max_tensor_kernel));
    m.impl("lerp", static_cast<sig::lerp*>(&lerp_scalar_kernel));
    m.impl("lerp.Scalar", static_cast<sig::lerp__Scalar*>(&lerp_scalar_kernel));
    m.impl("lerp.Tensor", static_cast<sig::lerp__Tensor*>(&lerp_tensor_kernel));
    m.impl("addcmul", static_cast<sig::addcmul*>(&addcmul_kernel));
    m.impl("addcdiv", static_cast<sig::addcdiv*>(&addcdiv_kernel));
}

} // namespace gcu
} // namespace tensorplay
