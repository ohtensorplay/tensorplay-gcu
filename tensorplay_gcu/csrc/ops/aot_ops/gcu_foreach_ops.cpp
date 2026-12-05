// Multi-tensor foreach and automatic mixed-precision gradient scaling kernels
// dispatched directly to the vendor operator library.

#include <optional>
#include <tuple>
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

struct ListViews {
    std::vector<Tensor> dense;
    std::vector<TensorView> storage;
    std::vector<topsatenTensor> views;

    explicit ListViews(const std::vector<Tensor>& list, bool inplace = false) {
        dense.reserve(list.size());
        storage.reserve(list.size());
        views.reserve(list.size());
        for (const auto& t : list) {
            dense.push_back(inplace ? t : ensure_dense(t));
            storage.emplace_back(dense.back());
            views.push_back(storage.back().tensor);
        }
    }
};

bool list_ok(const std::vector<Tensor>& list, bool need_contig = false) {
    if (list.empty()) return false;
    for (const auto& t : list) {
        if (!t.defined() || !supported(t)) return false;
        if (need_contig && !t.is_contiguous()) return false;
    }
    return true;
}

std::vector<Tensor> alloc_like_list(const std::vector<Tensor>& list) {
    std::vector<Tensor> out;
    out.reserve(list.size());
    for (const auto& t : list) {
        out.push_back(make_like_device(t, t.sizes().vec(), t.dtype()));
    }
    return out;
}

std::vector<topsatenScalar_t> scalar_list_of(const std::vector<Scalar>& scalars,
                                             const std::vector<Tensor>& ref) {
    std::vector<topsatenScalar_t> out;
    out.reserve(scalars.size());
    for (size_t i = 0; i < scalars.size(); ++i) {
        const DType dt = i < ref.size() ? ref[i].dtype() : ScalarType::Float32;
        out.push_back(scalar_of(scalars[i].toDouble(), dt));
    }
    return out;
}
#endif

// AMP gradient unscaling and scale update
void amp_foreach_unscale_kernel(std::vector<Tensor> self, Tensor& found_inf,
                                const Tensor& inv_scale) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && list_ok(self, true) && supported(found_inf) &&
        supported(inv_scale)) {
        ListViews self_v(self, true);
        TensorView fi_v(found_inf), is_v(inv_scale);
        if (ok(topsatenAmpForeachNonFiniteCheckAndUnscale(self_v.views, fi_v,
                                                          self_v.views, is_v, vendor::stream()))) {
            note_device_launch();
            return;
        }
    }
#endif
    cpu_fallback::kernel<"_amp_foreach_non_finite_check_and_unscale_",
                         sig::_amp_foreach_non_finite_check_and_unscale_>(
        self, found_inf, inv_scale);
}

Tensor& amp_update_scale_kernel(Tensor& self, Tensor& growth_tracker,
                                const Tensor& found_inf, double growth_factor,
                                double backoff_factor, int64_t growth_interval) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(growth_tracker) &&
        supported(found_inf)) {
        TensorView s_v(self), gt_v(growth_tracker), fi_v(found_inf);
        if (ok(topsatenAmpUpdateScale(s_v, s_v, gt_v, fi_v, growth_factor,
                                      backoff_factor, growth_interval, vendor::stream()))) {
            note_device_launch();
            return self;
        }
    }
#endif
    return cpu_fallback::kernel<"_amp_update_scale_", sig::_amp_update_scale_>(
        self, growth_tracker, found_inf, growth_factor, backoff_factor, growth_interval);
}

// Foreach unary ops (out-of-place & in-place)
#if !defined(TP_GCU_SIMULATION)
#define DEFINE_FOREACH_UNARY(NAME, TOPSATEN_FN)                                          \
    std::vector<Tensor> foreach_##NAME##_kernel(const std::vector<Tensor>& self) {       \
        if (direct_launches_enabled() && list_ok(self)) {                                \
            auto out = alloc_like_list(self);                                            \
            ListViews out_v(out, true), in_v(self, false);                               \
            if (ok(TOPSATEN_FN(out_v.views, in_v.views, vendor::stream()))) return out;  \
        }                                                                                \
        return cpu_fallback::kernel<"_foreach_" #NAME, sig::_foreach_##NAME>(self);      \
    }                                                                                    \
    void foreach_##NAME##_inplace_kernel(std::vector<Tensor> self) {                     \
        if (direct_launches_enabled() && list_ok(self, true)) {                          \
            ListViews self_v(self, true);                                                \
            if (ok(TOPSATEN_FN(self_v.views, self_v.views, vendor::stream()))) return;   \
        }                                                                                \
        cpu_fallback::kernel<"_foreach_" #NAME "_", sig::_foreach_##NAME##_>(self);      \
    }
#else
#define DEFINE_FOREACH_UNARY(NAME, TOPSATEN_FN)                                          \
    std::vector<Tensor> foreach_##NAME##_kernel(const std::vector<Tensor>& self) {       \
        return cpu_fallback::kernel<"_foreach_" #NAME, sig::_foreach_##NAME>(self);      \
    }                                                                                    \
    void foreach_##NAME##_inplace_kernel(std::vector<Tensor> self) {                     \
        cpu_fallback::kernel<"_foreach_" #NAME "_", sig::_foreach_##NAME##_>(self);      \
    }
#endif

DEFINE_FOREACH_UNARY(abs, topsatenForeachAbs)
DEFINE_FOREACH_UNARY(acos, topsatenForeachAcos)
DEFINE_FOREACH_UNARY(asin, topsatenForeachAsin)
DEFINE_FOREACH_UNARY(atan, topsatenForeachAtan)
DEFINE_FOREACH_UNARY(ceil, topsatenForeachCeil)
DEFINE_FOREACH_UNARY(cos, topsatenForeachCos)
DEFINE_FOREACH_UNARY(cosh, topsatenForeachCosh)
DEFINE_FOREACH_UNARY(erf, topsatenForeachErf)
DEFINE_FOREACH_UNARY(erfc, topsatenForeachErfc)
DEFINE_FOREACH_UNARY(exp, topsatenForeachExp)
DEFINE_FOREACH_UNARY(expm1, topsatenForeachExpm1)
DEFINE_FOREACH_UNARY(floor, topsatenForeachFloor)
DEFINE_FOREACH_UNARY(log2, topsatenForeachLog2)
DEFINE_FOREACH_UNARY(sqrt, topsatenForeachSqrt)

#undef DEFINE_FOREACH_UNARY

// Foreach binary ops with alpha (add, sub)
#if !defined(TP_GCU_SIMULATION)
#define DEFINE_FOREACH_ALPHA_BINARY(NAME, TOPSATEN_FN)                                   \
    std::vector<Tensor> foreach_##NAME##_scalar_kernel(                                  \
        const std::vector<Tensor>& self, const Scalar& scalar) {                         \
        if (direct_launches_enabled() && list_ok(self)) {                                \
            auto out = alloc_like_list(self);                                            \
            ListViews out_v(out, true), in_v(self, false);                               \
            if (ok(TOPSATEN_FN(out_v.views, in_v.views,                                  \
                               scalar_of(scalar.toDouble(), self[0].dtype()),            \
                               vendor::stream()))) {                                     \
                return out;                                                              \
            }                                                                            \
        }                                                                                \
        return cpu_fallback::kernel<"_foreach_" #NAME ".Scalar",                         \
                                    sig::_foreach_##NAME##__Scalar>(self, scalar);       \
    }                                                                                    \
    void foreach_##NAME##_scalar_inplace_kernel(                                         \
        std::vector<Tensor> self, const Scalar& scalar) {                                \
        if (direct_launches_enabled() && list_ok(self, true)) {                          \
            ListViews self_v(self, true);                                                \
            if (ok(TOPSATEN_FN(self_v.views, self_v.views,                               \
                               scalar_of(scalar.toDouble(), self[0].dtype()),            \
                               vendor::stream()))) return;                               \
        }                                                                                \
        cpu_fallback::kernel<"_foreach_" #NAME "_.Scalar",                               \
                             sig::_foreach_##NAME##___Scalar>(self, scalar);             \
    }                                                                                    \
    std::vector<Tensor> foreach_##NAME##_list_kernel(                                    \
        const std::vector<Tensor>& self, const std::vector<Tensor>& other,               \
        const Scalar& alpha) {                                                           \
        if (direct_launches_enabled() && list_ok(self) && list_ok(other) &&              \
            self.size() == other.size()) {                                               \
            auto out = alloc_like_list(self);                                            \
            ListViews out_v(out, true), a_v(self, false), b_v(other, false);             \
            if (ok(TOPSATEN_FN(out_v.views, a_v.views, b_v.views,                        \
                               scalar_of(alpha.toDouble(), self[0].dtype()),             \
                               vendor::stream()))) {                                     \
                return out;                                                              \
            }                                                                            \
        }                                                                                \
        return cpu_fallback::kernel<"_foreach_" #NAME ".List",                           \
                                    sig::_foreach_##NAME##__List>(self, other, alpha);   \
    }                                                                                    \
    void foreach_##NAME##_list_inplace_kernel(                                           \
        std::vector<Tensor> self, const std::vector<Tensor>& other,                      \
        const Scalar& alpha) {                                                           \
        if (direct_launches_enabled() && list_ok(self, true) && list_ok(other) &&        \
            self.size() == other.size()) {                                               \
            ListViews a_v(self, true), b_v(other, false);                                \
            if (ok(TOPSATEN_FN(a_v.views, a_v.views, b_v.views,                          \
                               scalar_of(alpha.toDouble(), self[0].dtype()),             \
                               vendor::stream()))) return;                               \
        }                                                                                \
        cpu_fallback::kernel<"_foreach_" #NAME "_.List",                                 \
                             sig::_foreach_##NAME##___List>(self, other, alpha);         \
    }                                                                                    \
    std::vector<Tensor> foreach_##NAME##_scalarlist_kernel(                              \
        const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {           \
        if (direct_launches_enabled() && list_ok(self) &&                                \
            self.size() == scalars.size()) {                                             \
            auto out = alloc_like_list(self);                                            \
            ListViews out_v(out, true), in_v(self, false);                               \
            auto sc = scalar_list_of(scalars, self);                                     \
            if (ok(TOPSATEN_FN(out_v.views, in_v.views, sc, vendor::stream()))) {        \
                return out;                                                              \
            }                                                                            \
        }                                                                                \
        return cpu_fallback::kernel<"_foreach_" #NAME ".ScalarList",                     \
                                    sig::_foreach_##NAME##__ScalarList>(self, scalars);  \
    }                                                                                    \
    void foreach_##NAME##_scalarlist_inplace_kernel(                                     \
        std::vector<Tensor> self, const std::vector<Scalar>& scalars) {                  \
        if (direct_launches_enabled() && list_ok(self, true) &&                          \
            self.size() == scalars.size()) {                                             \
            ListViews self_v(self, true);                                                \
            auto sc = scalar_list_of(scalars, self);                                     \
            if (ok(TOPSATEN_FN(self_v.views, self_v.views, sc, vendor::stream()))) {     \
                return;                                                                  \
            }                                                                            \
        }                                                                                \
        cpu_fallback::kernel<"_foreach_" #NAME "_.ScalarList",                           \
                             sig::_foreach_##NAME##___ScalarList>(self, scalars);        \
    }
#else
#define DEFINE_FOREACH_ALPHA_BINARY(NAME, TOPSATEN_FN)                                   \
    std::vector<Tensor> foreach_##NAME##_scalar_kernel(                                  \
        const std::vector<Tensor>& self, const Scalar& scalar) {                         \
        return cpu_fallback::kernel<"_foreach_" #NAME ".Scalar",                         \
                                    sig::_foreach_##NAME##__Scalar>(self, scalar);       \
    }                                                                                    \
    void foreach_##NAME##_scalar_inplace_kernel(                                         \
        std::vector<Tensor> self, const Scalar& scalar) {                                \
        cpu_fallback::kernel<"_foreach_" #NAME "_.Scalar",                               \
                             sig::_foreach_##NAME##___Scalar>(self, scalar);             \
    }                                                                                    \
    std::vector<Tensor> foreach_##NAME##_list_kernel(                                    \
        const std::vector<Tensor>& self, const std::vector<Tensor>& other,               \
        const Scalar& alpha) {                                                           \
        return cpu_fallback::kernel<"_foreach_" #NAME ".List",                           \
                                    sig::_foreach_##NAME##__List>(self, other, alpha);   \
    }                                                                                    \
    void foreach_##NAME##_list_inplace_kernel(                                           \
        std::vector<Tensor> self, const std::vector<Tensor>& other,                      \
        const Scalar& alpha) {                                                           \
        cpu_fallback::kernel<"_foreach_" #NAME "_.List",                                 \
                             sig::_foreach_##NAME##___List>(self, other, alpha);         \
    }                                                                                    \
    std::vector<Tensor> foreach_##NAME##_scalarlist_kernel(                              \
        const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {           \
        return cpu_fallback::kernel<"_foreach_" #NAME ".ScalarList",                     \
                                    sig::_foreach_##NAME##__ScalarList>(self, scalars);  \
    }                                                                                    \
    void foreach_##NAME##_scalarlist_inplace_kernel(                                     \
        std::vector<Tensor> self, const std::vector<Scalar>& scalars) {                  \
        cpu_fallback::kernel<"_foreach_" #NAME "_.ScalarList",                           \
                             sig::_foreach_##NAME##___ScalarList>(self, scalars);        \
    }
#endif

DEFINE_FOREACH_ALPHA_BINARY(add, topsatenForeachAdd)
DEFINE_FOREACH_ALPHA_BINARY(sub, topsatenForeachSub)

#undef DEFINE_FOREACH_ALPHA_BINARY

// Foreach plain binary ops (mul, div, clamp_min, clamp_max, maximum, minimum)
#if !defined(TP_GCU_SIMULATION)
#define DEFINE_FOREACH_PLAIN_BINARY(NAME, TOPSATEN_FN)                                   \
    std::vector<Tensor> foreach_##NAME##_scalar_kernel(                                  \
        const std::vector<Tensor>& self, const Scalar& scalar) {                         \
        if (direct_launches_enabled() && list_ok(self)) {                                \
            auto out = alloc_like_list(self);                                            \
            ListViews out_v(out, true), in_v(self, false);                               \
            if (ok(TOPSATEN_FN(out_v.views, in_v.views,                                  \
                               scalar_of(scalar.toDouble(), self[0].dtype()),            \
                               vendor::stream()))) {                                     \
                return out;                                                              \
            }                                                                            \
        }                                                                                \
        return cpu_fallback::kernel<"_foreach_" #NAME ".Scalar",                         \
                                    sig::_foreach_##NAME##__Scalar>(self, scalar);       \
    }                                                                                    \
    void foreach_##NAME##_scalar_inplace_kernel(                                         \
        std::vector<Tensor> self, const Scalar& scalar) {                                \
        if (direct_launches_enabled() && list_ok(self, true)) {                          \
            ListViews self_v(self, true);                                                \
            if (ok(TOPSATEN_FN(self_v.views, self_v.views,                               \
                               scalar_of(scalar.toDouble(), self[0].dtype()),            \
                               vendor::stream()))) return;                               \
        }                                                                                \
        cpu_fallback::kernel<"_foreach_" #NAME "_.Scalar",                               \
                             sig::_foreach_##NAME##___Scalar>(self, scalar);             \
    }                                                                                    \
    std::vector<Tensor> foreach_##NAME##_list_kernel(                                    \
        const std::vector<Tensor>& self, const std::vector<Tensor>& other) {             \
        if (direct_launches_enabled() && list_ok(self) && list_ok(other) &&              \
            self.size() == other.size()) {                                               \
            auto out = alloc_like_list(self);                                            \
            ListViews out_v(out, true), a_v(self, false), b_v(other, false);             \
            if (ok(TOPSATEN_FN(out_v.views, a_v.views, b_v.views, vendor::stream()))) {  \
                return out;                                                              \
            }                                                                            \
        }                                                                                \
        return cpu_fallback::kernel<"_foreach_" #NAME ".List",                           \
                                    sig::_foreach_##NAME##__List>(self, other);          \
    }                                                                                    \
    void foreach_##NAME##_list_inplace_kernel(                                           \
        std::vector<Tensor> self, const std::vector<Tensor>& other) {                    \
        if (direct_launches_enabled() && list_ok(self, true) && list_ok(other) &&        \
            self.size() == other.size()) {                                               \
            ListViews a_v(self, true), b_v(other, false);                                \
            if (ok(TOPSATEN_FN(a_v.views, a_v.views, b_v.views, vendor::stream()))) {    \
                return;                                                                  \
            }                                                                            \
        }                                                                                \
        cpu_fallback::kernel<"_foreach_" #NAME "_.List",                                 \
                             sig::_foreach_##NAME##___List>(self, other);                \
    }                                                                                    \
    std::vector<Tensor> foreach_##NAME##_scalarlist_kernel(                              \
        const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {           \
        if (direct_launches_enabled() && list_ok(self) &&                                \
            self.size() == scalars.size()) {                                             \
            auto out = alloc_like_list(self);                                            \
            ListViews out_v(out, true), in_v(self, false);                               \
            auto sc = scalar_list_of(scalars, self);                                     \
            if (ok(TOPSATEN_FN(out_v.views, in_v.views, sc, vendor::stream()))) {        \
                return out;                                                              \
            }                                                                            \
        }                                                                                \
        return cpu_fallback::kernel<"_foreach_" #NAME ".ScalarList",                     \
                                    sig::_foreach_##NAME##__ScalarList>(self, scalars);  \
    }                                                                                    \
    void foreach_##NAME##_scalarlist_inplace_kernel(                                     \
        std::vector<Tensor> self, const std::vector<Scalar>& scalars) {                  \
        if (direct_launches_enabled() && list_ok(self, true) &&                          \
            self.size() == scalars.size()) {                                             \
            ListViews self_v(self, true);                                                \
            auto sc = scalar_list_of(scalars, self);                                     \
            if (ok(TOPSATEN_FN(self_v.views, self_v.views, sc, vendor::stream()))) {     \
                return;                                                                  \
            }                                                                            \
        }                                                                                \
        cpu_fallback::kernel<"_foreach_" #NAME "_.ScalarList",                           \
                             sig::_foreach_##NAME##___ScalarList>(self, scalars);        \
    }
#else
#define DEFINE_FOREACH_PLAIN_BINARY(NAME, TOPSATEN_FN)                                   \
    std::vector<Tensor> foreach_##NAME##_scalar_kernel(                                  \
        const std::vector<Tensor>& self, const Scalar& scalar) {                         \
        return cpu_fallback::kernel<"_foreach_" #NAME ".Scalar",                         \
                                    sig::_foreach_##NAME##__Scalar>(self, scalar);       \
    }                                                                                    \
    void foreach_##NAME##_scalar_inplace_kernel(                                         \
        std::vector<Tensor> self, const Scalar& scalar) {                                \
        cpu_fallback::kernel<"_foreach_" #NAME "_.Scalar",                               \
                             sig::_foreach_##NAME##___Scalar>(self, scalar);             \
    }                                                                                    \
    std::vector<Tensor> foreach_##NAME##_list_kernel(                                    \
        const std::vector<Tensor>& self, const std::vector<Tensor>& other) {             \
        return cpu_fallback::kernel<"_foreach_" #NAME ".List",                           \
                                    sig::_foreach_##NAME##__List>(self, other);          \
    }                                                                                    \
    void foreach_##NAME##_list_inplace_kernel(                                           \
        std::vector<Tensor> self, const std::vector<Tensor>& other) {                    \
        cpu_fallback::kernel<"_foreach_" #NAME "_.List",                                 \
                             sig::_foreach_##NAME##___List>(self, other);                \
    }                                                                                    \
    std::vector<Tensor> foreach_##NAME##_scalarlist_kernel(                              \
        const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {           \
        return cpu_fallback::kernel<"_foreach_" #NAME ".ScalarList",                     \
                                    sig::_foreach_##NAME##__ScalarList>(self, scalars);  \
    }                                                                                    \
    void foreach_##NAME##_scalarlist_inplace_kernel(                                     \
        std::vector<Tensor> self, const std::vector<Scalar>& scalars) {                  \
        cpu_fallback::kernel<"_foreach_" #NAME "_.ScalarList",                           \
                             sig::_foreach_##NAME##___ScalarList>(self, scalars);        \
    }
#endif

DEFINE_FOREACH_PLAIN_BINARY(mul, topsatenForeachMul)
DEFINE_FOREACH_PLAIN_BINARY(div, topsatenForeachDiv)
DEFINE_FOREACH_PLAIN_BINARY(clamp_min, topsatenForeachClampMin)
DEFINE_FOREACH_PLAIN_BINARY(clamp_max, topsatenForeachClampMax)
DEFINE_FOREACH_PLAIN_BINARY(maximum, topsatenForeachMaximum)
DEFINE_FOREACH_PLAIN_BINARY(minimum, topsatenForeachMinimum)

#undef DEFINE_FOREACH_PLAIN_BINARY

// Foreach ternary (addcmul, addcdiv, lerp) and norm
std::vector<Tensor> foreach_addcmul_scalar_kernel(
    const std::vector<Tensor>& self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const Scalar& value) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && list_ok(self) && list_ok(t1) && list_ok(t2) &&
        self.size() == t1.size() && self.size() == t2.size()) {
        auto out = alloc_like_list(self);
        ListViews out_v(out, true), s_v(self, false), a_v(t1, false), b_v(t2, false);
        if (ok(topsatenForeachAddcmul(out_v.views, s_v.views, a_v.views, b_v.views,
                                      scalar_of(value.toDouble(), self[0].dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"_foreach_addcmul.Scalar",
                                sig::_foreach_addcmul__Scalar>(self, t1, t2, value);
}

void foreach_addcmul_scalar_inplace_kernel(
    std::vector<Tensor> self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const Scalar& value) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && list_ok(self, true) && list_ok(t1) && list_ok(t2) &&
        self.size() == t1.size() && self.size() == t2.size()) {
        ListViews s_v(self, true), a_v(t1, false), b_v(t2, false);
        if (ok(topsatenForeachAddcmul(s_v.views, s_v.views, a_v.views, b_v.views,
                                      scalar_of(value.toDouble(), self[0].dtype()), vendor::stream()))) {
            return;
        }
    }
#endif
    cpu_fallback::kernel<"_foreach_addcmul_.Scalar",
                         sig::_foreach_addcmul___Scalar>(self, t1, t2, value);
}

std::vector<Tensor> foreach_addcdiv_scalar_kernel(
    const std::vector<Tensor>& self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const Scalar& value) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && list_ok(self) && list_ok(t1) && list_ok(t2) &&
        self.size() == t1.size() && self.size() == t2.size()) {
        auto out = alloc_like_list(self);
        ListViews out_v(out, true), s_v(self, false), a_v(t1, false), b_v(t2, false);
        if (ok(topsatenForeachAddcdiv(out_v.views, s_v.views, a_v.views, b_v.views,
                                      scalar_of(value.toDouble(), self[0].dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"_foreach_addcdiv.Scalar",
                                sig::_foreach_addcdiv__Scalar>(self, t1, t2, value);
}

void foreach_addcdiv_scalar_inplace_kernel(
    std::vector<Tensor> self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const Scalar& value) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && list_ok(self, true) && list_ok(t1) && list_ok(t2) &&
        self.size() == t1.size() && self.size() == t2.size()) {
        ListViews s_v(self, true), a_v(t1, false), b_v(t2, false);
        if (ok(topsatenForeachAddcdiv(s_v.views, s_v.views, a_v.views, b_v.views,
                                      scalar_of(value.toDouble(), self[0].dtype()), vendor::stream()))) {
            return;
        }
    }
#endif
    cpu_fallback::kernel<"_foreach_addcdiv_.Scalar",
                         sig::_foreach_addcdiv___Scalar>(self, t1, t2, value);
}

std::vector<Tensor> foreach_lerp_scalar_kernel(
    const std::vector<Tensor>& self, const std::vector<Tensor>& end,
    const Scalar& weight) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && list_ok(self) && list_ok(end) &&
        self.size() == end.size()) {
        auto out = alloc_like_list(self);
        ListViews out_v(out, true), s_v(self, false), e_v(end, false);
        if (ok(topsatenForeachLerp(out_v.views, s_v.views, e_v.views,
                                   scalar_of(weight.toDouble(), self[0].dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"_foreach_lerp.Scalar",
                                sig::_foreach_lerp__Scalar>(self, end, weight);
}

void foreach_lerp_scalar_inplace_kernel(
    std::vector<Tensor> self, const std::vector<Tensor>& end, const Scalar& weight) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && list_ok(self, true) && list_ok(end) &&
        self.size() == end.size()) {
        ListViews s_v(self, true), e_v(end, false);
        if (ok(topsatenForeachLerp(s_v.views, s_v.views, e_v.views,
                                   scalar_of(weight.toDouble(), self[0].dtype()), vendor::stream()))) {
            return;
        }
    }
#endif
    cpu_fallback::kernel<"_foreach_lerp_.Scalar",
                         sig::_foreach_lerp___Scalar>(self, end, weight);
}

std::vector<Tensor> foreach_norm_scalar_kernel(
    const std::vector<Tensor>& self, const Scalar& ord, std::optional<DType> dtype) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && list_ok(self)) {
        std::vector<Tensor> out;
        out.reserve(self.size());
        for (const auto& t : self) {
            const DType dt = resolve_dtype(dtype.value_or(t.dtype()), t.dtype());
            out.push_back(make_like_device(t, {}, dt));
        }
        ListViews out_v(out, true), in_v(self, false);
        const topsatenDataType_t dt_enum =
            dtype.has_value() ? dtype_of(*dtype) : TOPSATEN_DATA_NONE;
        if (ok(topsatenForeachNorm(out_v.views, in_v.views,
                                   scalar_of(ord.toDouble(), ScalarType::Float32),
                                   dt_enum, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"_foreach_norm.Scalar",
                                sig::_foreach_norm__Scalar>(self, ord, dtype);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuForeachKernels) {
    m.impl("_amp_foreach_non_finite_check_and_unscale_",
           static_cast<sig::_amp_foreach_non_finite_check_and_unscale_*>(
               &amp_foreach_unscale_kernel));
    m.impl("_amp_update_scale_",
           static_cast<sig::_amp_update_scale_*>(&amp_update_scale_kernel));

#define REG_FOREACH_UNARY(NAME)                                                          \
    m.impl("_foreach_" #NAME, static_cast<sig::_foreach_##NAME*>(&foreach_##NAME##_kernel)); \
    m.impl("_foreach_" #NAME "_",                                                        \
           static_cast<sig::_foreach_##NAME##_*>(&foreach_##NAME##_inplace_kernel))

    REG_FOREACH_UNARY(abs);
    REG_FOREACH_UNARY(acos);
    REG_FOREACH_UNARY(asin);
    REG_FOREACH_UNARY(atan);
    REG_FOREACH_UNARY(ceil);
    REG_FOREACH_UNARY(cos);
    REG_FOREACH_UNARY(cosh);
    REG_FOREACH_UNARY(erf);
    REG_FOREACH_UNARY(erfc);
    REG_FOREACH_UNARY(exp);
    REG_FOREACH_UNARY(expm1);
    REG_FOREACH_UNARY(floor);
    REG_FOREACH_UNARY(log2);
    REG_FOREACH_UNARY(sqrt);
#undef REG_FOREACH_UNARY

#define REG_FOREACH_BIN(NAME)                                                            \
    m.impl("_foreach_" #NAME ".Scalar",                                                  \
           static_cast<sig::_foreach_##NAME##__Scalar*>(&foreach_##NAME##_scalar_kernel)); \
    m.impl("_foreach_" #NAME "_.Scalar",                                                 \
           static_cast<sig::_foreach_##NAME##___Scalar*>(&foreach_##NAME##_scalar_inplace_kernel)); \
    m.impl("_foreach_" #NAME ".List",                                                    \
           static_cast<sig::_foreach_##NAME##__List*>(&foreach_##NAME##_list_kernel));   \
    m.impl("_foreach_" #NAME "_.List",                                                   \
           static_cast<sig::_foreach_##NAME##___List*>(&foreach_##NAME##_list_inplace_kernel)); \
    m.impl("_foreach_" #NAME ".ScalarList",                                              \
           static_cast<sig::_foreach_##NAME##__ScalarList*>(&foreach_##NAME##_scalarlist_kernel)); \
    m.impl("_foreach_" #NAME "_.ScalarList",                                             \
           static_cast<sig::_foreach_##NAME##___ScalarList*>(&foreach_##NAME##_scalarlist_inplace_kernel))

    REG_FOREACH_BIN(add);
    REG_FOREACH_BIN(sub);
    REG_FOREACH_BIN(mul);
    REG_FOREACH_BIN(div);
    REG_FOREACH_BIN(clamp_min);
    REG_FOREACH_BIN(clamp_max);
    REG_FOREACH_BIN(maximum);
    REG_FOREACH_BIN(minimum);
#undef REG_FOREACH_BIN

    m.impl("_foreach_addcmul.Scalar",
           static_cast<sig::_foreach_addcmul__Scalar*>(&foreach_addcmul_scalar_kernel));
    m.impl("_foreach_addcmul_.Scalar",
           static_cast<sig::_foreach_addcmul___Scalar*>(&foreach_addcmul_scalar_inplace_kernel));
    m.impl("_foreach_addcdiv.Scalar",
           static_cast<sig::_foreach_addcdiv__Scalar*>(&foreach_addcdiv_scalar_kernel));
    m.impl("_foreach_addcdiv_.Scalar",
           static_cast<sig::_foreach_addcdiv___Scalar*>(&foreach_addcdiv_scalar_inplace_kernel));
    m.impl("_foreach_lerp.Scalar",
           static_cast<sig::_foreach_lerp__Scalar*>(&foreach_lerp_scalar_kernel));
    m.impl("_foreach_lerp_.Scalar",
           static_cast<sig::_foreach_lerp___Scalar*>(&foreach_lerp_scalar_inplace_kernel));
    m.impl("_foreach_norm.Scalar",
           static_cast<sig::_foreach_norm__Scalar*>(&foreach_norm_scalar_kernel));
}

} // namespace gcu
} // namespace tensorplay
