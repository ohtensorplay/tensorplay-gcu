// Statistical, boolean reduction and linear-algebra vector kernels on the vendor library.

#include <algorithm>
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

std::vector<int64_t> normalize_dims(const Tensor& self,
                                    const std::optional<std::vector<int64_t>>& dims) {
    const int64_t rank = self.dim();
    std::vector<int64_t> result;
    if (!dims.has_value() || dims->empty()) {
        result.reserve(static_cast<size_t>(rank));
        for (int64_t i = 0; i < rank; ++i) result.push_back(i);
        return result;
    }
    for (int64_t d : *dims) {
        if (d < 0) d += rank;
        if (d >= 0 && d < rank &&
            std::find(result.begin(), result.end(), d) == result.end()) {
            result.push_back(d);
        }
    }
    return result;
}

std::vector<int64_t> reduced_shape(const Tensor& self,
                                   const std::vector<int64_t>& dims, bool keepdim) {
    std::vector<int64_t> out;
    for (int64_t i = 0; i < self.dim(); ++i) {
        const bool is_reduced =
            std::find(dims.begin(), dims.end(), i) != dims.end();
        if (is_reduced) {
            if (keepdim) out.push_back(1);
        } else {
            out.push_back(self.sizes()[i]);
        }
    }
    return out;
}
#endif

Tensor any_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, {}, ScalarType::Bool);
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenAny(out_v, in_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"any", sig::any>(self);
}

Tensor any_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() > 0) {
        int64_t d = dim < 0 ? dim + self.dim() : dim;
        if (d >= 0 && d < self.dim()) {
            Tensor in_c = ensure_dense(self);
            Tensor out = make_like_device(in_c, reduced_shape(in_c, {d}, keepdim),
                                          ScalarType::Bool);
            TensorView out_v(out), in_v(in_c);
            if (ok(topsatenAny(out_v, in_v, d, keepdim, vendor::stream()))) return out;
        }
    }
#endif
    return cpu_fallback::kernel<"any.dim", sig::any__dim>(self, dim, keepdim);
}

Tensor all_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, {}, ScalarType::Bool);
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenAll(out_v, in_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"all", sig::all>(self);
}

Tensor all_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() > 0) {
        int64_t d = dim < 0 ? dim + self.dim() : dim;
        if (d >= 0 && d < self.dim()) {
            Tensor in_c = ensure_dense(self);
            Tensor out = make_like_device(in_c, reduced_shape(in_c, {d}, keepdim),
                                          ScalarType::Bool);
            TensorView out_v(out), in_v(in_c);
            if (ok(topsatenAll(out_v, in_v, d, keepdim, vendor::stream()))) return out;
        }
    }
#endif
    return cpu_fallback::kernel<"all.dim", sig::all__dim>(self, dim, keepdim);
}

Tensor max_all_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, {}, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenMax(out_v, in_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"max", sig::max>(self);
}

std::tuple<Tensor, Tensor> max_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() > 0) {
        int64_t d = dim < 0 ? dim + self.dim() : dim;
        if (d >= 0 && d < self.dim()) {
            Tensor in_c = ensure_dense(self);
            const auto out_shape = reduced_shape(in_c, {d}, keepdim);
            Tensor values = make_like_device(in_c, out_shape, in_c.dtype());
            const DType idx_dt = is_gcu300() ? ScalarType::Int32 : ScalarType::Int64;
            Tensor indices = make_like_device(in_c, out_shape, idx_dt);
            TensorView val_v(values), idx_v(indices), in_v(in_c);
            if (ok(topsatenMax(val_v, idx_v, in_v, static_cast<int32_t>(d), keepdim, vendor::stream()))) {
                return std::make_tuple(values, is_gcu300() ? to_int64_index(indices) : indices);
            }
        }
    }
#endif
    return cpu_fallback::kernel<"max.dim", sig::max__dim>(self, dim, keepdim);
}

Tensor min_all_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, {}, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenMin(out_v, in_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"min", sig::min>(self);
}

std::tuple<Tensor, Tensor> min_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() > 0) {
        int64_t d = dim < 0 ? dim + self.dim() : dim;
        if (d >= 0 && d < self.dim()) {
            Tensor in_c = ensure_dense(self);
            const auto out_shape = reduced_shape(in_c, {d}, keepdim);
            Tensor values = make_like_device(in_c, out_shape, in_c.dtype());
            const DType idx_dt = is_gcu300() ? ScalarType::Int32 : ScalarType::Int64;
            Tensor indices = make_like_device(in_c, out_shape, idx_dt);
            TensorView val_v(values), idx_v(indices), in_v(in_c);
            if (ok(topsatenMin(val_v, idx_v, in_v, static_cast<int32_t>(d), keepdim, vendor::stream()))) {
                return std::make_tuple(values, is_gcu300() ? to_int64_index(indices) : indices);
            }
        }
    }
#endif
    return cpu_fallback::kernel<"min.dim", sig::min__dim>(self, dim, keepdim);
}

std::tuple<Tensor, Tensor> aminmax_kernel(const Tensor& self,
                                          const std::vector<int64_t>& dim,
                                          bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        if (dim.empty()) {
            Tensor lo = make_like_device(in_c, {}, in_c.dtype());
            Tensor hi = make_like_device(in_c, {}, in_c.dtype());
            TensorView lo_v(lo), hi_v(hi), in_v(in_c);
            if (ok(topsatenAminmax(lo_v, hi_v, in_v, vendor::stream()))) return std::make_tuple(lo, hi);
        } else {
            auto dims = normalize_dims(in_c, dim);
            const auto out_shape = reduced_shape(in_c, dims, keepdim);
            Tensor lo = make_like_device(in_c, out_shape, in_c.dtype());
            Tensor hi = make_like_device(in_c, out_shape, in_c.dtype());
            TensorView lo_v(lo), hi_v(hi), in_v(in_c);
            if (ok(topsatenAminmax(lo_v, hi_v, in_v, size_of(dims), keepdim, vendor::stream()))) {
                return std::make_tuple(lo, hi);
            }
        }
    }
#endif
    return cpu_fallback::kernel<"aminmax", sig::aminmax>(self, dim, keepdim);
}

Tensor var_correction_kernel(const Tensor& self,
                             const std::optional<std::vector<int64_t>>& dim,
                             const std::optional<Scalar>& correction, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        auto dims = normalize_dims(in_c, dim);
        const auto out_shape = reduced_shape(in_c, dims, keepdim);
        Tensor out = make_like_device(in_c, out_shape, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        const double corr = correction.has_value() ? correction->toDouble() : 1.0;
        if (ok(topsatenVar(out_v, in_v, size_of(dims),
                           scalar_of(corr, ScalarType::Float32), keepdim, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"var.correction", sig::var__correction>(
        self, dim, correction, keepdim);
}

Tensor var_kernel(const Tensor& self, int64_t correction) {
    return var_correction_kernel(self, std::nullopt, Scalar(correction), false);
}

Tensor var_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                      int64_t correction, bool keepdim) {
    return var_correction_kernel(self, dim, Scalar(correction), keepdim);
}

Tensor std_correction_kernel(const Tensor& self,
                             const std::optional<std::vector<int64_t>>& dim,
                             const std::optional<Scalar>& correction, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        auto dims = normalize_dims(in_c, dim);
        const auto out_shape = reduced_shape(in_c, dims, keepdim);
        Tensor out = make_like_device(in_c, out_shape, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        const double corr = correction.has_value() ? correction->toDouble() : 1.0;
        if (ok(topsatenStd(out_v, in_v, size_of(dims),
                           scalar_of(corr, ScalarType::Float32), keepdim, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"std.correction", sig::std__correction>(
        self, dim, correction, keepdim);
}

Tensor std_kernel(const Tensor& self, int64_t correction) {
    return std_correction_kernel(self, std::nullopt, Scalar(correction), false);
}

Tensor std_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                      int64_t correction, bool keepdim) {
    return std_correction_kernel(self, dim, Scalar(correction), keepdim);
}

std::tuple<Tensor, Tensor> var_mean_correction_kernel(
    const Tensor& self, const std::optional<std::vector<int64_t>>& dim,
    const std::optional<Scalar>& correction, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        auto dims = normalize_dims(in_c, dim);
        const auto out_shape = reduced_shape(in_c, dims, keepdim);
        Tensor v = make_like_device(in_c, out_shape, in_c.dtype());
        Tensor m = make_like_device(in_c, out_shape, in_c.dtype());
        TensorView v_v(v), m_v(m), in_v(in_c);
        const double corr = correction.has_value() ? correction->toDouble() : 1.0;
        auto outs = std::forward_as_tuple(
            static_cast<topsatenTensor&>(v_v),
            static_cast<topsatenTensor&>(m_v));
        if (ok(topsatenVarMean(outs, in_v, size_of(dims),
                               scalar_of(corr, ScalarType::Float32), keepdim, vendor::stream()))) {
            return std::make_tuple(v, m);
        }
    }
#endif
    return cpu_fallback::kernel<"var_mean.correction", sig::var_mean__correction>(
        self, dim, correction, keepdim);
}

std::tuple<Tensor, Tensor> std_mean_correction_kernel(
    const Tensor& self, const std::optional<std::vector<int64_t>>& dim,
    const std::optional<Scalar>& correction, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        auto dims = normalize_dims(in_c, dim);
        const auto out_shape = reduced_shape(in_c, dims, keepdim);
        Tensor s = make_like_device(in_c, out_shape, in_c.dtype());
        Tensor m = make_like_device(in_c, out_shape, in_c.dtype());
        TensorView s_v(s), m_v(m), in_v(in_c);
        const double corr = correction.has_value() ? correction->toDouble() : 1.0;
        if (ok(topsatenStdMean(s_v, m_v, in_v, size_of(dims),
                               scalar_of(corr, ScalarType::Float32), keepdim, vendor::stream()))) {
            return std::make_tuple(s, m);
        }
    }
#endif
    return cpu_fallback::kernel<"std_mean.correction", sig::std_mean__correction>(
        self, dim, correction, keepdim);
}

Tensor nansum_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        auto dims = normalize_dims(in_c, dim);
        const auto out_shape = reduced_shape(in_c, dims, keepdim);
        Tensor out = make_like_device(in_c, out_shape, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenNansum(out_v, in_v, size_of(dims), keepdim, dtype_of(out), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"nansum", sig::nansum>(self, dim, keepdim);
}

Tensor median_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, {}, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenMedian(out_v, in_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"median", sig::median>(self);
}

std::tuple<Tensor, Tensor> median_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() > 0) {
        int64_t d = dim < 0 ? dim + self.dim() : dim;
        if (d >= 0 && d < self.dim()) {
            Tensor in_c = ensure_dense(self);
            const auto out_shape = reduced_shape(in_c, {d}, keepdim);
            Tensor values = make_like_device(in_c, out_shape, in_c.dtype());
            const DType idx_dt = is_gcu300() ? ScalarType::Int32 : ScalarType::Int64;
            Tensor indices = make_like_device(in_c, out_shape, idx_dt);
            TensorView val_v(values), idx_v(indices), in_v(in_c);
            auto outs = std::forward_as_tuple(
                static_cast<topsatenTensor&>(val_v),
                static_cast<topsatenTensor&>(idx_v));
            if (ok(topsatenMedian(outs, in_v, d, keepdim, vendor::stream()))) {
                return std::make_tuple(values, is_gcu300() ? to_int64_index(indices) : indices);
            }
        }
    }
#endif
    return cpu_fallback::kernel<"median.dim", sig::median__dim>(self, dim, keepdim);
}

Tensor nanmedian_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, {}, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenNanmedian(out_v, in_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"nanmedian", sig::nanmedian>(self);
}

std::tuple<Tensor, Tensor> nanmedian_dim_kernel(const Tensor& self, int64_t dim,
                                                bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() > 0) {
        int64_t d = dim < 0 ? dim + self.dim() : dim;
        if (d >= 0 && d < self.dim()) {
            Tensor in_c = ensure_dense(self);
            const auto out_shape = reduced_shape(in_c, {d}, keepdim);
            Tensor values = make_like_device(in_c, out_shape, in_c.dtype());
            const DType idx_dt = is_gcu300() ? ScalarType::Int32 : ScalarType::Int64;
            Tensor indices = make_like_device(in_c, out_shape, idx_dt);
            TensorView val_v(values), idx_v(indices), in_v(in_c);
            auto outs = std::forward_as_tuple(
                static_cast<topsatenTensor&>(val_v),
                static_cast<topsatenTensor&>(idx_v));
            if (ok(topsatenNanmedian(outs, in_v, d, keepdim, vendor::stream()))) {
                return std::make_tuple(values, is_gcu300() ? to_int64_index(indices) : indices);
            }
        }
    }
#endif
    return cpu_fallback::kernel<"nanmedian.dim", sig::nanmedian__dim>(self, dim, keepdim);
}

std::tuple<Tensor, Tensor> kthvalue_kernel(const Tensor& self, int64_t k, int64_t dim,
                                           bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() > 0) {
        int64_t d = dim < 0 ? dim + self.dim() : dim;
        if (d >= 0 && d < self.dim()) {
            Tensor in_c = ensure_dense(self);
            const auto out_shape = reduced_shape(in_c, {d}, keepdim);
            Tensor values = make_like_device(in_c, out_shape, in_c.dtype());
            const DType idx_dt = is_gcu300() ? ScalarType::Int32 : ScalarType::Int64;
            Tensor indices = make_like_device(in_c, out_shape, idx_dt);
            TensorView val_v(values), idx_v(indices), in_v(in_c);
            auto outs = std::forward_as_tuple(
                static_cast<topsatenTensor&>(val_v),
                static_cast<topsatenTensor&>(idx_v));
            if (ok(topsatenKthvalue(outs, in_v, k, d, keepdim, vendor::stream()))) {
                return std::make_tuple(values, is_gcu300() ? to_int64_index(indices) : indices);
            }
        }
    }
#endif
    return cpu_fallback::kernel<"kthvalue", sig::kthvalue>(self, k, dim, keepdim);
}

Tensor count_nonzero_kernel(const Tensor& self, const std::vector<int64_t>& dim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        auto dims = normalize_dims(in_c, dim);
        const auto out_shape = reduced_shape(in_c, dims, false);
        const DType out_dt = is_gcu300() ? ScalarType::Int32 : ScalarType::Int64;
        Tensor out = make_like_device(in_c, out_shape, out_dt);
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenCountNonzero(out_v, in_v, size_of(dims), vendor::stream()))) {
            return is_gcu300() ? to_int64_index(out) : out;
        }
    }
#endif
    return cpu_fallback::kernel<"count_nonzero.dim_IntList",
                                sig::count_nonzero__dim_IntList>(self, dim);
}

bool equal_kernel(const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (self.sizes().vec() != other.sizes().vec() || self.dtype() != other.dtype()) {
        return false;
    }
    if (direct_launches_enabled() && supported(self) && supported(other)) {
        Tensor a_c = ensure_dense(self);
        Tensor b_c = ensure_dense(other);
        TensorView a_v(a_c), b_v(b_c);
        bool eq = false;
        if (ok(topsatenEqual(eq, a_v, b_v, vendor::stream()))) return eq;
    }
#endif
    return cpu_fallback::kernel<"equal", sig::equal>(self, other);
}

Tensor trace_kernel(const Tensor& self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 2) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, {}, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenTrace(out_v, in_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"trace", sig::trace>(self);
}

Tensor linalg_vector_norm_kernel(const Tensor& self, const Scalar& ord,
                                 const std::optional<std::vector<int64_t>>& dim,
                                 bool keepdim, std::optional<DType> dtype) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self)) {
        Tensor in_c = ensure_dense(self);
        auto dims = normalize_dims(in_c, dim);
        const auto out_shape = reduced_shape(in_c, dims, keepdim);
        const DType out_dt = resolve_dtype(dtype.value_or(in_c.dtype()), in_c.dtype());
        Tensor out = make_like_device(in_c, out_shape, out_dt);
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenLinalgVectorNorm(out_v, in_v,
                                        scalar_of(ord.toDouble(), ScalarType::Float32),
                                        size_of(dims), keepdim, dtype_of(out_dt), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"linalg_vector_norm", sig::linalg_vector_norm>(
        self, ord, dim, keepdim, dtype);
}

Tensor linalg_cross_kernel(const Tensor& self, const Tensor& other, int64_t dim) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(other)) {
        Tensor a_c = ensure_dense(self);
        Tensor b_c = ensure_dense(other);
        const auto shape = broadcast_sizes(a_c.sizes().vec(), b_c.sizes().vec());
        Tensor out = make_like_device(a_c, shape, a_c.dtype());
        TensorView out_v(out), a_v(a_c), b_v(b_c);
        if (ok(topsatenLinalgCross(out_v, a_v, b_v, dim, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"linalg_cross", sig::linalg_cross>(self, other, dim);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuStatsKernels) {
    m.impl("any", static_cast<sig::any*>(&any_kernel));
    m.impl("any.dim", static_cast<sig::any__dim*>(&any_dim_kernel));
    m.impl("all", static_cast<sig::all*>(&all_kernel));
    m.impl("all.dim", static_cast<sig::all__dim*>(&all_dim_kernel));
    m.impl("max", static_cast<sig::max*>(&max_all_kernel));
    m.impl("max.dim", static_cast<sig::max__dim*>(&max_dim_kernel));
    m.impl("min", static_cast<sig::min*>(&min_all_kernel));
    m.impl("min.dim", static_cast<sig::min__dim*>(&min_dim_kernel));
    m.impl("aminmax", static_cast<sig::aminmax*>(&aminmax_kernel));
    m.impl("var", static_cast<sig::var*>(&var_kernel));
    m.impl("var.dim", static_cast<sig::var__dim*>(&var_dim_kernel));
    m.impl("var.correction", static_cast<sig::var__correction*>(&var_correction_kernel));
    m.impl("std", static_cast<sig::std*>(&std_kernel));
    m.impl("std.dim", static_cast<sig::std__dim*>(&std_dim_kernel));
    m.impl("std.correction", static_cast<sig::std__correction*>(&std_correction_kernel));
    m.impl("var_mean.correction",
           static_cast<sig::var_mean__correction*>(&var_mean_correction_kernel));
    m.impl("std_mean.correction",
           static_cast<sig::std_mean__correction*>(&std_mean_correction_kernel));
    m.impl("nansum", static_cast<sig::nansum*>(&nansum_kernel));
    m.impl("median", static_cast<sig::median*>(&median_kernel));
    m.impl("median.dim", static_cast<sig::median__dim*>(&median_dim_kernel));
    m.impl("nanmedian", static_cast<sig::nanmedian*>(&nanmedian_kernel));
    m.impl("nanmedian.dim", static_cast<sig::nanmedian__dim*>(&nanmedian_dim_kernel));
    m.impl("kthvalue", static_cast<sig::kthvalue*>(&kthvalue_kernel));
    m.impl("count_nonzero", static_cast<sig::count_nonzero*>(&count_nonzero_kernel));
    m.impl("count_nonzero.dim_IntList",
           static_cast<sig::count_nonzero__dim_IntList*>(&count_nonzero_kernel));
    m.impl("equal", static_cast<sig::equal*>(&equal_kernel));
    m.impl("trace", static_cast<sig::trace*>(&trace_kernel));
    m.impl("linalg_vector_norm",
           static_cast<sig::linalg_vector_norm*>(&linalg_vector_norm_kernel));
    m.impl("linalg_cross", static_cast<sig::linalg_cross*>(&linalg_cross_kernel));
}

} // namespace gcu
} // namespace tensorplay
