// Tensor creation, triangular, indexing, scatter, search and histogram kernels
// dispatched directly to the vendor operator library.

#include <cmath>
#include <optional>
#include <string>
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

Tensor alloc_device(const std::vector<int64_t>& sizes, DType dtype,
                    std::optional<Device> device) {
    const int idx = device.has_value() ? index_of(*device) : current_device();
    const size_t bytes = static_cast<size_t>(numel_of(sizes)) * elementSize(dtype);
    Storage storage(bytes, &CachingAllocator::instance(),
                    Device(DeviceType::PrivateUse1, idx));
    return Tensor(std::move(storage), sizes, dtype);
}
#endif

Tensor arange_start_step_impl(const Scalar& start, const Scalar& end, const Scalar& step,
                              DType dtype, std::optional<Device> device) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled()) {
        const double s = start.toDouble();
        const double e = end.toDouble();
        const double st = step.toDouble();
        if (st != 0.0) {
            const int64_t n = static_cast<int64_t>(std::ceil((e - s) / st));
            if (n >= 0) {
                const DType target_dt = resolve_dtype(dtype, ScalarType::Int64);
                const bool narrow = is_gcu300() && target_dt == ScalarType::Int64;
                const DType run_dt = narrow ? ScalarType::Int32 : target_dt;
                if (dtype_of(run_dt) != TOPSATEN_DATA_NONE) {
                    Tensor out = alloc_device({n}, run_dt, device);
                    if (n == 0) return narrow ? to_int64_index(out) : out;
                    TensorView out_v(out);
                    if (ok(topsatenArange(out_v, scalar_of(s, run_dt), scalar_of(e, run_dt),
                                          scalar_of(st, run_dt), dtype_of(run_dt),
                                          TOPSATEN_LAYOUT_STRIDED, false, vendor::stream()))) {
                        return narrow ? to_int64_index(out) : out;
                    }
                }
            }
        }
    }
#endif
    return cpu_fallback::kernel<"arange", sig::arange>(start, end, step, dtype, device);
}

Tensor arange_kernel(const Scalar& start, const Scalar& end, const Scalar& step,
                     DType dtype, std::optional<Device> device) {
    return arange_start_step_impl(start, end, step, dtype, device);
}

Tensor arange_end_kernel(const Scalar& end, DType dtype, std::optional<Device> device) {
    return arange_start_step_impl(Scalar(0), end, Scalar(1), dtype, device);
}

Tensor arange_start_kernel(const Scalar& start, const Scalar& end,
                           std::optional<DType> dtype, std::optional<int64_t>,
                           std::optional<Device> device, std::optional<bool>) {
    const DType dt = dtype.value_or(ScalarType::Int64);
    return arange_start_step_impl(start, end, Scalar(1), dt, device);
}

Tensor arange_start_step_kernel(const Scalar& start, const Scalar& end, const Scalar& step,
                                std::optional<DType> dtype, std::optional<int64_t>,
                                std::optional<Device> device, std::optional<bool>) {
    const DType dt = dtype.value_or(ScalarType::Int64);
    return arange_start_step_impl(start, end, step, dt, device);
}

Tensor linspace_kernel(const Scalar& start, const Scalar& end, int64_t steps,
                       DType dtype, std::optional<Device> device) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && steps >= 0) {
        const DType dt = resolve_dtype(dtype, ScalarType::Float32);
        if (dtype_of(dt) != TOPSATEN_DATA_NONE) {
            Tensor out = alloc_device({steps}, dt, device);
            if (steps == 0) return out;
            TensorView out_v(out);
            if (ok(topsatenLinspace(out_v, scalar_of(start.toDouble(), dt),
                                    scalar_of(end.toDouble(), dt), steps, vendor::stream()))) {
                return out;
            }
        }
    }
#endif
    return cpu_fallback::kernel<"linspace", sig::linspace>(start, end, steps, dtype, device);
}

Tensor logspace_kernel(const Scalar& start, const Scalar& end, int64_t steps,
                       double base, DType dtype, std::optional<Device> device) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && steps >= 0) {
        const DType dt = resolve_dtype(dtype, ScalarType::Float32);
        if (dtype_of(dt) != TOPSATEN_DATA_NONE) {
            Tensor out = alloc_device({steps}, dt, device);
            if (steps == 0) return out;
            TensorView out_v(out);
            if (ok(topsatenLogspace(out_v, scalar_of(start.toDouble(), dt),
                                    scalar_of(end.toDouble(), dt), steps, base, vendor::stream()))) {
                return out;
            }
        }
    }
#endif
    return cpu_fallback::kernel<"logspace", sig::logspace>(
        start, end, steps, base, dtype, device);
}

Tensor eye_kernel(int64_t n, int64_t m, DType dtype, std::optional<Device> device) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && n >= 0 && m >= 0) {
        const int64_t cols = m == 0 ? n : m;
        const DType dt = resolve_dtype(dtype, ScalarType::Float32);
        if (dtype_of(dt) != TOPSATEN_DATA_NONE) {
            Tensor out = alloc_device({n, cols}, dt, device);
            if (n == 0 || cols == 0) return out;
            TensorView out_v(out);
            if (ok(topsatenEye(out_v, static_cast<int32_t>(n), static_cast<int32_t>(cols), vendor::stream()))) {
                return out;
            }
        }
    }
#endif
    return cpu_fallback::kernel<"eye", sig::eye>(n, m, dtype, device);
}

Tensor eye_m_kernel(int64_t n, int64_t m, std::optional<DType> dtype, std::optional<int64_t>,
                    std::optional<Device> device, std::optional<bool>) {
    return eye_kernel(n, m, dtype.value_or(ScalarType::Float32), device);
}

Tensor tril_kernel(const Tensor& self, int64_t diagonal) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() >= 2) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenTril(out_v, in_v, diagonal, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"tril", sig::tril>(self, diagonal);
}

Tensor triu_kernel(const Tensor& self, int64_t diagonal) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() >= 2) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenTriu(out_v, in_v, diagonal, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"triu", sig::triu>(self, diagonal);
}

Tensor& masked_scatter_kernel(Tensor& self, const Tensor& mask, const Tensor& source) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(mask) &&
        supported(source) && self.is_contiguous()) {
        Tensor m_c = ensure_dense(mask);
        Tensor s_c = ensure_dense(source);
        TensorView self_v(self), m_v(m_c), s_v(s_c);
        if (ok(topsatenMaskedScatter(self_v, self_v, m_v, s_v, vendor::stream()))) return self;
    }
#endif
    return cpu_fallback::kernel<"masked_scatter_", sig::masked_scatter_>(self, mask, source);
}

Tensor index_add_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                        const Tensor& source) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(source)) {
        Tensor s_c = ensure_dense(self);
        Tensor src_c = ensure_dense(source);
        Tensor idx_c = is_gcu300() ? to_int32_index(index) : ensure_dense(index);
        Tensor out = make_like_device(s_c, s_c.sizes().vec(), s_c.dtype());
        TensorView out_v(out), s_v(s_c), idx_v(idx_c), src_v(src_c);
        if (ok(topsatenIndexAdd(out_v, s_v, dim, idx_v, src_v,
                                scalar_of(1.0, s_c.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"index_add", sig::index_add>(self, dim, index, source);
}

Tensor& index_fill_scalar_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                 const Scalar& value) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.is_contiguous()) {
        Tensor idx_c = is_gcu300() ? to_int32_index(index) : ensure_dense(index);
        TensorView self_v(self), idx_v(idx_c);
        if (ok(topsatenIndexFill(self_v, self_v, dim, idx_v,
                                 scalar_of(value.toDouble(), self.dtype()), vendor::stream()))) {
            return self;
        }
    }
#endif
    return cpu_fallback::kernel<"index_fill_.int_Scalar",
                                sig::index_fill___int_Scalar>(self, dim, index, value);
}

Tensor index_reduce_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                           const Tensor& source, const std::string& reduce,
                           bool include_self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(source)) {
        Tensor s_c = ensure_dense(self);
        Tensor src_c = ensure_dense(source);
        Tensor idx_c = is_gcu300() ? to_int32_index(index) : ensure_dense(index);
        Tensor out = make_like_device(s_c, s_c.sizes().vec(), s_c.dtype());
        TensorView out_v(out), s_v(s_c), idx_v(idx_c), src_v(src_c);
        if (ok(topsatenIndexReduce(out_v, s_v, dim, idx_v, src_v, reduce.c_str(),
                                   include_self, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"index_reduce", sig::index_reduce>(
        self, dim, index, source, reduce, include_self);
}

Tensor scatter_add_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                          const Tensor& src) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(src)) {
        Tensor s_c = ensure_dense(self);
        Tensor src_c = ensure_dense(src);
        Tensor idx_c = is_gcu300() ? to_int32_index(index) : ensure_dense(index);
        Tensor out = make_like_device(s_c, s_c.sizes().vec(), s_c.dtype());
        TensorView out_v(out), s_v(s_c), idx_v(idx_c), src_v(src_c);
        if (ok(topsatenScatterAdd(out_v, s_v, dim, idx_v, src_v, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"scatter_add", sig::scatter_add>(self, dim, index, src);
}

Tensor scatter_reduce_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                             const Tensor& src, const std::string& reduce,
                             bool include_self) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(src)) {
        Tensor s_c = ensure_dense(self);
        Tensor src_c = ensure_dense(src);
        Tensor idx_c = is_gcu300() ? to_int32_index(index) : ensure_dense(index);
        Tensor out = make_like_device(s_c, s_c.sizes().vec(), s_c.dtype());
        TensorView out_v(out), s_v(s_c), idx_v(idx_c), src_v(src_c);
        if (ok(topsatenScatterReduce(out_v, s_v, dim, idx_v, src_v, reduce.c_str(),
                                     include_self, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"scatter_reduce.two", sig::scatter_reduce__two>(
        self, dim, index, src, reduce, include_self);
}

Tensor argsort_stable_kernel(const Tensor& self, bool stable, int64_t dim, bool descending) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() > 0) {
        int64_t d = dim < 0 ? dim + self.dim() : dim;
        if (d >= 0 && d < self.dim()) {
            Tensor in_c = ensure_dense(self);
            Tensor sorted = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
            const DType idx_dt = is_gcu300() ? ScalarType::Int32 : ScalarType::Int64;
            Tensor idx = make_like_device(in_c, in_c.sizes().vec(), idx_dt);
            TensorView s_v(sorted), i_v(idx), in_v(in_c);
            if (ok(topsatenSort(s_v, i_v, in_v, stable, static_cast<int32_t>(d), descending, vendor::stream()))) {
                return is_gcu300() ? to_int64_index(idx) : idx;
            }
        }
    }
#endif
    return cpu_fallback::kernel<"argsort.stable", sig::argsort__stable>(
        self, stable, dim, descending);
}

Tensor argsort_kernel(const Tensor& self, int64_t dim, bool descending) {
    return argsort_stable_kernel(self, false, dim, descending);
}

Tensor repeat_interleave_int_kernel(const Tensor& self, int64_t repeats,
                                    std::optional<int64_t> dim,
                                    std::optional<int64_t> output_size) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && repeats >= 0) {
        Tensor in_c = ensure_dense(self);
        std::vector<int64_t> out_sizes;
        topsatenScalar_t dim_s{TOPSATEN_DATA_NONE, {}};
        topsatenScalar_t out_s{TOPSATEN_DATA_NONE, {}};
        if (dim.has_value()) {
            int64_t d = *dim < 0 ? *dim + in_c.dim() : *dim;
            if (d < 0 || d >= in_c.dim()) {
                return cpu_fallback::kernel<"repeat_interleave.self_int",
                                            sig::repeat_interleave__self_int>(
                    self, repeats, dim, output_size);
            }
            out_sizes = in_c.sizes().vec();
            out_sizes[d] = output_size.value_or(out_sizes[d] * repeats);
            dim_s = scalar_of(static_cast<double>(d), ScalarType::Int64);
        } else {
            out_sizes = {output_size.value_or(in_c.numel() * repeats)};
        }
        if (output_size.has_value()) {
            out_s = scalar_of(static_cast<double>(*output_size), ScalarType::Int64);
        }
        Tensor out = make_like_device(in_c, out_sizes, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenRepeatInterleave(out_v, in_v, repeats, dim_s, out_s, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"repeat_interleave.self_int",
                                sig::repeat_interleave__self_int>(
        self, repeats, dim, output_size);
}

Tensor bucketize_tensor_kernel(const Tensor& self, const Tensor& boundaries,
                               bool out_int32, bool right) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && supported(boundaries)) {
        Tensor s_c = ensure_dense(self);
        Tensor b_c = ensure_dense(boundaries);
        const bool narrow = !out_int32 && is_gcu300();
        const DType out_dt = (out_int32 || narrow) ? ScalarType::Int32 : ScalarType::Int64;
        Tensor out = make_like_device(s_c, s_c.sizes().vec(), out_dt);
        TensorView out_v(out), s_v(s_c), b_v(b_c);
        if (ok(topsatenBucketize(out_v, s_v, b_v, out_int32 || narrow, right, vendor::stream()))) {
            return narrow ? to_int64_index(out) : out;
        }
    }
#endif
    return cpu_fallback::kernel<"bucketize.Tensor", sig::bucketize__Tensor>(
        self, boundaries, out_int32, right);
}

Tensor isin_tensor_tensor_kernel(const Tensor& elements, const Tensor& test_elements,
                                 bool assume_unique, bool invert) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(elements) && supported(test_elements)) {
        Tensor e_c = ensure_dense(elements);
        Tensor t_c = ensure_dense(test_elements);
        if (is_gcu300() && e_c.dtype() == ScalarType::Int64 &&
            t_c.dtype() == ScalarType::Int64) {
            e_c = to_int32_index(e_c);
            t_c = to_int32_index(t_c);
        }
        Tensor out = make_like_device(e_c, e_c.sizes().vec(), ScalarType::Bool);
        TensorView out_v(out), e_v(e_c), t_v(t_c);
        if (ok(topsatenIsin(out_v, e_v, t_v, assume_unique, invert, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"isin.Tensor_Tensor", sig::isin__Tensor_Tensor>(
        elements, test_elements, assume_unique, invert);
}

Tensor isin_tensor_scalar_kernel(const Tensor& elements, const Scalar& test_element,
                                 bool assume_unique, bool invert) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(elements)) {
        Tensor e_c = ensure_dense(elements);
        if (is_gcu300() && e_c.dtype() == ScalarType::Int64) e_c = to_int32_index(e_c);
        Tensor out = make_like_device(e_c, e_c.sizes().vec(), ScalarType::Bool);
        TensorView out_v(out), e_v(e_c);
        if (ok(topsatenIsin(out_v, e_v, scalar_of(test_element.toDouble(), e_c.dtype()),
                            assume_unique, invert, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"isin.Tensor_Scalar", sig::isin__Tensor_Scalar>(
        elements, test_element, assume_unique, invert);
}

Tensor histc_kernel(const Tensor& self, int64_t bins, const Scalar& min, const Scalar& max) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && bins > 0) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, {bins}, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenHistc(out_v, in_v, bins,
                             scalar_of(min.toDouble(), in_c.dtype()),
                             scalar_of(max.toDouble(), in_c.dtype()), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"histc", sig::histc>(self, bins, min, max);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuIndexingShapeKernels) {
    m.impl("arange", static_cast<sig::arange*>(&arange_kernel));
    m.impl("arange.end", static_cast<sig::arange__end*>(&arange_end_kernel));
    m.impl("arange.start", static_cast<sig::arange__start*>(&arange_start_kernel));
    m.impl("arange.start_step",
           static_cast<sig::arange__start_step*>(&arange_start_step_kernel));
    m.impl("linspace", static_cast<sig::linspace*>(&linspace_kernel));
    m.impl("logspace", static_cast<sig::logspace*>(&logspace_kernel));
    m.impl("eye", static_cast<sig::eye*>(&eye_kernel));
    m.impl("eye.m", static_cast<sig::eye__m*>(&eye_m_kernel));
    m.impl("tril", static_cast<sig::tril*>(&tril_kernel));
    m.impl("triu", static_cast<sig::triu*>(&triu_kernel));
    m.impl("masked_scatter_", static_cast<sig::masked_scatter_*>(&masked_scatter_kernel));
    m.impl("index_add", static_cast<sig::index_add*>(&index_add_kernel));
    m.impl("index_fill_.Scalar",
           static_cast<sig::index_fill___Scalar*>(&index_fill_scalar_kernel));
    m.impl("index_fill_.int_Scalar",
           static_cast<sig::index_fill___int_Scalar*>(&index_fill_scalar_kernel));
    m.impl("index_reduce", static_cast<sig::index_reduce*>(&index_reduce_kernel));
    m.impl("scatter_add", static_cast<sig::scatter_add*>(&scatter_add_kernel));
    m.impl("scatter_reduce", static_cast<sig::scatter_reduce*>(&scatter_reduce_kernel));
    m.impl("scatter_reduce.two",
           static_cast<sig::scatter_reduce__two*>(&scatter_reduce_kernel));
    m.impl("argsort", static_cast<sig::argsort*>(&argsort_kernel));
    m.impl("argsort.stable", static_cast<sig::argsort__stable*>(&argsort_stable_kernel));
    m.impl("repeat_interleave.self_int",
           static_cast<sig::repeat_interleave__self_int*>(&repeat_interleave_int_kernel));
    m.impl("bucketize.Tensor",
           static_cast<sig::bucketize__Tensor*>(&bucketize_tensor_kernel));
    m.impl("isin.Tensor_Tensor",
           static_cast<sig::isin__Tensor_Tensor*>(&isin_tensor_tensor_kernel));
    m.impl("isin.Tensor_Scalar",
           static_cast<sig::isin__Tensor_Scalar*>(&isin_tensor_scalar_kernel));
    m.impl("histc", static_cast<sig::histc*>(&histc_kernel));
}

} // namespace gcu
} // namespace tensorplay
