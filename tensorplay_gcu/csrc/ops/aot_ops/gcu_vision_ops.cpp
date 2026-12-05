// Vision, 3D pooling, upsampling, grid sampling and spatial padding kernels.

#include <cmath>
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

topsatenScalar_t opt_scale(std::optional<double> val) {
    if (!val.has_value()) return topsatenScalar_t{TOPSATEN_DATA_NONE, {}};
    return scalar_of(*val, ScalarType::Float32);
}

std::vector<int64_t> expand3(const std::vector<int64_t>& v, int64_t fallback = 0) {
    if (v.size() == 3) return v;
    if (v.size() == 1) return {v[0], v[0], v[0]};
    return {fallback, fallback, fallback};
}

int64_t pool_out_dim(int64_t in_dim, int64_t k, int64_t s, int64_t p, int64_t d,
                     bool ceil_mode) {
    const int64_t num = in_dim + 2 * p - d * (k - 1) - 1;
    if (ceil_mode) {
        int64_t out = (num + s - 1) / s + 1;
        if ((out - 1) * s >= in_dim + p) --out;
        return out;
    }
    return num / s + 1;
}

std::optional<std::vector<int64_t>> spatial_pad_shape(
    const Tensor& self, const std::vector<int64_t>& padding, size_t spatial_dims) {
    if (padding.size() != spatial_dims * 2 ||
        static_cast<size_t>(self.dim()) < spatial_dims) {
        return std::nullopt;
    }
    std::vector<int64_t> out = self.sizes().vec();
    for (size_t i = 0; i < spatial_dims; ++i) {
        const size_t axis = out.size() - 1 - i;
        out[axis] += padding[2 * i] + padding[2 * i + 1];
        if (out[axis] < 0) return std::nullopt;
    }
    return out;
}
#endif

Tensor adaptive_avg_pool2d_kernel(const Tensor& input,
                                  const std::vector<int64_t>& output_size) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) &&
        (input.dim() == 3 || input.dim() == 4) && output_size.size() == 2) {
        std::vector<int64_t> out_sizes = input.sizes().vec();
        out_sizes[out_sizes.size() - 2] = output_size[0];
        out_sizes[out_sizes.size() - 1] = output_size[1];
        Tensor in_c = ensure_dense(input);
        Tensor out = make_like_device(in_c, out_sizes, in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenAdaptiveAvgPool2d(out_v, in_v, size_of(output_size), vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"adaptive_avg_pool2d", sig::adaptive_avg_pool2d>(
        input, output_size);
}

Tensor avg_pool3d_kernel(const Tensor& input, const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride,
                         const std::vector<int64_t>& padding, bool ceil_mode,
                         bool count_include_pad, std::optional<int64_t> divisor_override) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) &&
        (input.dim() == 4 || input.dim() == 5)) {
        auto k = expand3(kernel_size);
        auto s = stride.empty() ? k : expand3(stride);
        auto p = expand3(padding, 0);
        std::vector<int64_t> out_sizes = input.sizes().vec();
        const size_t off = out_sizes.size() - 3;
        bool valid = true;
        for (size_t i = 0; i < 3; ++i) {
            out_sizes[off + i] = pool_out_dim(out_sizes[off + i], k[i], s[i], p[i], 1, ceil_mode);
            if (out_sizes[off + i] <= 0) valid = false;
        }
        if (valid) {
            Tensor in_c = ensure_dense(input);
            Tensor out = make_like_device(in_c, out_sizes, in_c.dtype());
            TensorView out_v(out), in_v(in_c);
            topsatenScalar_t div_s{TOPSATEN_DATA_NONE, {}};
            if (divisor_override.has_value()) {
                div_s = scalar_of(static_cast<double>(*divisor_override), ScalarType::Int64);
            }
            if (ok(topsatenAvgPool3d(out_v, in_v, size_of(k), size_of(s), size_of(p),
                                     ceil_mode, count_include_pad, div_s, vendor::stream()))) {
                return out;
            }
        }
    }
#endif
    return cpu_fallback::kernel<"avg_pool3d", sig::avg_pool3d>(
        input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override);
}

std::tuple<Tensor, Tensor> max_pool3d_with_indices_kernel(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) &&
        (input.dim() == 4 || input.dim() == 5)) {
        auto k = expand3(kernel_size);
        auto s = stride.empty() ? k : expand3(stride);
        auto p = expand3(padding, 0);
        auto d = expand3(dilation, 1);
        std::vector<int64_t> out_sizes = input.sizes().vec();
        const size_t off = out_sizes.size() - 3;
        bool valid = true;
        for (size_t i = 0; i < 3; ++i) {
            out_sizes[off + i] = pool_out_dim(out_sizes[off + i], k[i], s[i], p[i], d[i], ceil_mode);
            if (out_sizes[off + i] <= 0) valid = false;
        }
        if (valid) {
            Tensor in_c = ensure_dense(input);
            Tensor out = make_like_device(in_c, out_sizes, in_c.dtype());
            const DType idx_dt = is_gcu300() ? ScalarType::Int32 : ScalarType::Int64;
            Tensor idx = make_like_device(in_c, out_sizes, idx_dt);
            TensorView out_v(out), idx_v(idx), in_v(in_c);
            if (ok(topsatenMaxPool3dWithIndices(out_v, idx_v, in_v, size_of(k), size_of(s),
                                                size_of(p), size_of(d), ceil_mode, vendor::stream()))) {
                return std::make_tuple(out, is_gcu300() ? to_int64_index(idx) : idx);
            }
        }
    }
#endif
    return cpu_fallback::kernel<"max_pool3d_with_indices", sig::max_pool3d_with_indices>(
        input, kernel_size, stride, padding, dilation, ceil_mode);
}

Tensor upsample_nearest1d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                 std::optional<double> scales) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 3 &&
        output_size.size() == 1) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0]},
                                      in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleNearest1d(out_v, in_v, size_of(output_size), opt_scale(scales), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"upsample_nearest1d", sig::upsample_nearest1d>(
        self, output_size, scales);
}

Tensor upsample_nearest2d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                 std::optional<double> scales_h,
                                 std::optional<double> scales_w) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 4 &&
        output_size.size() == 2) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(
            in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0], output_size[1]},
            in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleNearest2d(out_v, in_v, size_of(output_size),
                                         opt_scale(scales_h), opt_scale(scales_w), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"upsample_nearest2d", sig::upsample_nearest2d>(
        self, output_size, scales_h, scales_w);
}

Tensor upsample_nearest3d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                 std::optional<double> scales_d,
                                 std::optional<double> scales_h,
                                 std::optional<double> scales_w) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 5 &&
        output_size.size() == 3) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(
            in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0], output_size[1], output_size[2]},
            in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleNearest3d(out_v, in_v, size_of(output_size),
                                         opt_scale(scales_d), opt_scale(scales_h),
                                         opt_scale(scales_w), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"upsample_nearest3d", sig::upsample_nearest3d>(
        self, output_size, scales_d, scales_h, scales_w);
}

Tensor upsample_linear1d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                bool align_corners, std::optional<double> scales) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 3 &&
        output_size.size() == 1) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0]},
                                      in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleLinear1d(out_v, in_v, size_of(output_size), align_corners,
                                        opt_scale(scales), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"upsample_linear1d", sig::upsample_linear1d>(
        self, output_size, align_corners, scales);
}

Tensor upsample_bilinear2d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                  bool align_corners, std::optional<double> scales_h,
                                  std::optional<double> scales_w) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 4 &&
        output_size.size() == 2) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(
            in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0], output_size[1]},
            in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleBilinear2d(out_v, in_v, size_of(output_size), align_corners,
                                          opt_scale(scales_h), opt_scale(scales_w), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"upsample_bilinear2d", sig::upsample_bilinear2d>(
        self, output_size, align_corners, scales_h, scales_w);
}

Tensor upsample_bicubic2d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                 bool align_corners, std::optional<double> scales_h,
                                 std::optional<double> scales_w) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 4 &&
        output_size.size() == 2) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(
            in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0], output_size[1]},
            in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleBicubic2d(out_v, in_v, size_of(output_size), align_corners,
                                         opt_scale(scales_h), opt_scale(scales_w), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"upsample_bicubic2d", sig::upsample_bicubic2d>(
        self, output_size, align_corners, scales_h, scales_w);
}

Tensor upsample_trilinear3d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                   bool align_corners, std::optional<double> scales_d,
                                   std::optional<double> scales_h,
                                   std::optional<double> scales_w) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() == 5 &&
        output_size.size() == 3) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(
            in_c, {in_c.sizes()[0], in_c.sizes()[1], output_size[0], output_size[1], output_size[2]},
            in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenUpsampleTrilinear3d(out_v, in_v, size_of(output_size), align_corners,
                                           opt_scale(scales_d), opt_scale(scales_h),
                                           opt_scale(scales_w), vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"upsample_trilinear3d", sig::upsample_trilinear3d>(
        self, output_size, align_corners, scales_d, scales_h, scales_w);
}

Tensor grid_sampler_2d_kernel(const Tensor& input, const Tensor& grid,
                              int64_t interpolation_mode, int64_t padding_mode,
                              bool align_corners) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) && supported(grid) &&
        input.dim() == 4 && grid.dim() == 4) {
        Tensor in_c = ensure_dense(input);
        Tensor g_c = ensure_dense(grid);
        Tensor out = make_like_device(
            in_c, {in_c.sizes()[0], in_c.sizes()[1], g_c.sizes()[1], g_c.sizes()[2]},
            in_c.dtype());
        TensorView out_v(out), in_v(in_c), g_v(g_c);
        if (ok(topsatenGridSampler2d(out_v, in_v, g_v, interpolation_mode,
                                     padding_mode, align_corners, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"grid_sampler_2d", sig::grid_sampler_2d>(
        input, grid, interpolation_mode, padding_mode, align_corners);
}

Tensor grid_sampler_3d_kernel(const Tensor& input, const Tensor& grid,
                              int64_t interpolation_mode, int64_t padding_mode,
                              bool align_corners) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(input) && supported(grid) &&
        input.dim() == 5 && grid.dim() == 5) {
        Tensor in_c = ensure_dense(input);
        Tensor g_c = ensure_dense(grid);
        Tensor out = make_like_device(
            in_c,
            {in_c.sizes()[0], in_c.sizes()[1], g_c.sizes()[1], g_c.sizes()[2], g_c.sizes()[3]},
            in_c.dtype());
        TensorView out_v(out), in_v(in_c), g_v(g_c);
        if (ok(topsatenGridSampler3d(out_v, in_v, g_v, interpolation_mode,
                                     padding_mode, align_corners, vendor::stream()))) {
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"grid_sampler_3d", sig::grid_sampler_3d>(
        input, grid, interpolation_mode, padding_mode, align_corners);
}

#if !defined(TP_GCU_SIMULATION)
#define DEFINE_SPATIAL_PAD(NAME, TOPSATEN_FN, SPATIAL)                                   \
    Tensor NAME##_kernel(const Tensor& self, const std::vector<int64_t>& padding) {      \
        if (direct_launches_enabled() && supported(self)) {                              \
            if (auto out_sizes = spatial_pad_shape(self, padding, SPATIAL)) {            \
                Tensor in_c = ensure_dense(self);                                        \
                Tensor out = make_like_device(in_c, *out_sizes, in_c.dtype());           \
                TensorView out_v(out), in_v(in_c);                                       \
                if (ok(TOPSATEN_FN(out_v, in_v, size_of(padding), vendor::stream()))) {  \
                    return out;                                                          \
                }                                                                        \
            }                                                                            \
        }                                                                                \
        return cpu_fallback::kernel<#NAME, sig::NAME>(self, padding);                    \
    }
#else
#define DEFINE_SPATIAL_PAD(NAME, TOPSATEN_FN, SPATIAL)                                   \
    Tensor NAME##_kernel(const Tensor& self, const std::vector<int64_t>& padding) {      \
        return cpu_fallback::kernel<#NAME, sig::NAME>(self, padding);                    \
    }
#endif

DEFINE_SPATIAL_PAD(reflection_pad1d, topsatenReflectionPad1d, 1)
DEFINE_SPATIAL_PAD(reflection_pad2d, topsatenReflectionPad2d, 2)
DEFINE_SPATIAL_PAD(reflection_pad3d, topsatenReflectionPad3d, 3)
DEFINE_SPATIAL_PAD(replication_pad1d, topsatenReplicationPad1d, 1)
DEFINE_SPATIAL_PAD(replication_pad2d, topsatenReplicationPad2d, 2)
DEFINE_SPATIAL_PAD(replication_pad3d, topsatenReplicationPad3d, 3)

#undef DEFINE_SPATIAL_PAD

Tensor channel_shuffle_kernel(const Tensor& self, int64_t groups) {
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && supported(self) && self.dim() >= 3) {
        Tensor in_c = ensure_dense(self);
        Tensor out = make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        TensorView out_v(out), in_v(in_c);
        if (ok(topsatenChannelShuffle(out_v, in_v, groups, vendor::stream()))) return out;
    }
#endif
    return cpu_fallback::kernel<"channel_shuffle", sig::channel_shuffle>(self, groups);
}

std::vector<int64_t> resolve_upsample_size(
    const Tensor& input, const std::optional<std::vector<int64_t>>& output_size,
    const std::optional<std::vector<double>>& scale_factors, size_t spatial) {
    if (output_size.has_value() && output_size->size() == spatial) return *output_size;
    std::vector<int64_t> out(spatial, 0);
    if (scale_factors.has_value() && scale_factors->size() == spatial &&
        static_cast<size_t>(input.dim()) == spatial + 2) {
        for (size_t i = 0; i < spatial; ++i) {
            out[i] = static_cast<int64_t>(
                std::floor(static_cast<double>(input.sizes()[2 + i]) * (*scale_factors)[i]));
        }
    }
    return out;
}

Tensor upsample_nearest2d_vec_kernel(
    const Tensor& input, const std::optional<std::vector<int64_t>>& output_size,
    const std::optional<std::vector<double>>& scale_factors) {
    auto out_sz = resolve_upsample_size(input, output_size, scale_factors, 2);
    std::optional<double> sh = scale_factors && scale_factors->size() == 2
        ? std::optional<double>((*scale_factors)[0]) : std::nullopt;
    std::optional<double> sw = scale_factors && scale_factors->size() == 2
        ? std::optional<double>((*scale_factors)[1]) : std::nullopt;
    return upsample_nearest2d_kernel(input, out_sz, sh, sw);
}

Tensor upsample_bilinear2d_vec_kernel(
    const Tensor& input, const std::optional<std::vector<int64_t>>& output_size,
    bool align_corners, const std::optional<std::vector<double>>& scale_factors) {
    auto out_sz = resolve_upsample_size(input, output_size, scale_factors, 2);
    std::optional<double> sh = scale_factors && scale_factors->size() == 2
        ? std::optional<double>((*scale_factors)[0]) : std::nullopt;
    std::optional<double> sw = scale_factors && scale_factors->size() == 2
        ? std::optional<double>((*scale_factors)[1]) : std::nullopt;
    return upsample_bilinear2d_kernel(input, out_sz, align_corners, sh, sw);
}

Tensor upsample_bicubic2d_vec_kernel(
    const Tensor& input, const std::optional<std::vector<int64_t>>& output_size,
    bool align_corners, const std::optional<std::vector<double>>& scale_factors) {
    auto out_sz = resolve_upsample_size(input, output_size, scale_factors, 2);
    std::optional<double> sh = scale_factors && scale_factors->size() == 2
        ? std::optional<double>((*scale_factors)[0]) : std::nullopt;
    std::optional<double> sw = scale_factors && scale_factors->size() == 2
        ? std::optional<double>((*scale_factors)[1]) : std::nullopt;
    return upsample_bicubic2d_kernel(input, out_sz, align_corners, sh, sw);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuVisionKernels) {
    m.impl("adaptive_avg_pool2d",
           static_cast<sig::adaptive_avg_pool2d*>(&adaptive_avg_pool2d_kernel));
    m.impl("avg_pool3d", static_cast<sig::avg_pool3d*>(&avg_pool3d_kernel));
    m.impl("max_pool3d_with_indices",
           static_cast<sig::max_pool3d_with_indices*>(&max_pool3d_with_indices_kernel));
    m.impl("upsample_nearest1d",
           static_cast<sig::upsample_nearest1d*>(&upsample_nearest1d_kernel));
    m.impl("upsample_nearest2d",
           static_cast<sig::upsample_nearest2d*>(&upsample_nearest2d_kernel));
    m.impl("upsample_nearest2d.vec",
           static_cast<sig::upsample_nearest2d__vec*>(&upsample_nearest2d_vec_kernel));
    m.impl("upsample_nearest3d",
           static_cast<sig::upsample_nearest3d*>(&upsample_nearest3d_kernel));
    m.impl("upsample_linear1d",
           static_cast<sig::upsample_linear1d*>(&upsample_linear1d_kernel));
    m.impl("upsample_bilinear2d",
           static_cast<sig::upsample_bilinear2d*>(&upsample_bilinear2d_kernel));
    m.impl("upsample_bilinear2d.vec",
           static_cast<sig::upsample_bilinear2d__vec*>(&upsample_bilinear2d_vec_kernel));
    m.impl("upsample_bicubic2d",
           static_cast<sig::upsample_bicubic2d*>(&upsample_bicubic2d_kernel));
    m.impl("upsample_bicubic2d.vec",
           static_cast<sig::upsample_bicubic2d__vec*>(&upsample_bicubic2d_vec_kernel));
    m.impl("upsample_trilinear3d",
           static_cast<sig::upsample_trilinear3d*>(&upsample_trilinear3d_kernel));
    m.impl("grid_sampler_2d", static_cast<sig::grid_sampler_2d*>(&grid_sampler_2d_kernel));
    m.impl("grid_sampler_3d", static_cast<sig::grid_sampler_3d*>(&grid_sampler_3d_kernel));
    m.impl("reflection_pad1d", static_cast<sig::reflection_pad1d*>(&reflection_pad1d_kernel));
    m.impl("reflection_pad2d", static_cast<sig::reflection_pad2d*>(&reflection_pad2d_kernel));
    m.impl("reflection_pad3d", static_cast<sig::reflection_pad3d*>(&reflection_pad3d_kernel));
    m.impl("replication_pad1d",
           static_cast<sig::replication_pad1d*>(&replication_pad1d_kernel));
    m.impl("replication_pad2d",
           static_cast<sig::replication_pad2d*>(&replication_pad2d_kernel));
    m.impl("replication_pad3d",
           static_cast<sig::replication_pad3d*>(&replication_pad3d_kernel));
    m.impl("channel_shuffle", static_cast<sig::channel_shuffle*>(&channel_shuffle_kernel));
}

} // namespace gcu
} // namespace tensorplay
