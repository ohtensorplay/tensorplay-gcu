// Scaled dot-product attention on the device operator library.

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_functions.h"
#include "ops/aot_ops/gcu_ops.h"
#include "tensorplay/ops/KernelSignatures.h"

#if !defined(TP_GCU_SIMULATION)
#include "ops/aot_ops/gcu_vendor_common.h"
#endif

namespace tensorplay {
namespace gcu {

namespace {

#if !defined(TP_GCU_SIMULATION)
using namespace vendor;
#endif

Tensor allocated(const std::vector<int64_t>& sizes, DType dtype) {
    const size_t bytes = static_cast<size_t>(numel_of(sizes)) * elementSize(dtype);
    Storage storage(bytes, &CachingAllocator::instance(),
                    Device(DeviceType::PrivateUse1, current_device()));
    return Tensor(std::move(storage), sizes, dtype);
}

} // namespace

Tensor scaled_dot_product_attention_kernel(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
    std::optional<double> scale, bool enable_gqa) {
    check(query.dim() >= 2 && key.dim() >= 2, "attention needs at least two dimensions");

#if !defined(TP_GCU_SIMULATION)
    if (!enable_gqa && direct_launches_enabled() &&
        supported(query) && supported(key) && supported(value)) {
        Tensor q_c = ensure_dense(query);
        Tensor k_c = ensure_dense(key);
        Tensor v_c = ensure_dense(value);
        std::optional<Tensor> m_c;
        if (attn_mask.has_value() && attn_mask->defined()) m_c = ensure_dense(*attn_mask);
        std::vector<int64_t> out_sizes = q_c.sizes().vec();
        out_sizes.back() = v_c.sizes().back();
        Tensor out = make_like_device(q_c, out_sizes, q_c.dtype());
        TensorView out_v(out), q_v(q_c), k_v(k_c), v_v(v_c), m_v(m_c);
        topsatenScalar_t scale_s{TOPSATEN_DATA_NONE, {}};
        if (scale.has_value()) scale_s = scalar_of(*scale, ScalarType::Float32);
        if (ok(topsatenScaledDotProductAttention(
                out_v, q_v, k_v, v_v, m_v, dropout_p, is_causal, scale_s, vendor::stream()))) {
            note_device_launch();
            return out;
        }
    }
#endif

    (void)dropout_p;
    (void)enable_gqa;
    const int64_t batch = query.dim() > 2 ? query.sizes()[0] : 1;
    const int64_t heads = query.dim() > 3 ? query.sizes()[1] : 1;
    const int64_t q_len = query.sizes()[query.dim() - 2];
    const int64_t k_len = key.sizes()[key.dim() - 2];
    const int64_t head_dim = query.sizes().back();
    const int64_t value_dim = value.sizes().back();

    Tensor q = query.reshape({batch, heads, q_len, head_dim});
    Tensor k = key.reshape({batch, heads, k_len, head_dim});
    Tensor v = value.reshape({batch, heads, k_len, value_dim});

    const double factor = scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim)));
    auto q_values = values_of(q);
    auto k_values = values_of(k);
    auto v_values = values_of(v);
    const size_t q_stride = static_cast<size_t>(q_len * head_dim);
    const size_t k_stride = static_cast<size_t>(k_len * head_dim);
    const size_t v_stride = static_cast<size_t>(k_len * value_dim);

    std::vector<double> scores(static_cast<size_t>(batch * heads * q_len * k_len), 0.0);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t h = 0; h < heads; ++h) {
            const size_t q_base = static_cast<size_t>(b * heads + h) * q_stride;
            const size_t k_base = static_cast<size_t>(b * heads + h) * k_stride;
            for (int64_t i = 0; i < q_len; ++i) {
                for (int64_t j = 0; j < k_len; ++j) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < head_dim; ++d) {
                        dot += q_values[q_base + i * head_dim + d]
                             * k_values[k_base + j * head_dim + d];
                    }
                    scores[static_cast<size_t>(((b * heads + h) * q_len + i) * k_len + j)] = dot * factor;
                    if (is_causal && j > i) {
                        scores[static_cast<size_t>(((b * heads + h) * q_len + i) * k_len + j)] = -INFINITY;
                    }
                }
            }
        }
    }

    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t i = 0; i < q_len; ++i) {
                const size_t row = static_cast<size_t>(((b * heads + h) * q_len + i) * k_len);
                double maximum = -INFINITY;
                for (int64_t j = 0; j < k_len; ++j) maximum = std::max(maximum, scores[row + j]);
                double total = 0.0;
                for (int64_t j = 0; j < k_len; ++j) total += std::exp(scores[row + j] - maximum);
                for (int64_t j = 0; j < k_len; ++j) {
                    scores[row + j] = std::exp(scores[row + j] - maximum) / total;
                }
            }
        }
    }

    std::vector<double> result(static_cast<size_t>(batch * heads * q_len * value_dim), 0.0);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t h = 0; h < heads; ++h) {
            const size_t v_base = static_cast<size_t>(b * heads + h) * v_stride;
            for (int64_t i = 0; i < q_len; ++i) {
                for (int64_t j = 0; j < k_len; ++j) {
                    const double weight = scores[static_cast<size_t>(((b * heads + h) * q_len + i) * k_len + j)];
                    for (int64_t d = 0; d < value_dim; ++d) {
                        result[static_cast<size_t>(((b * heads + h) * q_len + i) * value_dim + d)]
                            += weight * v_values[v_base + j * value_dim + d];
                    }
                }
            }
        }
    }

    std::vector<int64_t> sizes = query.sizes().vec();
    sizes.back() = value_dim;
    Tensor out = allocated(sizes, query.dtype());
    publish(out, host_result(out, sizes, result, query.dtype()));
    note_device_launch();
    return out;
}

namespace sig = tensorplay::kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuAttentionKernels) {
    m.impl("scaled_dot_product_attention",
           static_cast<sig::scaled_dot_product_attention*>(&scaled_dot_product_attention_kernel));
}

} // namespace gcu
} // namespace tensorplay
