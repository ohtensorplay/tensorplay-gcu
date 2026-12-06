// Fused RMSNorm for the GCU custom-operator example.
//
// The kernel works on contiguous float32 buffers:
//   out[r, i] = x[r, i] * weight[i] / sqrt(mean(x[r, :]^2) + eps)
//
// In host-simulation builds the loop runs on host memory, so the Python and
// autograd layers can be exercised without a card.  A device build must
// launch a tiled program against the buffer addresses instead; this example
// reports "not implemented" there so the Python kernel keeps its portable
// body rather than touching device memory from the host.

#include "tp_gcu_custom_op.h"

#include <cmath>
#include <cstdint>

extern "C" TP_GCU_EXPORT int acme_rmsnorm_f32(
    void* out,
    const void* x,
    const void* weight,
    int64_t rows,
    int64_t cols,
    float eps) {
  if (out == nullptr || x == nullptr || weight == nullptr) {
    return -1;
  }
  if (rows < 0 || cols <= 0) {
    return -2;
  }

#if defined(TP_GCU_SIMULATION)
  const auto* src = static_cast<const float*>(x);
  const auto* w = static_cast<const float*>(weight);
  auto* dst = static_cast<float*>(out);

  for (int64_t r = 0; r < rows; ++r) {
    const float* row = src + r * cols;
    float acc = 0.0f;
    for (int64_t i = 0; i < cols; ++i) {
      acc += row[i] * row[i];
    }
    const float inv = 1.0f / std::sqrt(acc / static_cast<float>(cols) + eps);
    float* dst_row = dst + r * cols;
    for (int64_t i = 0; i < cols; ++i) {
      dst_row[i] = row[i] * inv * w[i];
    }
  }
  return 0;
#else
  (void)rows;
  (void)cols;
  (void)eps;
  return 1;
#endif
}
