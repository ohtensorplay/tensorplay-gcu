// GCU entry point for the fused RMSNorm custom operator.
//
// The accelerator exposes RMSNorm as a vendor operator, so the kernel builds
// descriptors over the buffers and launches it instead of re-deriving the
// chain.  Host-simulation builds compile the same signature with a plain loop.

#include <cmath>
#include <cstdint>

#if !defined(TP_GCU_SIMULATION)
#include <topsaten/topsaten.h>
#include <topsaten/topsaten_te.h>
#endif

extern "C" int acme_rmsnorm_f32(
    void* out, void* rstd, const void* x, const void* weight, int64_t rows,
    int64_t cols, float eps) {
#if defined(TP_GCU_SIMULATION)
    const float* src = static_cast<const float*>(x);
    const float* gamma = static_cast<const float*>(weight);
    float* dst = static_cast<float*>(out);
    float* inv = static_cast<float*>(rstd);
    for (int64_t row = 0; row < rows; ++row) {
        const float* line = src + row * cols;
        double acc = 0.0;
        for (int64_t col = 0; col < cols; ++col) acc += double(line[col]) * line[col];
        const float scale = float(1.0 / std::sqrt(acc / double(cols) + double(eps)));
        inv[row] = scale;
        float* target = dst + row * cols;
        for (int64_t col = 0; col < cols; ++col)
            target[col] = line[col] * scale * gamma[col];
    }
    return 0;
#else
    using namespace topsaten;
    int64_t matrix_sizes[2] = {rows, cols};
    int64_t matrix_strides[2] = {cols, 1};
    int64_t vector_sizes[1] = {cols};
    int64_t vector_strides[1] = {1};
    int64_t row_sizes[1] = {rows};
    int64_t row_strides[1] = {1};

    topsatenSize_t matrix_shape(matrix_sizes, 2);
    topsatenSize_t matrix_layout(matrix_strides, 2);
    topsatenSize_t vector_shape(vector_sizes, 1);
    topsatenSize_t vector_layout(vector_strides, 1);
    topsatenSize_t row_shape(row_sizes, 1);
    topsatenSize_t row_layout(row_strides, 1);

    topsatenTensor output(matrix_shape, matrix_layout, TOPSATEN_DATA_FP32, out);
    topsatenTensor input(matrix_shape, matrix_layout, TOPSATEN_DATA_FP32,
                         const_cast<void*>(x));
    topsatenTensor gamma(vector_shape, vector_layout, TOPSATEN_DATA_FP32,
                         const_cast<void*>(weight));
    topsatenTensor rstd_view(row_shape, row_layout, TOPSATEN_DATA_FP32, rstd);

    topsatenScalar_t epsilon;
    epsilon.dtype = TOPSATEN_DATA_FP32;
    epsilon.fval = eps;

    const topsatenStatus_t status = topste::topsteRmsNormFwd(
        output, rstd_view, input, gamma, epsilon, static_cast<topsStream_t>(nullptr));
    return status == TOPSATEN_STATUS_SUCCESS ? 0 : 1;
#endif
}
