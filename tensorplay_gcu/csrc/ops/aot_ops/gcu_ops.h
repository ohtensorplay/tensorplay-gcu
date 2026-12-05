#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "DType.h"
#include "Tensor.h"

namespace tensorplay {
namespace gcu {

// Operator families shared by the native kernels and the vendor adapter.
enum class UnaryOp : int {
    Abs, Neg, Exp, Log, Sqrt, Rsqrt, Sin, Cos, Tan, Tanh, Asin, Acos, Atan,
    Sinh, Cosh, Relu, Sigmoid, Gelu, Silu, Softplus, Mish, Hardswish,
    Hardsigmoid, Selu, LogSigmoid, LeakyRelu, Elu, Hardtanh, Reciprocal, Ceil,
    Floor, Round, Trunc, Sign, Erf, Log1p, Expm1, Log2, Log10
};

enum class BinaryOp : int {
    Add, Sub, Mul, Div, Pow, Minimum, Maximum, Atan2, Fmod, Remainder, FloorDivide
};

enum class ReduceOp : int { Sum, Mean, Max, Min, Prod };

enum class DCode : int {
    Float32 = 0, Float64, Float16, BFloat16, Int32, Int64, Int8, UInt8, Int16, Bool
};

// An unspecified or non-arithmetic dtype resolves to the input's dtype.
DType resolve_dtype(DType requested, DType fallback);

DCode dtype_code(DType dtype);
size_t dtype_size(DCode code);
const char* dtype_name(DCode code);

// Host-side views and conversion helpers shared by the registered kernels.
std::vector<double> values_of(const Tensor& tensor);
void store_values(Tensor& host, const std::vector<double>& values);
Tensor host_result(const Tensor& like, const std::vector<int64_t>& sizes,
                   const std::vector<double>& values, DType dtype);
void publish(Tensor& dst, const Tensor& host);
Tensor raw_host_view(const Tensor& tensor);
void flush_raw_view(Tensor& dst, const Tensor& host_view);

// Shape and stride geometry of a strided operand, capped at eight dimensions.
struct Geometry {
    static constexpr int kMaxDims = 8;
    int dims = 0;
    int64_t sizes[kMaxDims]{};
    int64_t strides[kMaxDims]{};

    static Geometry of(const Tensor& tensor);
};

Tensor& copy_device(Tensor& dst, const Tensor& src, bool non_blocking = false);

int64_t launched_count();
std::string launched_summary();

void launch_unary(const Tensor& input, Tensor& output, UnaryOp op, double scalar = 0.0);
void launch_pow_scalar(const Tensor& input, Tensor& output, double exponent);
void launch_binary(const Tensor& lhs, const Tensor& rhs, Tensor& output,
                   BinaryOp op, double alpha = 1.0);
void launch_affine(const Tensor& input, Tensor& output, double scale, double bias);
void launch_reduce(const Tensor& input, Tensor& output, int64_t dim,
                   ReduceOp op, bool keepdim);
void launch_reduce_all(const Tensor& input, Tensor& output, ReduceOp op);
void launch_softmax(const Tensor& input, Tensor& output, int64_t dim, bool log = false);
void launch_fill(Tensor& output, double value);
void launch_strided_copy(Tensor& dst, const Tensor& src);
void launch_cast(const Tensor& src, Tensor& dst);
void launch_matmul(const Tensor& a, const Tensor& b, Tensor& out,
                   bool transpose_a, bool transpose_b);
void launch_batched_matmul(const Tensor& a, const Tensor& b, Tensor& out);
void launch_layer_norm(const Tensor& input, const Tensor& weight,
                       const Tensor& bias, Tensor& output,
                       const std::vector<int64_t>& normalized_shape, double eps);
void launch_native_layer_norm(const Tensor& input, const Tensor& weight,
                              const Tensor& bias, Tensor& output, Tensor& mean,
                              Tensor& rstd,
                              const std::vector<int64_t>& normalized_shape,
                              double eps);
void launch_arg_reduce(const Tensor& input, Tensor& output, int64_t dim,
                       bool keepdim, bool is_max);
void launch_cumulative(const Tensor& input, Tensor& output, int64_t dim, bool product);
void launch_logsumexp(const Tensor& input, Tensor& output,
                      const std::vector<int64_t>& dim, bool keepdim);

// Direct operator-library implementations. They report whether they handled
// the call so the dispatcher can fall back to the staged kernels.
#if !defined(TP_GCU_SIMULATION)
bool vendor_launch_unary(const Tensor& input, Tensor& output, UnaryOp op, double scalar);
bool vendor_launch_pow_scalar(const Tensor& input, Tensor& output, double exponent);
bool vendor_launch_binary(const Tensor& lhs, const Tensor& rhs, Tensor& output,
                          BinaryOp op, double alpha);
bool vendor_launch_affine(const Tensor& input, Tensor& output, double scale, double bias);
bool vendor_launch_reduce(const Tensor& input, Tensor& output, int64_t dim,
                          ReduceOp op, bool keepdim);
bool vendor_launch_reduce_all(const Tensor& input, Tensor& output, ReduceOp op);
bool vendor_launch_softmax(const Tensor& input, Tensor& output, int64_t dim, bool log);
bool vendor_launch_fill(Tensor& output, double value);
bool vendor_launch_strided_copy(Tensor& dst, const Tensor& src);
bool vendor_launch_cast(const Tensor& src, Tensor& dst);
bool vendor_launch_matmul(const Tensor& a, const Tensor& b, Tensor& out,
                          bool transpose_a, bool transpose_b);
bool vendor_launch_batched_matmul(const Tensor& a, const Tensor& b, Tensor& out);
bool vendor_launch_layer_norm(const Tensor& input, const Tensor& weight,
                              const Tensor& bias, Tensor& output,
                              const std::vector<int64_t>& normalized_shape, double eps);
bool vendor_launch_native_layer_norm(const Tensor& input, const Tensor& weight,
                                     const Tensor& bias, Tensor& output,
                                     Tensor& mean, Tensor& rstd,
                                     const std::vector<int64_t>& normalized_shape,
                                     double eps);
bool vendor_launch_arg_reduce(const Tensor& input, Tensor& output, int64_t dim,
                              bool keepdim, bool is_max);
bool vendor_launch_cumulative(const Tensor& input, Tensor& output, int64_t dim,
                              bool product);
bool vendor_launch_logsumexp(const Tensor& input, Tensor& output,
                             const std::vector<int64_t>& dim, bool keepdim);
#endif

} // namespace gcu
} // namespace tensorplay
