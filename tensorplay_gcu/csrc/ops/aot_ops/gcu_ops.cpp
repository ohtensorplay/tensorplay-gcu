// Native kernel implementations. Every entry materializes its operands in
// host-addressable memory, computes the result and publishes it to the
// device through the runtime copy path. A build linked with the operator
// library can replace any entry with a single library launch without
// changing the dispatch registration above it.

#include "ops/aot_ops/gcu_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gcu/gcu_functions.h"
#include "TensorImpl.h"
#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

template <typename T>
std::vector<double> read_values(const T* data, size_t count) {
    std::vector<double> values(count);
    for (size_t i = 0; i < count; ++i) values[i] = static_cast<double>(data[i]);
    return values;
}

std::vector<double> values_of(const Tensor& tensor) {
    Tensor host = tensor.is_contiguous() ? to_host(tensor)
                                         : raw_host_view(tensor).contiguous();
    const int64_t count = host.numel();
    switch (host.dtype()) {
        case ScalarType::Float32: return read_values(host.data_ptr<float>(), count);
        case ScalarType::Float64: return read_values(host.data_ptr<double>(), count);
        case ScalarType::Float16: return read_values(host.data_ptr<Half>(), count);
        case ScalarType::BFloat16: return read_values(host.data_ptr<BFloat16>(), count);
        case ScalarType::Int32: return read_values(host.data_ptr<int32_t>(), count);
        case ScalarType::Int64: return read_values(host.data_ptr<int64_t>(), count);
        case ScalarType::Int8: return read_values(host.data_ptr<int8_t>(), count);
        case ScalarType::UInt8: return read_values(host.data_ptr<uint8_t>(), count);
        case ScalarType::Int16: return read_values(host.data_ptr<int16_t>(), count);
        case ScalarType::UInt16: return read_values(host.data_ptr<uint16_t>(), count);
        case ScalarType::UInt32: return read_values(host.data_ptr<uint32_t>(), count);
        case ScalarType::UInt64: return read_values(host.data_ptr<uint64_t>(), count);
        case ScalarType::Bool: return read_values(host.data_ptr<bool>(), count);
        default: fail("unsupported dtype in a device kernel");
    }
}

template <typename T>
void write_values(T* data, const std::vector<double>& values) {
    for (size_t i = 0; i < values.size(); ++i) data[i] = static_cast<T>(values[i]);
}

void store_values(Tensor& host, const std::vector<double>& values) {
    switch (host.dtype()) {
        case ScalarType::Float32: write_values(host.data_ptr<float>(), values); break;
        case ScalarType::Float64: write_values(host.data_ptr<double>(), values); break;
        case ScalarType::Float16: write_values(host.data_ptr<Half>(), values); break;
        case ScalarType::BFloat16: write_values(host.data_ptr<BFloat16>(), values); break;
        case ScalarType::Int32: write_values(host.data_ptr<int32_t>(), values); break;
        case ScalarType::Int64: write_values(host.data_ptr<int64_t>(), values); break;
        case ScalarType::Int8: write_values(host.data_ptr<int8_t>(), values); break;
        case ScalarType::UInt8: write_values(host.data_ptr<uint8_t>(), values); break;
        case ScalarType::Int16: write_values(host.data_ptr<int16_t>(), values); break;
        case ScalarType::UInt16: write_values(host.data_ptr<uint16_t>(), values); break;
        case ScalarType::UInt32: write_values(host.data_ptr<uint32_t>(), values); break;
        case ScalarType::UInt64: write_values(host.data_ptr<uint64_t>(), values); break;
        case ScalarType::Bool: write_values(host.data_ptr<bool>(), values); break;
        default: fail("unsupported dtype in a device kernel");
    }
}

Tensor host_result(const Tensor& like, const std::vector<int64_t>& sizes,
                   const std::vector<double>& values, DType dtype) {
    Tensor host = host_tensor(sizes, dtype);
    store_values(host, values);
    return host;
}

void publish(Tensor& dst, const Tensor& host) {
    from_host(dst, host.contiguous());
}

size_t storage_bytes(const Tensor& tensor) {
    return tensor.unsafeGetTensorImpl()->storage().nbytes();
}

// A host tensor sharing the device tensor's layout, filled with a raw copy
// of its storage.  This handles strides and storage offsets without needing
// a device-addressable pointer.
Tensor raw_host_view(const Tensor& tensor) {
    if (tensor.device().is_cpu()) {
        return tensor.is_contiguous() ? tensor : tensor.contiguous();
    }
    const size_t bytes = storage_bytes(tensor);
    Tensor host(Storage(bytes), tensor.sizes().vec(), tensor.strides(),
                tensor.dtype(), tensor.unsafeGetTensorImpl()->storage_offset());
    if (bytes != 0) {
        gcu_sdk::copy(host.data_ptr(), tensor.data_ptr(), bytes,
                      gcu_sdk::CopyKind::DeviceToHost);
    }
    return host;
}

void flush_raw_view(Tensor& dst, const Tensor& host) {
    const size_t bytes = storage_bytes(dst);
    if (bytes == 0) return;
    if (dst.device().is_cpu()) {
        if (dst.data_ptr() != host.data_ptr()) {
            std::memcpy(dst.data_ptr(), host.data_ptr(), bytes);
        }
        return;
    }
    gcu_sdk::copy(dst.data_ptr(), host.data_ptr(), bytes,
                  gcu_sdk::CopyKind::HostToDevice);
}

double apply_unary(UnaryOp op, double value, double scalar) {
    switch (op) {
        case UnaryOp::Abs: return std::abs(value);
        case UnaryOp::Neg: return -value;
        case UnaryOp::Exp: return std::exp(value);
        case UnaryOp::Log: return std::log(value);
        case UnaryOp::Sqrt: return std::sqrt(value);
        case UnaryOp::Rsqrt: return 1.0 / std::sqrt(value);
        case UnaryOp::Sin: return std::sin(value);
        case UnaryOp::Cos: return std::cos(value);
        case UnaryOp::Tan: return std::tan(value);
        case UnaryOp::Tanh: return std::tanh(value);
        case UnaryOp::Asin: return std::asin(value);
        case UnaryOp::Acos: return std::acos(value);
        case UnaryOp::Atan: return std::atan(value);
        case UnaryOp::Sinh: return std::sinh(value);
        case UnaryOp::Cosh: return std::cosh(value);
        case UnaryOp::Relu: return std::max(0.0, value);
        case UnaryOp::Sigmoid: return 1.0 / (1.0 + std::exp(-value));
        case UnaryOp::Gelu: return 0.5 * value * (1.0 + std::tanh(
            0.7978845608028654 * (value + 0.044715 * value * value * value)));
        case UnaryOp::Silu: return value / (1.0 + std::exp(-value));
        case UnaryOp::Softplus: return std::log1p(std::exp(value));
        case UnaryOp::Mish: return value * std::tanh(std::log1p(std::exp(value)));
        case UnaryOp::Hardswish:
            return value * std::min(std::max(value + 3.0, 0.0), 6.0) / 6.0;
        case UnaryOp::Hardsigmoid:
            return std::min(std::max(value + 3.0, 0.0), 6.0) / 6.0;
        case UnaryOp::Selu:
            return value > 0.0
                ? 1.0507009873554805 * value
                : 1.0507009873554805 * 1.6732632423543772 * (std::exp(value) - 1.0);
        case UnaryOp::LogSigmoid: return -std::log1p(std::exp(-value));
        case UnaryOp::LeakyRelu: return value >= 0.0 ? value : scalar * value;
        case UnaryOp::Elu: return value > 0.0 ? value : scalar * (std::exp(value) - 1.0);
        case UnaryOp::Hardtanh:
            return std::min(std::max(value, -1.0), 1.0);
        case UnaryOp::Reciprocal: return 1.0 / value;
        case UnaryOp::Ceil: return std::ceil(value);
        case UnaryOp::Floor: return std::floor(value);
        case UnaryOp::Round: return std::round(value);
        case UnaryOp::Trunc: return std::trunc(value);
        case UnaryOp::Sign: return value > 0 ? 1.0 : (value < 0 ? -1.0 : 0.0);
        case UnaryOp::Erf: return std::erf(value);
        case UnaryOp::Log1p: return std::log1p(value);
        case UnaryOp::Expm1: return std::expm1(value);
        case UnaryOp::Log2: return std::log2(value);
        case UnaryOp::Log10: return std::log10(value);
    }
    return value;
}

double apply_binary(BinaryOp op, double a, double b, double alpha) {
    switch (op) {
        case BinaryOp::Add: return a + alpha * b;
        case BinaryOp::Sub: return a - alpha * b;
        case BinaryOp::Mul: return a * b;
        case BinaryOp::Div: return a / b;
        case BinaryOp::Pow: return std::pow(a, b);
        case BinaryOp::Minimum: return std::min(a, b);
        case BinaryOp::Maximum: return std::max(a, b);
        case BinaryOp::Atan2: return std::atan2(a, b);
        case BinaryOp::Fmod: return std::fmod(a, b);
        case BinaryOp::Remainder: return a - b * std::floor(a / b);
        case BinaryOp::FloorDivide: return std::floor(a / b);
    }
    return a;
}

int64_t flat_index(const std::vector<int64_t>& index,
                   const std::vector<int64_t>& sizes) {
    int64_t flat = 0;
    int64_t stride = 1;
    const int64_t offset = static_cast<int64_t>(index.size()) - static_cast<int64_t>(sizes.size());
    for (size_t i = sizes.size(); i-- > 0;) {
        int64_t coordinate = 0;
        if (offset >= 0 && offset + static_cast<int64_t>(i) < static_cast<int64_t>(index.size())) {
            coordinate = index[static_cast<size_t>(offset) + i];
        }
        if (sizes[i] == 1) coordinate = 0;  // broadcast
        flat += coordinate * stride;
        stride *= sizes[i];
    }
    return flat;
}

std::vector<int64_t> unravel(int64_t linear, const std::vector<int64_t>& sizes,
                             int64_t dim, bool drop_dim) {
    std::vector<int64_t> index(sizes.size());
    for (size_t i = sizes.size(); i-- > 0;) {
        if (drop_dim && static_cast<int64_t>(i) == dim) continue;
        index[i] = linear % sizes[i];
        linear /= sizes[i];
    }
    return index;
}

DType resolve_dtype(DType requested, DType fallback) {
    switch (requested) {
        case ScalarType::Undefined:
        case ScalarType::ComplexFloat:
        case ScalarType::ComplexDouble:
        case ScalarType::ComplexHalf:
        case ScalarType::BComplex32:
        case ScalarType::Float8_e4m3fn:
        case ScalarType::Float8_e5m2:
        case ScalarType::Float8_e4m3fnuz:
        case ScalarType::Float8_e5m2fnuz:
        case ScalarType::Float8_e8m0fnu:
        case ScalarType::QInt8:
        case ScalarType::QUInt8:
        case ScalarType::QInt32:
        case ScalarType::QUInt2x4:
        case ScalarType::QUInt4x2:
        case ScalarType::QUInt1x8:
            return fallback == ScalarType::Undefined ? ScalarType::Float32 : fallback;
        default:
            return requested;
    }
}

DCode dtype_code(DType dtype) {
    switch (dtype) {
        case ScalarType::Float32: return DCode::Float32;
        case ScalarType::Float64: return DCode::Float64;
        case ScalarType::Float16: return DCode::Float16;
        case ScalarType::BFloat16: return DCode::BFloat16;
        case ScalarType::Int32: return DCode::Int32;
        case ScalarType::Int64: return DCode::Int64;
        case ScalarType::Int8: return DCode::Int8;
        case ScalarType::UInt8: return DCode::UInt8;
        case ScalarType::Int16: return DCode::Int16;
        case ScalarType::Bool: return DCode::Bool;
        default: return DCode::Float32;
    }
}

size_t dtype_size(DCode code) {
    switch (code) {
        case DCode::Float64: case DCode::Int64: return 8;
        case DCode::Float16: case DCode::BFloat16: case DCode::Int16: return 2;
        case DCode::Int8: case DCode::UInt8: case DCode::Bool: return 1;
        default: return 4;
    }
}

const char* dtype_name(DCode code) {
    switch (code) {
        case DCode::Float32: return "f32";
        case DCode::Float64: return "f64";
        case DCode::Float16: return "f16";
        case DCode::BFloat16: return "bf16";
        case DCode::Int32: return "i32";
        case DCode::Int64: return "i64";
        case DCode::Int8: return "i8";
        case DCode::UInt8: return "u8";
        case DCode::Int16: return "i16";
        case DCode::Bool: return "bool";
    }
    return "unknown";
}

Geometry Geometry::of(const Tensor& tensor) {
    Geometry geometry;
    geometry.dims = static_cast<int>(std::min<size_t>(kMaxDims, tensor.dim()));
    const auto sizes = tensor.sizes().vec();
    const auto strides = tensor.strides();
    for (int i = 0; i < geometry.dims; ++i) {
        geometry.sizes[i] = sizes[sizes.size() - geometry.dims + i];
        geometry.strides[i] = strides[strides.size() - geometry.dims + i];
    }
    return geometry;
}

void host_launch_unary(const Tensor& input, Tensor& output, UnaryOp op, double scalar) {
    check(output.is_contiguous(), "unary kernel needs a contiguous output");
    auto values = values_of(input);
    for (double& value : values) value = apply_unary(op, value, scalar);
    publish(output, host_result(output, output.sizes().vec(), values, output.dtype()));
    note_device_launch();
}

void host_launch_pow_scalar(const Tensor& input, Tensor& output, double exponent) {
    auto values = values_of(input);
    for (double& value : values) value = std::pow(value, exponent);
    publish(output, host_result(output, output.sizes().vec(), values, output.dtype()));
    note_device_launch();
}

void host_launch_binary(const Tensor& lhs, const Tensor& rhs, Tensor& output,
                   BinaryOp op, double alpha) {
    auto left = values_of(lhs);
    auto right = values_of(rhs);
    const auto out_sizes = output.sizes().vec();
    const int64_t count = output.numel();
    std::vector<double> result(count);
    for (int64_t i = 0; i < count; ++i) {
        const auto index = unravel(i, out_sizes, -1, false);
        result[i] = apply_binary(op, left[flat_index(index, lhs.sizes().vec())],
                                 right[flat_index(index, rhs.sizes().vec())], alpha);
    }
    publish(output, host_result(output, out_sizes, result, output.dtype()));
    note_device_launch();
}

void host_launch_affine(const Tensor& input, Tensor& output, double scale, double bias) {
    auto values = values_of(input);
    for (double& value : values) value = value * scale + bias;
    publish(output, host_result(output, output.sizes().vec(), values, output.dtype()));
    note_device_launch();
}

void host_launch_reduce(const Tensor& input, Tensor& output, int64_t dim,
                   ReduceOp op, bool keepdim) {
    auto values = values_of(input);
    auto sizes = input.sizes().vec();
    if (dim < 0) dim += static_cast<int64_t>(sizes.size());
    check(dim >= 0 && dim < static_cast<int64_t>(sizes.size()), "reduction axis out of range");
    int64_t before = 1, after = 1;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (static_cast<int64_t>(i) == dim) continue;
        if (static_cast<int64_t>(i) < dim) before *= sizes[i];
        else after *= sizes[i];
    }
    std::vector<int64_t> result_sizes;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (static_cast<int64_t>(i) == dim) {
            if (keepdim) result_sizes.push_back(1);
        } else {
            result_sizes.push_back(sizes[i]);
        }
    }
    std::vector<double> result(static_cast<size_t>(before * after));
    for (int64_t o = 0; o < before; ++o) {
        for (int64_t a = 0; a < after; ++a) {
            double acc = op == ReduceOp::Max || op == ReduceOp::Min
                ? (op == ReduceOp::Max ? -INFINITY : INFINITY)
                : (op == ReduceOp::Prod ? 1.0 : 0.0);
            for (int64_t d = 0; d < sizes[dim]; ++d) {
                const double value = values[static_cast<size_t>((o * sizes[dim] + d) * after + a)];
                switch (op) {
                    case ReduceOp::Sum: case ReduceOp::Mean: acc += value; break;
                    case ReduceOp::Max: acc = std::max(acc, value); break;
                    case ReduceOp::Min: acc = std::min(acc, value); break;
                    case ReduceOp::Prod: acc *= value; break;
                }
            }
            if (op == ReduceOp::Mean) acc /= static_cast<double>(sizes[dim]);
            result[static_cast<size_t>(o * after + a)] = acc;
        }
    }
    publish(output, host_result(output, result_sizes, result, output.dtype()));
    note_device_launch();
}

void host_launch_reduce_all(const Tensor& input, Tensor& output, ReduceOp op) {
    auto values = values_of(input);
    check(!values.empty(), "cannot reduce an empty tensor");
    double acc = op == ReduceOp::Max ? -INFINITY
        : (op == ReduceOp::Min ? INFINITY : (op == ReduceOp::Prod ? 1.0 : 0.0));
    for (double value : values) {
        switch (op) {
            case ReduceOp::Sum: case ReduceOp::Mean: acc += value; break;
            case ReduceOp::Max: acc = std::max(acc, value); break;
            case ReduceOp::Min: acc = std::min(acc, value); break;
            case ReduceOp::Prod: acc *= value; break;
        }
    }
    if (op == ReduceOp::Mean) acc /= static_cast<double>(values.size());
    publish(output, host_result(output, {}, {acc}, output.dtype()));
    note_device_launch();
}

void host_launch_arg_reduce(const Tensor& input, Tensor& output, int64_t dim,
                            bool keepdim, bool is_max) {
    auto values = values_of(input);
    const auto sizes = input.sizes().vec();
    check(!values.empty(), "cannot reduce an empty tensor");
    std::vector<double> result(static_cast<size_t>(output.numel()));
    if (dim < 0) {
        int64_t best = 0;
        for (int64_t i = 1; i < static_cast<int64_t>(values.size()); ++i) {
            const bool better = is_max ? values[i] > values[static_cast<size_t>(best)]
                                       : values[i] < values[static_cast<size_t>(best)];
            if (better) best = i;
        }
        result[0] = static_cast<double>(best);
    } else {
        int64_t before = 1, after = 1;
        for (size_t i = 0; i < sizes.size(); ++i) {
            if (static_cast<int64_t>(i) < dim) before *= sizes[i];
            else if (static_cast<int64_t>(i) > dim) after *= sizes[i];
        }
        const int64_t along = sizes[static_cast<size_t>(dim)];
        for (int64_t o = 0; o < before; ++o) {
            for (int64_t a = 0; a < after; ++a) {
                int64_t best = 0;
                double acc = values[static_cast<size_t>((o * along) * after + a)];
                for (int64_t d = 1; d < along; ++d) {
                    const double candidate =
                        values[static_cast<size_t>((o * along + d) * after + a)];
                    const bool better = is_max ? candidate > acc : candidate < acc;
                    if (better) { acc = candidate; best = d; }
                }
                result[static_cast<size_t>(o * after + a)] = static_cast<double>(best);
            }
        }
    }
    (void)keepdim;
    publish(output, host_result(output, output.sizes().vec(), result, ScalarType::Int64));
    note_device_launch();
}

void host_launch_cumulative(const Tensor& input, Tensor& output, int64_t dim,
                            bool product) {
    auto values = values_of(input);
    const auto sizes = input.sizes().vec();
    if (dim < 0) dim += static_cast<int64_t>(sizes.size());
    int64_t before = 1, after = 1;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (static_cast<int64_t>(i) < dim) before *= sizes[i];
        else if (static_cast<int64_t>(i) > dim) after *= sizes[i];
    }
    const int64_t along = sizes[static_cast<size_t>(dim)];
    for (int64_t o = 0; o < before; ++o) {
        for (int64_t a = 0; a < after; ++a) {
            double acc = product ? 1.0 : 0.0;
            for (int64_t d = 0; d < along; ++d) {
                const size_t at = static_cast<size_t>((o * along + d) * after + a);
                acc = product ? acc * values[at] : acc + values[at];
                values[at] = acc;
            }
        }
    }
    publish(output, host_result(output, output.sizes().vec(), values, output.dtype()));
    note_device_launch();
}

void host_launch_logsumexp(const Tensor& input, Tensor& output,
                           const std::vector<int64_t>& dim, bool keepdim) {
    auto values = values_of(input);
    const auto in_sizes = input.sizes().vec();
    const auto out_sizes = output.sizes().vec();
    const int64_t out_count = output.numel();
    std::vector<double> maximum(static_cast<size_t>(out_count), -INFINITY);
    std::vector<double> total(static_cast<size_t>(out_count), 0.0);
    std::vector<bool> reduced(in_sizes.size(), false);
    for (int64_t axis : dim) {
        int64_t resolved = axis < 0 ? axis + static_cast<int64_t>(in_sizes.size()) : axis;
        reduced[static_cast<size_t>(resolved)] = true;
    }
    auto out_flat = [&](const std::vector<int64_t>& coordinates) -> int64_t {
        std::vector<int64_t> kept;
        for (size_t i = 0; i < coordinates.size(); ++i) {
            if (!reduced[i]) kept.push_back(coordinates[i]);
        }
        if (out_sizes.empty()) return 0;
        return flat_index(kept, out_sizes);
    };
    for (int64_t i = 0; i < static_cast<int64_t>(values.size()); ++i) {
        const auto coordinates = unravel(i, in_sizes, -1, false);
        const int64_t slot = out_flat(coordinates);
        maximum[static_cast<size_t>(slot)] =
            std::max(maximum[static_cast<size_t>(slot)], values[static_cast<size_t>(i)]);
    }
    for (int64_t i = 0; i < static_cast<int64_t>(values.size()); ++i) {
        const auto coordinates = unravel(i, in_sizes, -1, false);
        const int64_t slot = out_flat(coordinates);
        total[static_cast<size_t>(slot)] +=
            std::exp(values[static_cast<size_t>(i)] - maximum[static_cast<size_t>(slot)]);
    }
    std::vector<double> result(static_cast<size_t>(out_count));
    for (int64_t i = 0; i < out_count; ++i) {
        result[static_cast<size_t>(i)] =
            std::log(total[static_cast<size_t>(i)]) + maximum[static_cast<size_t>(i)];
    }
    (void)keepdim;
    publish(output, host_result(output, output.sizes().vec(), result, output.dtype()));
    note_device_launch();
}

void host_launch_softmax(const Tensor& input, Tensor& output, int64_t dim, bool log) {
    auto values = values_of(input);
    auto sizes = input.sizes().vec();
    if (dim < 0) dim += static_cast<int64_t>(sizes.size());
    check(dim >= 0 && dim < static_cast<int64_t>(sizes.size()), "softmax axis out of range");
    int64_t before = 1, after = 1;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (static_cast<int64_t>(i) < dim) before *= sizes[i];
        else if (static_cast<int64_t>(i) > dim) after *= sizes[i];
    }
    for (int64_t o = 0; o < before; ++o) {
        for (int64_t a = 0; a < after; ++a) {
            double maximum = -INFINITY;
            for (int64_t d = 0; d < sizes[dim]; ++d) {
                maximum = std::max(maximum, values[static_cast<size_t>((o * sizes[dim] + d) * after + a)]);
            }
            double total = 0.0;
            for (int64_t d = 0; d < sizes[dim]; ++d) {
                total += std::exp(values[static_cast<size_t>((o * sizes[dim] + d) * after + a)] - maximum);
            }
            for (int64_t d = 0; d < sizes[dim]; ++d) {
                const size_t at = static_cast<size_t>((o * sizes[dim] + d) * after + a);
                const double probability = std::exp(values[at] - maximum) / total;
                values[at] = log ? std::log(probability) : probability;
            }
        }
    }
    publish(output, host_result(output, output.sizes().vec(), values, output.dtype()));
    note_device_launch();
}

void host_launch_fill(Tensor& output, double value) {
    check(output.is_contiguous(), "fill kernel needs a contiguous output");
    Tensor host = host_tensor(output.sizes().vec(), output.dtype());
    store_values(host, std::vector<double>(static_cast<size_t>(output.numel()), value));
    publish(output, host);
    note_device_launch();
}

void host_launch_strided_copy(Tensor& dst, const Tensor& src) {
    Tensor source_view = raw_host_view(src);
    Tensor target_view = raw_host_view(dst);
    auto source = source_view.data_ptr();
    auto target = target_view.data_ptr();
    const auto item = elementSize(dst.dtype());
    const auto target_sizes = dst.sizes().vec();
    const auto source_sizes = src.sizes().vec();
    const int64_t count = dst.numel();
    std::vector<uint8_t> buffer(static_cast<size_t>(count) * item);
    for (int64_t i = 0; i < count; ++i) {
        const auto index = unravel(i, target_sizes, -1, false);
        const int64_t s = flat_index(index, source_sizes);
        std::memcpy(buffer.data() + i * item,
                    static_cast<const uint8_t*>(source) + s * item, item);
    }
    std::memcpy(target, buffer.data(), buffer.size());
    flush_raw_view(dst, target_view);
    note_device_launch();
}

void host_launch_cast(const Tensor& src, Tensor& dst) {
    auto values = values_of(src);
    publish(dst, host_result(dst, dst.sizes().vec(), values, dst.dtype()));
    note_device_launch();
}

void host_launch_matmul(const Tensor& a, const Tensor& b, Tensor& out,
                   bool transpose_a, bool transpose_b) {
    auto left = values_of(a);
    auto right = values_of(b);
    const auto as = a.sizes().vec();
    const auto bs = b.sizes().vec();
    const int64_t rows = transpose_a ? as[1] : as[0];
    const int64_t inner = transpose_a ? as[0] : as[1];
    const int64_t cols = transpose_b ? bs[0] : bs[1];
    std::vector<double> result(static_cast<size_t>(rows * cols), 0.0);
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t k = 0; k < inner; ++k) {
            const double av = left[static_cast<size_t>(transpose_a ? k * as[1] + i : i * as[1] + k)];
            for (int64_t j = 0; j < cols; ++j) {
                const double bv = right[static_cast<size_t>(transpose_b ? j * bs[1] + k : k * bs[1] + j)];
                result[static_cast<size_t>(i * cols + j)] += av * bv;
            }
        }
    }
    publish(out, host_result(out, out.sizes().vec(), result, out.dtype()));
    note_device_launch();
}

void host_launch_batched_matmul(const Tensor& a, const Tensor& b, Tensor& out) {
    auto left = values_of(a);
    auto right = values_of(b);
    const auto as = a.sizes().vec();
    const auto bs = b.sizes().vec();
    const int64_t batch = as[0], rows = as[1], inner = as[2], cols = bs[2];
    std::vector<double> result(static_cast<size_t>(batch * rows * cols), 0.0);
    for (int64_t n = 0; n < batch; ++n) {
        for (int64_t i = 0; i < rows; ++i) {
            for (int64_t k = 0; k < inner; ++k) {
                const double av = left[static_cast<size_t>((n * rows + i) * inner + k)];
                for (int64_t j = 0; j < cols; ++j) {
                    result[static_cast<size_t>((n * rows + i) * cols + j)] +=
                        av * right[static_cast<size_t>((n * inner + k) * cols + j)];
                }
            }
        }
    }
    publish(out, host_result(out, out.sizes().vec(), result, out.dtype()));
    note_device_launch();
}

void host_launch_layer_norm(const Tensor& input, const Tensor& weight,
                       const Tensor& bias, Tensor& output,
                       const std::vector<int64_t>& normalized_shape, double eps) {
    auto values = values_of(input);
    auto scale = values_of(weight);
    auto shift = values_of(bias);
    const auto sizes = input.sizes().vec();
    const int64_t last = normalized_shape.empty() ? 1 : normalized_shape.back();
    const int64_t rows = input.numel() / last;
    for (int64_t row = 0; row < rows; ++row) {
        double mean = 0.0;
        for (int64_t i = 0; i < last; ++i) mean += values[static_cast<size_t>(row * last + i)];
        mean /= static_cast<double>(last);
        double variance = 0.0;
        for (int64_t i = 0; i < last; ++i) {
            const double delta = values[static_cast<size_t>(row * last + i)] - mean;
            variance += delta * delta;
        }
        variance /= static_cast<double>(last);
        const double inv = 1.0 / std::sqrt(variance + eps);
        for (int64_t i = 0; i < last; ++i) {
            const size_t at = static_cast<size_t>(row * last + i);
            values[at] = (values[at] - mean) * inv * scale[static_cast<size_t>(i)]
                         + shift[static_cast<size_t>(i)];
        }
    }
    (void)sizes;
    publish(output, host_result(output, output.sizes().vec(), values, output.dtype()));
    note_device_launch();
}

void host_launch_native_layer_norm(const Tensor& input, const Tensor& weight,
                                   const Tensor& bias, Tensor& output, Tensor& mean,
                                   Tensor& rstd,
                                   const std::vector<int64_t>& normalized_shape,
                                   double eps) {
    auto values = values_of(input);
    auto scale = values_of(weight);
    auto shift = values_of(bias);
    const int64_t last = normalized_shape.empty() ? 1 : normalized_shape.back();
    const int64_t rows = input.numel() / last;
    std::vector<double> means(static_cast<size_t>(rows));
    std::vector<double> rstds(static_cast<size_t>(rows));
    for (int64_t row = 0; row < rows; ++row) {
        double average = 0.0;
        for (int64_t i = 0; i < last; ++i)
            average += values[static_cast<size_t>(row * last + i)];
        average /= static_cast<double>(last);
        double variance = 0.0;
        for (int64_t i = 0; i < last; ++i) {
            const double delta = values[static_cast<size_t>(row * last + i)] - average;
            variance += delta * delta;
        }
        variance /= static_cast<double>(last);
        const double inv = 1.0 / std::sqrt(variance + eps);
        means[static_cast<size_t>(row)] = average;
        rstds[static_cast<size_t>(row)] = inv;
        for (int64_t i = 0; i < last; ++i) {
            const size_t at = static_cast<size_t>(row * last + i);
            values[at] = (values[at] - average) * inv * scale[static_cast<size_t>(i)]
                         + shift[static_cast<size_t>(i)];
        }
    }
    publish(output, host_result(output, output.sizes().vec(), values, output.dtype()));
    Tensor mean_host = host_tensor({rows}, mean.dtype());
    store_values(mean_host, means);
    publish(mean, mean_host);
    Tensor rstd_host = host_tensor({rows}, rstd.dtype());
    store_values(rstd_host, rstds);
    publish(rstd, rstd_host);
    note_device_launch();
}

// Dispatch between the staged host kernels and direct operator-library calls.
// The vendor implementations return false when they do not cover a shape or
// an operator family, in which case the staged kernel handles it. A vendor
// call that rejects its operands may throw; that also falls back.

namespace {

template <typename Fn>
bool direct(Fn&& fn) {
    try {
        return fn();
    } catch (...) {
        return false;
    }
}

} // namespace

void launch_unary(const Tensor& input, Tensor& output, UnaryOp op, double scalar) {
#if defined(TP_GCU_SIMULATION)
    host_launch_unary(input, output, op, scalar);
#else
    if (!direct([&] { return vendor_launch_unary(input, output, op, scalar); }))
        host_launch_unary(input, output, op, scalar);
#endif
}

void launch_pow_scalar(const Tensor& input, Tensor& output, double exponent) {
#if defined(TP_GCU_SIMULATION)
    host_launch_pow_scalar(input, output, exponent);
#else
    if (!direct([&] { return vendor_launch_pow_scalar(input, output, exponent); }))
        host_launch_pow_scalar(input, output, exponent);
#endif
}

void launch_binary(const Tensor& lhs, const Tensor& rhs, Tensor& output,
                   BinaryOp op, double alpha) {
#if defined(TP_GCU_SIMULATION)
    host_launch_binary(lhs, rhs, output, op, alpha);
#else
    if (!direct([&] { return vendor_launch_binary(lhs, rhs, output, op, alpha); }))
        host_launch_binary(lhs, rhs, output, op, alpha);
#endif
}

void launch_affine(const Tensor& input, Tensor& output, double scale, double bias) {
#if defined(TP_GCU_SIMULATION)
    host_launch_affine(input, output, scale, bias);
#else
    if (!direct([&] { return vendor_launch_affine(input, output, scale, bias); }))
        host_launch_affine(input, output, scale, bias);
#endif
}

void launch_reduce(const Tensor& input, Tensor& output, int64_t dim,
                   ReduceOp op, bool keepdim) {
#if defined(TP_GCU_SIMULATION)
    host_launch_reduce(input, output, dim, op, keepdim);
#else
    if (!direct([&] { return vendor_launch_reduce(input, output, dim, op, keepdim); }))
        host_launch_reduce(input, output, dim, op, keepdim);
#endif
}

void launch_reduce_all(const Tensor& input, Tensor& output, ReduceOp op) {
#if defined(TP_GCU_SIMULATION)
    host_launch_reduce_all(input, output, op);
#else
    if (!direct([&] { return vendor_launch_reduce_all(input, output, op); }))
        host_launch_reduce_all(input, output, op);
#endif
}

void launch_softmax(const Tensor& input, Tensor& output, int64_t dim, bool log) {
#if defined(TP_GCU_SIMULATION)
    host_launch_softmax(input, output, dim, log);
#else
    if (!direct([&] { return vendor_launch_softmax(input, output, dim, log); }))
        host_launch_softmax(input, output, dim, log);
#endif
}

void launch_fill(Tensor& output, double value) {
#if defined(TP_GCU_SIMULATION)
    host_launch_fill(output, value);
#else
    if (!direct([&] { return vendor_launch_fill(output, value); }))
        host_launch_fill(output, value);
#endif
}

void launch_strided_copy(Tensor& dst, const Tensor& src) {
#if defined(TP_GCU_SIMULATION)
    host_launch_strided_copy(dst, src);
#else
    if (!direct([&] { return vendor_launch_strided_copy(dst, src); }))
        host_launch_strided_copy(dst, src);
#endif
}

void launch_cast(const Tensor& src, Tensor& dst) {
#if defined(TP_GCU_SIMULATION)
    host_launch_cast(src, dst);
#else
    if (!direct([&] { return vendor_launch_cast(src, dst); }))
        host_launch_cast(src, dst);
#endif
}

void launch_matmul(const Tensor& a, const Tensor& b, Tensor& out,
                   bool transpose_a, bool transpose_b) {
#if defined(TP_GCU_SIMULATION)
    host_launch_matmul(a, b, out, transpose_a, transpose_b);
#else
    if (!direct([&] { return vendor_launch_matmul(a, b, out, transpose_a, transpose_b); }))
        host_launch_matmul(a, b, out, transpose_a, transpose_b);
#endif
}

void launch_batched_matmul(const Tensor& a, const Tensor& b, Tensor& out) {
#if defined(TP_GCU_SIMULATION)
    host_launch_batched_matmul(a, b, out);
#else
    if (!direct([&] { return vendor_launch_batched_matmul(a, b, out); }))
        host_launch_batched_matmul(a, b, out);
#endif
}

void launch_layer_norm(const Tensor& input, const Tensor& weight,
                       const Tensor& bias, Tensor& output,
                       const std::vector<int64_t>& normalized_shape, double eps) {
#if defined(TP_GCU_SIMULATION)
    host_launch_layer_norm(input, weight, bias, output, normalized_shape, eps);
#else
    if (!direct([&] {
            return vendor_launch_layer_norm(input, weight, bias, output,
                                            normalized_shape, eps);
        }))
        host_launch_layer_norm(input, weight, bias, output, normalized_shape, eps);
#endif
}

void launch_native_layer_norm(const Tensor& input, const Tensor& weight,
                              const Tensor& bias, Tensor& output, Tensor& mean,
                              Tensor& rstd,
                              const std::vector<int64_t>& normalized_shape,
                              double eps) {
#if defined(TP_GCU_SIMULATION)
    host_launch_native_layer_norm(input, weight, bias, output, mean, rstd,
                                  normalized_shape, eps);
#else
    if (!direct([&] {
            return vendor_launch_native_layer_norm(input, weight, bias, output,
                                                   mean, rstd, normalized_shape, eps);
        }))
        host_launch_native_layer_norm(input, weight, bias, output, mean, rstd,
                                      normalized_shape, eps);
#endif
}

void launch_arg_reduce(const Tensor& input, Tensor& output, int64_t dim,
                       bool keepdim, bool is_max) {
#if defined(TP_GCU_SIMULATION)
    host_launch_arg_reduce(input, output, dim, keepdim, is_max);
#else
    if (!direct([&] { return vendor_launch_arg_reduce(input, output, dim, keepdim, is_max); }))
        host_launch_arg_reduce(input, output, dim, keepdim, is_max);
#endif
}

void launch_cumulative(const Tensor& input, Tensor& output, int64_t dim, bool product) {
#if defined(TP_GCU_SIMULATION)
    host_launch_cumulative(input, output, dim, product);
#else
    if (!direct([&] { return vendor_launch_cumulative(input, output, dim, product); }))
        host_launch_cumulative(input, output, dim, product);
#endif
}

void launch_logsumexp(const Tensor& input, Tensor& output,
                      const std::vector<int64_t>& dim, bool keepdim) {
#if defined(TP_GCU_SIMULATION)
    host_launch_logsumexp(input, output, dim, keepdim);
#else
    if (!direct([&] { return vendor_launch_logsumexp(input, output, dim, keepdim); }))
        host_launch_logsumexp(input, output, dim, keepdim);
#endif
}

} // namespace gcu
} // namespace tensorplay
