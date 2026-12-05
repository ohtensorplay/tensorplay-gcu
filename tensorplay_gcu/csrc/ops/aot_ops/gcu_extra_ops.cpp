// Second group of operator kernels: comparisons, selection, joining, layout
// movement, indexing and sorting. Each one tries the operator-library call and
// hands the call to the operator's host implementation when the library does
// not cover the operands.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <tuple>
#include <vector>

#include "CpuFallback.h"
#include "gcu/gcu_caching_allocator.h"
#include "ops/aot_ops/gcu_ops.h"
#include "gcu/gcu_functions.h"
#include "gcu/gcu_rng.h"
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
#endif

Tensor make_like(const Tensor& like, const std::vector<int64_t>& sizes, DType dtype) {
    const int index = like.device().is_privateuse1()
        ? static_cast<int>(like.device().index()) : current_device();
    const size_t bytes = static_cast<size_t>(numel_of(sizes)) * elementSize(dtype);
    Storage storage(bytes, &CachingAllocator::instance(),
                    Device(DeviceType::PrivateUse1, index));
    return Tensor(std::move(storage), sizes, dtype);
}

#if !defined(TP_GCU_SIMULATION)

inline bool debug_vendor() {
    static const bool on = std::getenv("TP_GCU_VENDOR_DEBUG") != nullptr;
    return on;
}

inline void report(const char* op, topsatenStatus_t status) {
    if (debug_vendor()) std::fprintf(stderr, "[vendor] %s status=%d\n", op, (int)status);
}

#endif

enum class Compare { Eq, Ne, Lt, Le, Gt, Ge };

#if !defined(TP_GCU_SIMULATION)
// The operator library reads plain buffers, so operands described by a
// strided view are first written out densely.
Tensor materialize(const Tensor& tensor) {
    if (tensor.is_contiguous()) return tensor;
    Tensor dense = make_like(tensor, tensor.sizes().vec(), tensor.dtype());
    dense.copy_(tensor);
    return dense;
}

// The operator library indexes with 32-bit integers; framework index tensors
// are 64-bit wide.
Tensor narrow_index(const Tensor& index) {
    Tensor dense = materialize(index);
    if (dense.dtype() == ScalarType::Int32) return dense;
    Tensor narrowed = make_like(index, index.sizes().vec(), ScalarType::Int32);
    launch_cast(dense, narrowed);
    return narrowed;
}

Tensor widen_index(const Tensor& index) {
    Tensor widened = make_like(index, index.sizes().vec(), ScalarType::Int64);
    launch_cast(index, widened);
    return widened;
}


topsatenStatus_t compare_tensors(topsatenTensor& out, const topsatenTensor& lhs,
                                 const topsatenTensor& rhs, Compare op) {
    switch (op) {
        case Compare::Eq: return topsatenEq(out, lhs, rhs, vendor::stream());
        case Compare::Ne: return topsatenNe(out, lhs, rhs, vendor::stream());
        case Compare::Lt: return topsatenLt(out, lhs, rhs, vendor::stream());
        case Compare::Le: return topsatenLe(out, lhs, rhs, vendor::stream());
        case Compare::Gt: return topsatenGt(out, lhs, rhs, vendor::stream());
        case Compare::Ge: return topsatenGe(out, lhs, rhs, vendor::stream());
    }
    return TOPSATEN_STATUS_SUCCESS;
}

topsatenStatus_t compare_scalar(topsatenTensor& out, const topsatenTensor& lhs,
                                const topsatenScalar_t& rhs, Compare op) {
    switch (op) {
        case Compare::Eq: return topsatenEq(out, lhs, rhs, vendor::stream());
        case Compare::Ne: return topsatenNe(out, lhs, rhs, vendor::stream());
        case Compare::Lt: return topsatenLt(out, lhs, rhs, vendor::stream());
        case Compare::Le: return topsatenLe(out, lhs, rhs, vendor::stream());
        case Compare::Gt: return topsatenGt(out, lhs, rhs, vendor::stream());
        case Compare::Ge: return topsatenGe(out, lhs, rhs, vendor::stream());
    }
    return TOPSATEN_STATUS_SUCCESS;
}

std::optional<Tensor> vendor_compare_tensors(const Tensor& lhs, const Tensor& rhs,
                                             Compare op) {
    if (!direct_launches_enabled()) return std::nullopt;
    if (!supported(lhs) || !supported(rhs)) return std::nullopt;
    if (!lhs.is_contiguous() || !rhs.is_contiguous()) return std::nullopt;
    const auto sizes = broadcast_sizes(lhs.sizes().vec(), rhs.sizes().vec());
    if (sizes != lhs.sizes().vec() || sizes != rhs.sizes().vec()) return std::nullopt;
    Tensor out = make_like(lhs, sizes, ScalarType::Bool);
    std::vector<int64_t> a_sizes, a_strides, b_sizes, b_strides, o_sizes, o_strides;
    topsatenTensor left = view_of(lhs, a_sizes, a_strides);
    topsatenTensor right = view_of(rhs, b_sizes, b_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    if (!ok(compare_tensors(target, left, right, op))) return std::nullopt;
    return out;
}

std::optional<Tensor> vendor_compare_scalar(const Tensor& lhs, const Scalar& rhs,
                                            Compare op) {
    if (!direct_launches_enabled()) return std::nullopt;
    if (!supported(lhs) || !lhs.is_contiguous()) return std::nullopt;
    Tensor out = make_like(lhs, lhs.sizes().vec(), ScalarType::Bool);
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides;
    topsatenTensor left = view_of(lhs, a_sizes, a_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    if (!ok(compare_scalar(target, left, scalar_of(rhs.toDouble(), lhs.dtype()), op))) {
        return std::nullopt;
    }
    return out;
}

std::optional<Tensor> vendor_where(const Tensor& condition, const Tensor& self,
                                   const Tensor& other) {
    if (!direct_launches_enabled()) return std::nullopt;
    if (!supported(condition) || !supported(self) || !supported(other)) return std::nullopt;
    Tensor cond_c = ensure_dense(condition);
    Tensor self_c = ensure_dense(self);
    Tensor other_c = ensure_dense(other);
    DType out_dt = self_c.dtype();
    if (other_c.dtype() != out_dt) {
        if (other_c.dtype() == ScalarType::Float64 || out_dt == ScalarType::Float64) {
            out_dt = ScalarType::Float64;
        } else if (other_c.dtype() == ScalarType::Float32 || out_dt == ScalarType::Float32) {
            out_dt = ScalarType::Float32;
        } else if (other_c.dtype() == ScalarType::BFloat16 || out_dt == ScalarType::BFloat16) {
            out_dt = (other_c.dtype() == ScalarType::Float16 || out_dt == ScalarType::Float16)
                         ? ScalarType::Float32 : ScalarType::BFloat16;
        } else if (other_c.dtype() == ScalarType::Float16 || out_dt == ScalarType::Float16) {
            out_dt = ScalarType::Float16;
        }
    }
    if (self_c.dtype() != out_dt) {
        Tensor cast = make_like(self_c, self_c.sizes().vec(), out_dt);
        launch_cast(self_c, cast);
        self_c = cast;
    }
    if (other_c.dtype() != out_dt) {
        Tensor cast = make_like(other_c, other_c.sizes().vec(), out_dt);
        launch_cast(other_c, cast);
        other_c = cast;
    }
    std::vector<int64_t> sizes = broadcast_sizes(
        broadcast_sizes(cond_c.sizes().vec(), self_c.sizes().vec()),
        other_c.sizes().vec());
    Tensor out = make_like(self_c, sizes, out_dt);
    TensorView target(out), cond(cond_c), lhs(self_c), rhs(other_c);
    if (!ok(topsatenWhere(target, cond, lhs, rhs, vendor::stream()))) return std::nullopt;
    return out;
}

std::optional<Tensor> vendor_clamp(const Tensor& self, const Scalar& low,
                                   const Scalar& high) {
    if (!direct_launches_enabled()) return std::nullopt;
    if (!supported(self) || !self.is_contiguous()) return std::nullopt;
    Tensor out = make_like(self, self.sizes().vec(), self.dtype());
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    if (!ok(topsatenClamp(target, source, scalar_of(low.toDouble(), self.dtype()),
                          scalar_of(high.toDouble(), self.dtype()),
                          vendor::stream()))) {
        return std::nullopt;
    }
    return out;
}

std::optional<Tensor> vendor_cat(const std::vector<Tensor>& tensors, int64_t dim,
                                 const std::vector<int64_t>& sizes) {
    if (!direct_launches_enabled() || tensors.empty()) return std::nullopt;
    DType dtype = tensors.front().dtype();
    std::vector<std::vector<int64_t>> shape_storage, stride_storage;
    shape_storage.reserve(tensors.size());
    stride_storage.reserve(tensors.size());
    std::vector<topsatenTensor> views;
    views.reserve(tensors.size());
    for (const auto& tensor : tensors) {
        if (!supported(tensor) || tensor.dtype() != dtype || !tensor.is_contiguous()) {
            return std::nullopt;
        }
        shape_storage.emplace_back();
        stride_storage.emplace_back();
        views.push_back(view_of(tensor, shape_storage.back(), stride_storage.back()));
    }
    Tensor out = make_like(tensors.front(), sizes, dtype);
    std::vector<int64_t> o_sizes, o_strides;
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    if (!ok(topsatenCat(target, views, dim, vendor::stream()))) return std::nullopt;
    return out;
}

std::optional<Tensor> vendor_stack(const std::vector<Tensor>& tensors, int64_t dim,
                                   const std::vector<int64_t>& sizes) {
    if (!direct_launches_enabled() || tensors.empty()) return std::nullopt;
    DType dtype = tensors.front().dtype();
    std::vector<std::vector<int64_t>> shape_storage, stride_storage;
    shape_storage.reserve(tensors.size());
    stride_storage.reserve(tensors.size());
    std::vector<topsatenTensor> views;
    views.reserve(tensors.size());
    for (const auto& tensor : tensors) {
        if (!supported(tensor) || tensor.dtype() != dtype || !tensor.is_contiguous()) {
            return std::nullopt;
        }
        shape_storage.emplace_back();
        stride_storage.emplace_back();
        views.push_back(view_of(tensor, shape_storage.back(), stride_storage.back()));
    }
    Tensor out = make_like(tensors.front(), sizes, dtype);
    std::vector<int64_t> o_sizes, o_strides;
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    if (!ok(topsatenStack(target, views, dim, vendor::stream()))) return std::nullopt;
    return out;
}

std::optional<Tensor> vendor_flip(const Tensor& self, const std::vector<int64_t>& dims) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    std::vector<int64_t> axes = dims;
    Tensor out = make_like(self, self.sizes().vec(), self.dtype());
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    topsatenSize_t dimensions(axes.data(), static_cast<int64_t>(axes.size()));
    if (!ok(topsatenFlip(target, source, dimensions, vendor::stream()))) return std::nullopt;
    return out;
}

std::optional<Tensor> vendor_roll(const Tensor& self, const std::vector<int64_t>& shifts,
                                  const std::vector<int64_t>& dims) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    std::vector<int64_t> shift_list = shifts;
    std::vector<int64_t> axis_list = dims;
    if (axis_list.empty()) {
        return std::nullopt;
    }
    Tensor out = make_like(self, self.sizes().vec(), self.dtype());
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    topsatenSize_t shift_view(shift_list.data(), static_cast<int64_t>(shift_list.size()));
    topsatenSize_t axis_view(axis_list.data(), static_cast<int64_t>(axis_list.size()));
    if (!ok(topsatenRoll(target, source, shift_view, axis_view, vendor::stream()))) return std::nullopt;
    return out;
}

std::optional<Tensor> vendor_repeat(const Tensor& self,
                                    const std::vector<int64_t>& repeats,
                                    const std::vector<int64_t>& sizes) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    std::vector<int64_t> repeat_list = repeats;
    Tensor out = make_like(self, sizes, self.dtype());
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    topsatenSize_t repeat_view(repeat_list.data(), static_cast<int64_t>(repeat_list.size()));
    if (!ok(topsatenRepeat(target, source, repeat_view, vendor::stream()))) return std::nullopt;
    return out;
}

std::optional<Tensor> vendor_index_select(const Tensor& self, int64_t dim,
                                          const Tensor& index,
                                          const std::vector<int64_t>& sizes) {
    if (!direct_launches_enabled()) return std::nullopt;
    if (!supported(self) || !supported(index)) return std::nullopt;
    Tensor dense_self = materialize(self);
    Tensor dense_index = materialize(index);
    Tensor out = make_like(self, sizes, self.dtype());
    std::vector<int64_t> a_sizes, a_strides, i_sizes, i_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(dense_self, a_sizes, a_strides);
    topsatenTensor index_view = view_of(dense_index, i_sizes, i_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    if (!ok(topsatenIndexSelect(target, source, dim, index_view, vendor::stream()))) return std::nullopt;
    return out;
}

std::optional<Tensor> vendor_gather(const Tensor& self, int64_t dim,
                                    const Tensor& index, bool sparse_grad,
                                    const std::vector<int64_t>& sizes) {
    if (!direct_launches_enabled()) return std::nullopt;
    if (!supported(self) || !supported(index)) return std::nullopt;
    Tensor dense_self = materialize(self);
    Tensor dense_index = materialize(index);
    Tensor out = make_like(self, sizes, self.dtype());
    std::vector<int64_t> a_sizes, a_strides, i_sizes, i_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(dense_self, a_sizes, a_strides);
    topsatenTensor index_view = view_of(dense_index, i_sizes, i_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    if (!ok(topsatenGather(target, source, dim, index_view, sparse_grad, vendor::stream()))) {
        return std::nullopt;
    }
    return out;
}

std::optional<std::tuple<Tensor, Tensor>> vendor_sort(const Tensor& self, int64_t dim,
                                                      bool descending, bool stable) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    Tensor values = make_like(self, self.sizes().vec(), self.dtype());
    Tensor index32 = make_like(self, self.sizes().vec(), ScalarType::Int32);
    std::vector<int64_t> a_sizes, a_strides, v_sizes, v_strides, i_sizes, i_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor value_view = view_of(values, v_sizes, v_strides);
    topsatenTensor index_view = view_of(index32, i_sizes, i_strides);
    if (!ok(topsatenSort(value_view, index_view, source, stable, dim, descending, vendor::stream()))) {
        return std::nullopt;
    }
    return std::make_tuple(values, widen_index(index32));
}

std::optional<std::tuple<Tensor, Tensor>> vendor_topk(const Tensor& self, int64_t k,
                                                      int64_t dim, bool largest,
                                                      bool sorted) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    std::vector<int64_t> sizes = self.sizes().vec();
    if (dim < 0) dim += static_cast<int64_t>(sizes.size());
    sizes[static_cast<size_t>(dim)] = k;
    Tensor values = make_like(self, sizes, self.dtype());
    Tensor index32 = make_like(self, sizes, ScalarType::Int32);
    std::vector<int64_t> a_sizes, a_strides, v_sizes, v_strides, i_sizes, i_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor value_view = view_of(values, v_sizes, v_strides);
    topsatenTensor index_view = view_of(index32, i_sizes, i_strides);
    if (!ok(topsatenTopk(value_view, index_view, source, k, dim, largest, sorted, vendor::stream()))) {
        return std::nullopt;
    }
    return std::make_tuple(values, widen_index(index32));
}

std::optional<Tensor> vendor_arg_reduce(const Tensor& self,
                                      std::optional<int64_t> dim, bool keepdim,
                                      bool is_max, const std::vector<int64_t>& sizes) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    Tensor index32 = make_like(self, sizes, ScalarType::Int32);
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor target = view_of(index32, o_sizes, o_strides);
    topsatenScalar_t axis;
    if (dim.has_value()) {
        int64_t resolved = *dim;
        if (resolved < 0) resolved += static_cast<int64_t>(self.dim());
        axis.dtype = TOPSATEN_DATA_I64;
        axis.ival = resolved;
    } else {
        axis.dtype = TOPSATEN_DATA_NONE;
    }
    const topsatenStatus_t status = is_max
        ? topsatenArgmax(target, source, axis, keepdim, vendor::stream())
        : topsatenArgmin(target, source, axis, keepdim, vendor::stream());
    report(is_max ? "argmax" : "argmin", status);
    if (!ok(status)) return std::nullopt;
    return widen_index(index32);
}

std::optional<Tensor> vendor_masked_fill(const Tensor& self, const Tensor& mask,
                                        const Scalar& value) {
    if (!direct_launches_enabled()) return std::nullopt;
    if (!supported(self) || !supported(mask)) return std::nullopt;
    if (!self.is_contiguous() || !mask.is_contiguous()) return std::nullopt;
    if (mask.sizes().vec() != self.sizes().vec()) return std::nullopt;
    Tensor out = make_like(self, self.sizes().vec(), self.dtype());
    std::vector<int64_t> a_sizes, a_strides, m_sizes, m_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor mask_view = view_of(mask, m_sizes, m_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    const topsatenStatus_t status =
        topsatenMasked_fill(target, source, mask_view,
                            scalar_of(value.toDouble(), self.dtype()), vendor::stream());
    report("masked_fill", status);
    if (!ok(status)) return std::nullopt;
    return out;
}

std::optional<Tensor> vendor_pad(const Tensor& self, const std::vector<int64_t>& pad,
                                 const std::string& mode, std::optional<double> value,
                                 const std::vector<int64_t>& sizes) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    topsatenPadMode_t pad_mode = TOPSATEN_PAD_CONSTANT;
    if (mode == "constant") pad_mode = TOPSATEN_PAD_CONSTANT;
    else if (mode == "reflect") pad_mode = TOPSATEN_PAD_REFLECT;
    else if (mode == "replicate") pad_mode = TOPSATEN_PAD_EDGE;
    else if (mode == "circular") pad_mode = TOPSATEN_PAD_CIRCULAR;
    else return std::nullopt;
    std::vector<int64_t> pad_list = pad;
    Tensor out = make_like(self, sizes, self.dtype());
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    topsatenSize_t pad_view(pad_list.data(), static_cast<int64_t>(pad_list.size()));
    const topsatenStatus_t status =
        topsatenPad(target, source, pad_view, pad_mode,
                    scalar_of(value.value_or(0.0), self.dtype()), vendor::stream());
    report("pad", status);
    if (!ok(status)) return std::nullopt;
    return out;
}

std::optional<Tensor> vendor_max_pool2d(const Tensor& self,
                                        const std::vector<int64_t>& kernel,
                                        const std::vector<int64_t>& stride,
                                        const std::vector<int64_t>& padding,
                                        const std::vector<int64_t>& dilation,
                                        bool ceil_mode,
                                        const std::vector<int64_t>& sizes) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    std::vector<int64_t> kernel_list = kernel, stride_list = stride;
    std::vector<int64_t> padding_list = padding, dilation_list = dilation;
    Tensor out = make_like(self, sizes, self.dtype());
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    topsatenSize_t kernel_view(kernel_list.data(), static_cast<int64_t>(kernel_list.size()));
    topsatenSize_t stride_view(stride_list.data(), static_cast<int64_t>(stride_list.size()));
    topsatenSize_t pad_view(padding_list.data(), static_cast<int64_t>(padding_list.size()));
    topsatenSize_t dil_view(dilation_list.data(), static_cast<int64_t>(dilation_list.size()));
    if (!ok(topsatenMaxPool2d(target, source, kernel_view, stride_view, pad_view,
                              dil_view, ceil_mode, vendor::stream()))) {
        return std::nullopt;
    }
    return out;
}

std::optional<std::tuple<Tensor, Tensor>> vendor_max_pool2d_with_indices(
    const Tensor& self, const std::vector<int64_t>& kernel,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode,
    const std::vector<int64_t>& sizes) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    std::vector<int64_t> kernel_list = kernel, stride_list = stride;
    std::vector<int64_t> padding_list = padding, dilation_list = dilation;
    Tensor out = make_like(self, sizes, self.dtype());
    Tensor indices = make_like(self, sizes, ScalarType::Int32);
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides, i_sizes, i_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    topsatenTensor index_view = view_of(indices, i_sizes, i_strides);
    topsatenSize_t kernel_view(kernel_list.data(), static_cast<int64_t>(kernel_list.size()));
    topsatenSize_t stride_view(stride_list.data(), static_cast<int64_t>(stride_list.size()));
    topsatenSize_t pad_view(padding_list.data(), static_cast<int64_t>(padding_list.size()));
    topsatenSize_t dil_view(dilation_list.data(), static_cast<int64_t>(dilation_list.size()));
    if (!ok(topsatenMaxPool2dIndices(target, index_view, source, kernel_view, stride_view,
                                     pad_view, dil_view, ceil_mode, vendor::stream()))) {
        return std::nullopt;
    }
    return std::make_tuple(out, indices);
}

std::optional<Tensor> vendor_avg_pool2d(const Tensor& self,
                                        const std::vector<int64_t>& kernel,
                                        const std::vector<int64_t>& stride,
                                        const std::vector<int64_t>& padding,
                                        bool ceil_mode, bool count_include_pad,
                                        std::optional<int64_t> divisor_override,
                                        const std::vector<int64_t>& sizes) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    std::vector<int64_t> kernel_list = kernel, stride_list = stride;
    std::vector<int64_t> padding_list = padding;
    Tensor out = make_like(self, sizes, self.dtype());
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    topsatenSize_t kernel_view(kernel_list.data(), static_cast<int64_t>(kernel_list.size()));
    topsatenSize_t stride_view(stride_list.data(), static_cast<int64_t>(stride_list.size()));
    topsatenSize_t pad_view(padding_list.data(), static_cast<int64_t>(padding_list.size()));
    topsatenScalar_t divisor{TOPSATEN_DATA_NONE, {}};
    if (divisor_override.has_value()) divisor = scalar_of(*divisor_override, self.dtype());
    if (!ok(topsatenAvgPool2d(target, source, kernel_view, stride_view, pad_view,
                              ceil_mode, count_include_pad, divisor, vendor::stream()))) {
        return std::nullopt;
    }
    return out;
}

std::optional<std::tuple<Tensor, Tensor, Tensor>> vendor_native_batch_norm(
    const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var, bool training, double momentum,
    double eps) {
    if (!direct_launches_enabled() || !supported(input) || !input.is_contiguous()) {
        return std::nullopt;
    }
    const int64_t channels = input.sizes().size() > 1 ? input.sizes()[1] : 1;
    const std::vector<int64_t> stat_sizes = training
        ? std::vector<int64_t>{channels} : std::vector<int64_t>{0};
    Tensor save_mean = make_like(input, stat_sizes, ScalarType::Float32);
    Tensor save_var = make_like(input, stat_sizes, ScalarType::Float32);
    Tensor output = make_like(input, input.sizes().vec(), input.dtype());
    Tensor weight_arg = weight.has_value()
        ? weight.value() : make_like(input, {channels}, input.dtype());
    Tensor bias_arg = bias.has_value()
        ? bias.value() : make_like(input, {channels}, input.dtype());
    if (!weight.has_value()) launch_fill(weight_arg, 1.0);
    if (!bias.has_value()) launch_fill(bias_arg, 0.0);
    // The operator updates and reads a channel-sized running buffer even when
    // the caller keeps no running statistics, so give it a scratch pair.
    Tensor running_mean_arg = running_mean.has_value()
        ? running_mean.value() : make_like(input, {channels}, ScalarType::Float32);
    Tensor running_var_arg = running_var.has_value()
        ? running_var.value() : make_like(input, {channels}, ScalarType::Float32);
    if (!running_mean.has_value()) launch_fill(running_mean_arg, 0.0);
    if (!running_var.has_value()) launch_fill(running_var_arg, 1.0);
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides;
    std::vector<int64_t> w_sizes, w_strides, b_sizes, b_strides;
    std::vector<int64_t> rm_sizes, rm_strides, rv_sizes, rv_strides;
    std::vector<int64_t> sm_sizes, sm_strides, sv_sizes, sv_strides;
    topsatenTensor source = view_of(input, a_sizes, a_strides);
    topsatenTensor target = view_of(output, o_sizes, o_strides);
    topsatenTensor gamma = view_of(weight_arg, w_sizes, w_strides);
    topsatenTensor beta = view_of(bias_arg, b_sizes, b_strides);
    topsatenTensor mean_view = view_of(running_mean_arg, rm_sizes, rm_strides);
    topsatenTensor var_view = view_of(running_var_arg, rv_sizes, rv_strides);
    topsatenTensor save_mean_view = view_of(save_mean, sm_sizes, sm_strides);
    topsatenTensor save_var_view = view_of(save_var, sv_sizes, sv_strides);
    const topsatenStatus_t status =
        topsatenNativeBatchNorm(target, save_mean_view, save_var_view, source, gamma,
                                beta, mean_view, var_view, training, momentum, eps, vendor::stream());
    report("native_batch_norm", status);
    if (!ok(status)) return std::nullopt;
    return std::make_tuple(output, save_mean, save_var);
}

std::optional<Tensor> vendor_dropout(const Tensor& self, double p, bool train) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    const int index = self.device().is_privateuse1()
        ? static_cast<int>(self.device().index()) : current_device();
    DeviceRng& rng = device_rng(index);
    topsatenGenerator_t generator;
    auto [seed, offset] = rng.philox_engine_inputs(static_cast<uint64_t>(self.numel()));
    generator.seed = seed;
    generator.offset = offset;
    Tensor out = make_like(self, self.sizes().vec(), self.dtype());
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    const topsatenStatus_t status = topsatenDropout(target, source, p, train, generator, vendor::stream());
    report("dropout", status);
    if (!ok(status)) return std::nullopt;
    return out;
}

std::optional<std::tuple<Tensor, Tensor>> vendor_native_dropout(const Tensor& self,
                                                               double p, bool train) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    const int index = self.device().is_privateuse1()
        ? static_cast<int>(self.device().index()) : current_device();
    DeviceRng& rng = device_rng(index);
    topsatenGenerator_t generator;
    auto [seed, offset] = rng.philox_engine_inputs(static_cast<uint64_t>(self.numel()));
    generator.seed = seed;
    generator.offset = offset;
    Tensor out = make_like(self, self.sizes().vec(), self.dtype());
    Tensor mask = make_like(self, self.sizes().vec(), ScalarType::Bool);
    std::vector<int64_t> a_sizes, a_strides, o_sizes, o_strides, m_sizes, m_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    topsatenTensor mask_view = view_of(mask, m_sizes, m_strides);
    const topsatenStatus_t status =
        topsatenNativeDropout(target, mask_view, source, p, train, generator, vendor::stream());
    report("native_dropout", status);
    if (!ok(status)) return std::nullopt;
    return std::make_tuple(out, mask);
}

std::optional<Tensor> vendor_embedding(const Tensor& weight, const Tensor& indices,
                                       int64_t padding_idx, bool scale_grad_by_freq,
                                       bool sparse) {
    if (!direct_launches_enabled() || !supported(weight) || !supported(indices)) {
        return std::nullopt;
    }
    if (!weight.is_contiguous() || !indices.is_contiguous()) return std::nullopt;
    std::vector<int64_t> sizes = indices.sizes().vec();
    const auto weight_sizes = weight.sizes().vec();
    for (size_t i = 1; i < weight_sizes.size(); ++i) sizes.push_back(weight_sizes[i]);
    Tensor out = make_like(weight, sizes, weight.dtype());
    std::vector<int64_t> w_sizes, w_strides, i_sizes, i_strides, o_sizes, o_strides;
    topsatenTensor weight_view = view_of(weight, w_sizes, w_strides);
    topsatenTensor index_view = view_of(indices, i_sizes, i_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    if (!ok(topsatenEmbedding(target, weight_view, index_view, padding_idx,
                              scale_grad_by_freq, sparse, vendor::stream()))) {
        return std::nullopt;
    }
    return out;
}

std::optional<std::tuple<Tensor, Tensor>> vendor_mode(const Tensor& self, int64_t dim,
                                                      bool keepdim) {
    if (!direct_launches_enabled() || !supported(self) || !self.is_contiguous()) {
        return std::nullopt;
    }
    std::vector<int64_t> sizes = self.sizes().vec();
    if (dim < 0) dim += static_cast<int64_t>(sizes.size());
    if (keepdim) sizes[static_cast<size_t>(dim)] = 1;
    else sizes.erase(sizes.begin() + dim);
    Tensor values = make_like(self, sizes, self.dtype());
    Tensor indices = make_like(self, sizes, ScalarType::Int32);
    std::vector<int64_t> a_sizes, a_strides, v_sizes, v_strides, i_sizes, i_strides;
    topsatenTensor source = view_of(self, a_sizes, a_strides);
    topsatenTensor value_view = view_of(values, v_sizes, v_strides);
    topsatenTensor index_view = view_of(indices, i_sizes, i_strides);
    if (!ok(topsatenMode(value_view, index_view, source, dim, keepdim, vendor::stream()))) {
        return std::nullopt;
    }
    return std::make_tuple(values, indices);
}

std::optional<Tensor> vendor_scatter(const Tensor& self, int64_t dim,
                                     const Tensor& index, const Tensor& src) {
    if (!direct_launches_enabled()) return std::nullopt;
    if (!supported(self) || !supported(index) || !supported(src)) return std::nullopt;
    Tensor dense_self = materialize(self);
    Tensor dense_index = materialize(index);
    Tensor dense_src = materialize(src);
    Tensor out = make_like(self, self.sizes().vec(), self.dtype());
    std::vector<int64_t> a_sizes, a_strides, i_sizes, i_strides, s_sizes, s_strides;
    std::vector<int64_t> o_sizes, o_strides;
    topsatenTensor source = view_of(dense_self, a_sizes, a_strides);
    topsatenTensor index_view = view_of(dense_index, i_sizes, i_strides);
    topsatenTensor src_view = view_of(dense_src, s_sizes, s_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    if (!ok(topsatenScatter(target, source, index_view, src_view,
                            static_cast<int32_t>(dim), TOPSATEN_SCATTER_COMP_UPDATE, vendor::stream()))) {
        return std::nullopt;
    }
    return out;
}

std::optional<Tensor> vendor_scatter_value(const Tensor& self, int64_t dim,
                                           const Tensor& index, const Scalar& value) {
    if (!direct_launches_enabled()) return std::nullopt;
    if (!supported(self) || !supported(index)) return std::nullopt;
    Tensor dense_self = materialize(self);
    Tensor dense_index = materialize(index);
    Tensor out = make_like(self, self.sizes().vec(), self.dtype());
    std::vector<int64_t> a_sizes, a_strides, i_sizes, i_strides, o_sizes, o_strides;
    topsatenTensor source = view_of(dense_self, a_sizes, a_strides);
    topsatenTensor index_view = view_of(dense_index, i_sizes, i_strides);
    topsatenTensor target = view_of(out, o_sizes, o_strides);
    topsatenScalar_t scalar = scalar_of(value.toDouble(), self.dtype());
    if (!ok(topsatenScatter(target, source, index_view, scalar,
                            static_cast<int32_t>(dim), TOPSATEN_SCATTER_COMP_UPDATE, vendor::stream()))) {
        return std::nullopt;
    }
    return out;
}

#endif // TP_GCU_SIMULATION

Tensor compare_tensor_kernel(const Tensor& self, const Tensor& other, Compare op) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_compare_tensors(self, other, op)) return *out;
#endif
    switch (op) {
        case Compare::Eq: return cpu_fallback::kernel<"eq.Tensor", sig::eq__Tensor>(self, other);
        case Compare::Ne: return cpu_fallback::kernel<"ne.Tensor", sig::ne__Tensor>(self, other);
        case Compare::Lt: return cpu_fallback::kernel<"lt.Tensor", sig::lt__Tensor>(self, other);
        case Compare::Le: return cpu_fallback::kernel<"le.Tensor", sig::le__Tensor>(self, other);
        case Compare::Gt: return cpu_fallback::kernel<"gt.Tensor", sig::gt__Tensor>(self, other);
        case Compare::Ge: return cpu_fallback::kernel<"ge.Tensor", sig::ge__Tensor>(self, other);
    }
    return self;
}

Tensor compare_scalar_kernel(const Tensor& self, const Scalar& other, Compare op) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_compare_scalar(self, other, op)) return *out;
#endif
    switch (op) {
        case Compare::Eq: return cpu_fallback::kernel<"eq.Scalar", sig::eq__Scalar>(self, other);
        case Compare::Ne: return cpu_fallback::kernel<"ne.Scalar", sig::ne__Scalar>(self, other);
        case Compare::Lt: return cpu_fallback::kernel<"lt.Scalar", sig::lt__Scalar>(self, other);
        case Compare::Le: return cpu_fallback::kernel<"le.Scalar", sig::le__Scalar>(self, other);
        case Compare::Gt: return cpu_fallback::kernel<"gt.Scalar", sig::gt__Scalar>(self, other);
        case Compare::Ge: return cpu_fallback::kernel<"ge.Scalar", sig::ge__Scalar>(self, other);
    }
    return self;
}

Tensor eq_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor_kernel(self, other, Compare::Eq);
}
Tensor ne_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor_kernel(self, other, Compare::Ne);
}
Tensor lt_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor_kernel(self, other, Compare::Lt);
}
Tensor le_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor_kernel(self, other, Compare::Le);
}
Tensor gt_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor_kernel(self, other, Compare::Gt);
}
Tensor ge_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor_kernel(self, other, Compare::Ge);
}
Tensor eq_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar_kernel(self, other, Compare::Eq);
}
Tensor ne_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar_kernel(self, other, Compare::Ne);
}
Tensor lt_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar_kernel(self, other, Compare::Lt);
}
Tensor le_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar_kernel(self, other, Compare::Le);
}
Tensor gt_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar_kernel(self, other, Compare::Gt);
}
Tensor ge_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar_kernel(self, other, Compare::Ge);
}

Tensor where_kernel(const Tensor& condition, const Tensor& self, const Tensor& other) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_where(condition, self, other)) return *out;
#endif
    return cpu_fallback::kernel<"where.self", sig::where__self>(condition, self, other);
}

Tensor clamp_kernel(const Tensor& self, const std::optional<Scalar>& min,
                    const std::optional<Scalar>& max) {
#if !defined(TP_GCU_SIMULATION)
    if (min.has_value() && max.has_value()) {
        if (auto out = vendor_clamp(self, min.value(), max.value())) return *out;
    }
#endif
    return cpu_fallback::kernel<"clamp", sig::clamp>(self, min, max);
}

Tensor cat_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
#if !defined(TP_GCU_SIMULATION)
    if (!tensors.empty()) {
        std::vector<int64_t> sizes = tensors.front().sizes().vec();
        int64_t axis = dim < 0 ? dim + static_cast<int64_t>(sizes.size()) : dim;
        int64_t total = 0;
        for (const auto& tensor : tensors) total += tensor.sizes()[static_cast<size_t>(axis)];
        sizes[static_cast<size_t>(axis)] = total;
        if (auto out = vendor_cat(tensors, dim, sizes)) return *out;
    }
#endif
    return cpu_fallback::kernel<"cat", sig::cat>(tensors, dim);
}

Tensor stack_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
#if !defined(TP_GCU_SIMULATION)
    if (!tensors.empty()) {
        std::vector<int64_t> sizes = tensors.front().sizes().vec();
        int64_t axis = dim < 0 ? dim + static_cast<int64_t>(sizes.size()) + 1 : dim;
        sizes.insert(sizes.begin() + axis, static_cast<int64_t>(tensors.size()));
        if (auto out = vendor_stack(tensors, dim, sizes)) return *out;
    }
#endif
    return cpu_fallback::kernel<"stack", sig::stack>(tensors, dim);
}

Tensor flip_kernel(const Tensor& self, const std::vector<int64_t>& dims) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_flip(self, dims)) return *out;
#endif
    return cpu_fallback::kernel<"flip", sig::flip>(self, dims);
}

Tensor roll_kernel(const Tensor& self, const std::vector<int64_t>& shifts,
                   const std::vector<int64_t>& dims) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_roll(self, shifts, dims)) return *out;
#endif
    return cpu_fallback::kernel<"roll", sig::roll>(self, shifts, dims);
}

Tensor repeat_kernel(const Tensor& self, const std::vector<int64_t>& repeats) {
#if !defined(TP_GCU_SIMULATION)
    std::vector<int64_t> sizes = self.sizes().vec();
    const size_t lead = repeats.size() > sizes.size() ? repeats.size() - sizes.size() : 0;
    std::vector<int64_t> padded(lead, 1);
    padded.insert(padded.end(), sizes.begin(), sizes.end());
    for (size_t i = 0; i < repeats.size(); ++i) padded[i] *= repeats[i];
    if (auto out = vendor_repeat(self, repeats, padded)) return *out;
#endif
    return cpu_fallback::kernel<"repeat", sig::repeat>(self, repeats);
}

Tensor index_select_kernel(const Tensor& self, int64_t dim, const Tensor& index) {
#if !defined(TP_GCU_SIMULATION)
    std::vector<int64_t> sizes = self.sizes().vec();
    int64_t axis = dim < 0 ? dim + static_cast<int64_t>(sizes.size()) : dim;
    sizes[static_cast<size_t>(axis)] = index.numel();
    if (auto out = vendor_index_select(self, dim, index, sizes)) return *out;
#endif
    return cpu_fallback::kernel<"index_select", sig::index_select>(self, dim, index);
}

Tensor gather_kernel(const Tensor& self, int64_t dim, const Tensor& index) {
#if !defined(TP_GCU_SIMULATION)
    Tensor narrowed = narrow_index(index);
    if (auto out = vendor_gather(self, dim, narrowed, false, index.sizes().vec())) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"gather", sig::gather>(self, dim, index);
}

std::tuple<Tensor, Tensor> sort_kernel(const Tensor& self, int64_t dim,
                                       bool descending) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_sort(self, dim, descending, false)) return *out;
#endif
    return cpu_fallback::kernel<"sort", sig::sort>(self, dim, descending);
}

std::tuple<Tensor, Tensor> sort_stable_kernel(const Tensor& self,
                                              std::optional<bool> stable,
                                              int64_t dim, bool descending) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_sort(self, dim, descending, stable.value_or(false))) return *out;
#endif
    return cpu_fallback::kernel<"sort.stable", sig::sort__stable>(self, stable, dim,
                                                                  descending);
}

std::tuple<Tensor, Tensor> topk_kernel(const Tensor& self, int64_t k, int64_t dim,
                                       bool largest, bool sorted, int64_t) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_topk(self, k, dim, largest, sorted)) return *out;
#endif
    return cpu_fallback::kernel<"topk", sig::topk>(self, k, dim, largest, sorted, 0);
}

std::vector<int64_t> arg_reduce_sizes(const Tensor& self,
                                      std::optional<int64_t> dim, bool keepdim) {
    std::vector<int64_t> sizes;
    if (!dim.has_value()) return sizes;
    sizes = self.sizes().vec();
    int64_t axis = *dim;
    if (axis < 0) axis += static_cast<int64_t>(sizes.size());
    if (keepdim) sizes[static_cast<size_t>(axis)] = 1;
    else sizes.erase(sizes.begin() + axis);
    return sizes;
}

Tensor argmax_kernel(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_arg_reduce(self, dim, keepdim, true,
                                     arg_reduce_sizes(self, dim, keepdim))) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"argmax", sig::argmax>(self, dim, keepdim);
}

Tensor argmin_kernel(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_arg_reduce(self, dim, keepdim, false,
                                     arg_reduce_sizes(self, dim, keepdim))) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"argmin", sig::argmin>(self, dim, keepdim);
}

Tensor masked_fill_kernel(const Tensor& self, const Tensor& mask, const Scalar& value) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_masked_fill(self, mask, value)) return *out;
#endif
    return cpu_fallback::kernel<"masked_fill.Scalar", sig::masked_fill__Scalar>(self, mask,
                                                                                value);
}

Tensor& masked_fill_alias_kernel(Tensor& self, const Tensor& mask, const Scalar& value) {
    self.copy_(masked_fill_kernel(self, mask, value));
    return self;
}

Tensor constant_pad_nd_kernel(const Tensor& self, const std::vector<int64_t>& pad,
                              const Scalar& value) {
#if !defined(TP_GCU_SIMULATION)
    if (pad.size() % 2 == 0 && pad.size() / 2 <= self.dim()) {
        std::vector<int64_t> sizes = self.sizes().vec();
        const size_t pairs = pad.size() / 2;
        for (size_t i = 0; i < pairs; ++i) {
            const size_t axis = sizes.size() - 1 - i;
            sizes[axis] += pad[2 * i] + pad[2 * i + 1];
        }
        if (auto out = vendor_pad(self, pad, "constant", value.toDouble(), sizes)) {
            return *out;
        }
    }
#endif
    return cpu_fallback::kernel<"constant_pad_nd", sig::constant_pad_nd>(self, pad, value);
}

std::tuple<Tensor, Tensor> native_dropout_kernel(const Tensor& input, double p,
                                                 std::optional<bool> train) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_native_dropout(input, p, train.value_or(true))) return *out;
#endif
    return cpu_fallback::kernel<"native_dropout", sig::native_dropout>(input, p, train);
}

Tensor& masked_fill_inplace_kernel(Tensor& self, const Tensor& mask, const Scalar& value) {
    self.copy_(masked_fill_kernel(self, mask, value));
    return self;
}

Tensor pad_kernel(const Tensor& self, const std::vector<int64_t>& pad,
                  const std::string& mode, std::optional<double> value) {
#if !defined(TP_GCU_SIMULATION)
    if (pad.size() % 2 == 0 && pad.size() / 2 <= self.dim()) {
        std::vector<int64_t> sizes = self.sizes().vec();
        const size_t pairs = pad.size() / 2;
        for (size_t i = 0; i < pairs; ++i) {
            const size_t axis = sizes.size() - 1 - i;
            sizes[axis] += pad[2 * i] + pad[2 * i + 1];
        }
        if (auto out = vendor_pad(self, pad, mode, value, sizes)) return *out;
    }
#endif
    return cpu_fallback::kernel<"pad", sig::pad>(self, pad, mode, value);
}

std::vector<int64_t> pool_sizes(const Tensor& input, const std::vector<int64_t>& kernel,
                                const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation, bool ceil_mode) {
    std::vector<int64_t> sizes = input.sizes().vec();
    const size_t pairs = kernel.size();
    for (size_t i = 0; i < pairs; ++i) {
        const size_t axis = sizes.size() - pairs + i;
        const double span = static_cast<double>(sizes[axis] + 2 * padding[i]
                                                - dilation[i] * (kernel[i] - 1) - 1);
        const double step = static_cast<double>(stride[i]);
        int64_t out = static_cast<int64_t>(ceil_mode ? std::ceil(span / step) + 1
                                                     : std::floor(span / step) + 1);
        sizes[axis] = std::max<int64_t>(out, 1);
    }
    return sizes;
}

Tensor max_pool2d_kernel(const Tensor& input, const std::vector<int64_t>& kernel,
                         const std::vector<int64_t>& stride,
                         const std::vector<int64_t>& padding,
                         const std::vector<int64_t>& dilation, bool ceil_mode) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_max_pool2d(input, kernel, stride, padding, dilation, ceil_mode,
                                     pool_sizes(input, kernel, stride, padding, dilation,
                                                ceil_mode))) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"max_pool2d", sig::max_pool2d>(
        input, kernel, stride, padding, dilation, ceil_mode);
}

std::tuple<Tensor, Tensor> max_pool2d_with_indices_kernel(
    const Tensor& input, const std::vector<int64_t>& kernel,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_max_pool2d_with_indices(
            input, kernel, stride, padding, dilation, ceil_mode,
            pool_sizes(input, kernel, stride, padding, dilation, ceil_mode))) {
        auto [values, indices] = *out;
        return std::make_tuple(values, widen_index(indices));
    }
#endif
    return cpu_fallback::kernel<"max_pool2d_with_indices",
                                sig::max_pool2d_with_indices>(
        input, kernel, stride, padding, dilation, ceil_mode);
}

Tensor avg_pool2d_kernel(const Tensor& input, const std::vector<int64_t>& kernel,
                         const std::vector<int64_t>& stride,
                         const std::vector<int64_t>& padding, bool ceil_mode,
                         bool count_include_pad, std::optional<int64_t> divisor_override) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_avg_pool2d(input, kernel, stride, padding, ceil_mode,
                                     count_include_pad, divisor_override,
                                     pool_sizes(input, kernel, stride, padding,
                                                std::vector<int64_t>(kernel.size(), 1),
                                                ceil_mode))) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"avg_pool2d", sig::avg_pool2d>(
        input, kernel, stride, padding, ceil_mode, count_include_pad, divisor_override);
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_kernel(
    const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var, bool training, double momentum,
    double eps) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_native_batch_norm(input, weight, bias, running_mean,
                                            running_var, training, momentum, eps)) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"native_batch_norm", sig::native_batch_norm>(
        input, weight, bias, running_mean, running_var, training, momentum, eps);
}

Tensor batch_norm_kernel(const Tensor& input, const std::optional<Tensor>& weight,
                         const std::optional<Tensor>& bias,
                         const std::optional<Tensor>& running_mean,
                         const std::optional<Tensor>& running_var, bool training,
                         double momentum, double eps) {
    return std::get<0>(native_batch_norm_kernel(input, weight, bias, running_mean,
                                                running_var, training, momentum, eps));
}

Tensor dropout_kernel(const Tensor& input, double p, bool train) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_dropout(input, p, train)) return *out;
#endif
    return cpu_fallback::kernel<"dropout", sig::dropout>(input, p, train);
}

Tensor embedding_kernel(const Tensor& weight, const Tensor& indices,
                        int64_t padding_idx, bool scale_grad_by_freq, bool sparse) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_embedding(weight, indices, padding_idx, scale_grad_by_freq,
                                    sparse)) {
        return *out;
    }
#endif
    return cpu_fallback::kernel<"embedding", sig::embedding>(
        weight, indices, padding_idx, scale_grad_by_freq, sparse);
}

std::tuple<Tensor, Tensor> mode_kernel(const Tensor& self, int64_t dim, bool keepdim) {
#if !defined(TP_GCU_SIMULATION)
    if (auto out = vendor_mode(self, dim, keepdim)) {
        auto [values, indices] = *out;
        return std::make_tuple(values, widen_index(indices));
    }
#endif
    return cpu_fallback::kernel<"mode", sig::mode>(self, dim, keepdim);
}

Tensor scatter_src_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                          const Tensor& src) {
#if !defined(TP_GCU_SIMULATION)
    Tensor narrowed = narrow_index(index);
    if (auto out = vendor_scatter(self, dim, narrowed, src)) return *out;
#endif
    return cpu_fallback::kernel<"scatter.src", sig::scatter__src>(self, dim, index, src);
}

Tensor scatter_value_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                            const Scalar& value) {
#if !defined(TP_GCU_SIMULATION)
    Tensor narrowed = narrow_index(index);
    if (auto out = vendor_scatter_value(self, dim, narrowed, value)) return *out;
#endif
    return cpu_fallback::kernel<"scatter.value", sig::scatter__value>(self, dim, index,
                                                                      value);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuExtraKernels) {
    m.impl("eq.Tensor", static_cast<sig::eq__Tensor*>(&eq_tensor_kernel));
    m.impl("ne.Tensor", static_cast<sig::ne__Tensor*>(&ne_tensor_kernel));
    m.impl("lt.Tensor", static_cast<sig::lt__Tensor*>(&lt_tensor_kernel));
    m.impl("le.Tensor", static_cast<sig::le__Tensor*>(&le_tensor_kernel));
    m.impl("gt.Tensor", static_cast<sig::gt__Tensor*>(&gt_tensor_kernel));
    m.impl("ge.Tensor", static_cast<sig::ge__Tensor*>(&ge_tensor_kernel));
    m.impl("eq.Scalar", static_cast<sig::eq__Scalar*>(&eq_scalar_kernel));
    m.impl("ne.Scalar", static_cast<sig::ne__Scalar*>(&ne_scalar_kernel));
    m.impl("lt.Scalar", static_cast<sig::lt__Scalar*>(&lt_scalar_kernel));
    m.impl("le.Scalar", static_cast<sig::le__Scalar*>(&le_scalar_kernel));
    m.impl("gt.Scalar", static_cast<sig::gt__Scalar*>(&gt_scalar_kernel));
    m.impl("ge.Scalar", static_cast<sig::ge__Scalar*>(&ge_scalar_kernel));
    m.impl("where.self", static_cast<sig::where__self*>(&where_kernel));
    m.impl("clamp", static_cast<sig::clamp*>(&clamp_kernel));
    m.impl("cat", static_cast<sig::cat*>(&cat_kernel));
    m.impl("stack", static_cast<sig::stack*>(&stack_kernel));
    m.impl("flip", static_cast<sig::flip*>(&flip_kernel));
    m.impl("roll", static_cast<sig::roll*>(&roll_kernel));
    m.impl("repeat", static_cast<sig::repeat*>(&repeat_kernel));
    m.impl("index_select", static_cast<sig::index_select*>(&index_select_kernel));
    m.impl("gather", static_cast<sig::gather*>(&gather_kernel));
    m.impl("sort", static_cast<sig::sort*>(&sort_kernel));
    m.impl("sort.stable", static_cast<sig::sort__stable*>(&sort_stable_kernel));
    m.impl("topk", static_cast<sig::topk*>(&topk_kernel));
    m.impl("argmax", static_cast<sig::argmax*>(&argmax_kernel));
    m.impl("argmin", static_cast<sig::argmin*>(&argmin_kernel));
    m.impl("masked_fill", static_cast<sig::masked_fill*>(&masked_fill_kernel));
    m.impl("masked_fill_", static_cast<sig::masked_fill_*>(&masked_fill_alias_kernel));
    m.impl("masked_fill.Scalar", static_cast<sig::masked_fill__Scalar*>(&masked_fill_kernel));
    m.impl("masked_fill_.Scalar",
           static_cast<sig::masked_fill___Scalar*>(&masked_fill_inplace_kernel));
    m.impl("pad", static_cast<sig::pad*>(&pad_kernel));
    m.impl("constant_pad_nd", static_cast<sig::constant_pad_nd*>(&constant_pad_nd_kernel));
    m.impl("max_pool2d", static_cast<sig::max_pool2d*>(&max_pool2d_kernel));
    m.impl("max_pool2d_with_indices",
           static_cast<sig::max_pool2d_with_indices*>(&max_pool2d_with_indices_kernel));
    m.impl("avg_pool2d", static_cast<sig::avg_pool2d*>(&avg_pool2d_kernel));
    m.impl("native_batch_norm",
           static_cast<sig::native_batch_norm*>(&native_batch_norm_kernel));
    m.impl("dropout", static_cast<sig::dropout*>(&dropout_kernel));
    m.impl("native_dropout", static_cast<sig::native_dropout*>(&native_dropout_kernel));
    m.impl("batch_norm", static_cast<sig::batch_norm*>(&batch_norm_kernel));
    m.impl("embedding", static_cast<sig::embedding*>(&embedding_kernel));
    m.impl("mode", static_cast<sig::mode*>(&mode_kernel));
    m.impl("scatter.src", static_cast<sig::scatter__src*>(&scatter_src_kernel));
    m.impl("scatter.value", static_cast<sig::scatter__value*>(&scatter_value_kernel));
}

} // namespace gcu
} // namespace tensorplay
