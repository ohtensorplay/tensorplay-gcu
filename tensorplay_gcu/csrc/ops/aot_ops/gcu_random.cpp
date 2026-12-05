// Random-number kernels. Every draw comes from the per-device generator, so a
// seed fully determines the values a device produces.

#include <algorithm>
#include <climits>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "gcu/gcu_caching_allocator.h"
#include "ops/aot_ops/gcu_ops.h"
#include "gcu/gcu_functions.h"
#include "gcu/gcu_rng.h"
#include "TensorImpl.h"
#include "tensorplay/ops/KernelSignatures.h"

#if !defined(TP_GCU_SIMULATION)
#include "ops/aot_ops/gcu_vendor_common.h"
#endif

namespace tensorplay {
namespace gcu {

namespace {

Tensor make_on(const std::vector<int64_t>& sizes, DType dtype, int index) {
    const size_t bytes = static_cast<size_t>(numel_of(sizes)) * elementSize(dtype);
    Storage storage(bytes, &CachingAllocator::instance(), placed(index));
    return Tensor(std::move(storage), sizes, dtype);
}

DType float_dtype(std::optional<DType> dtype) {
    return resolve_dtype(dtype.value_or(ScalarType::Float32), ScalarType::Float32);
}

DType integer_dtype(DType dtype) {
    switch (dtype) {
        case ScalarType::Int8: case ScalarType::UInt8: case ScalarType::Int16:
        case ScalarType::UInt16: case ScalarType::Int32: case ScalarType::UInt32:
        case ScalarType::Int64: case ScalarType::UInt64: case ScalarType::Bool:
            return dtype;
        default:
            return ScalarType::Int64;
    }
}

uint64_t integer_span(DType dtype, uint64_t& low) {
    switch (dtype) {
        case ScalarType::Int8: low = 0; return 1ULL << 7;
        case ScalarType::UInt8: low = 0; return 1ULL << 8;
        case ScalarType::Int16: low = 0; return 1ULL << 15;
        case ScalarType::UInt16: low = 0; return 1ULL << 16;
        case ScalarType::Int32: low = 0; return 1ULL << 31;
        case ScalarType::UInt32: low = 0; return 1ULL << 32;
        case ScalarType::Int64: low = 0; return 1ULL << 63;
        case ScalarType::UInt64: low = 0; return ~0ULL;
        case ScalarType::Bool: low = 0; return 2;
        default: low = 0; return 1ULL << 63;
    }
}

template <typename Draw>
Tensor generate(const std::vector<int64_t>& sizes, DType dtype, int index, Draw draw) {
    DeviceRng& rng = device_rng(index);
    const int64_t count = numel_of(sizes);
    std::vector<double> values(static_cast<size_t>(count));
    for (double& value : values) value = draw(rng);
    Tensor result = make_on(sizes, dtype, index);
    Tensor host = host_result(result, sizes, values, dtype);
    publish(result, host);
    note_device_launch();
    return result;
}

template <typename Draw>
Tensor& generate_in_place(Tensor& self, Draw draw) {
    const int index = self.device().is_privateuse1()
        ? static_cast<int>(self.device().index()) : current_device();
    DeviceRng& rng = device_rng(index);
    const auto sizes = self.sizes().vec();
    std::vector<double> values(static_cast<size_t>(self.numel()));
    for (double& value : values) value = draw(rng);
    Tensor host = host_result(self, sizes, values, self.dtype());
    publish(self, host);
    note_device_launch();
    return self;
}

double uniform_value(DeviceRng& rng) { return rng.uniform(); }
double normal_value(DeviceRng& rng) { return rng.normal(); }

#if !defined(TP_GCU_SIMULATION)
using namespace topsaten;

topsatenGenerator_t make_vendor_gen(int index, uint64_t increment = 4) {
    auto [seed, offset] = device_rng(index).philox_engine_inputs(increment);
    topsatenGenerator_t gen{};
    gen.seed = seed;
    gen.offset = offset;
    return gen;
}

topsatenPhiloxState_t make_philox_state(int index, uint64_t increment = 4) {
    auto [seed, offset] = device_rng(index).philox_engine_inputs(increment);
    topsatenPhiloxState_t state{};
    state.seed.val = seed;
    state.offset.val = offset;
    state.offset_intragraph = 0;
    state.captured = false;
    return state;
}

bool launch_vendor_randint_into(Tensor& target, int64_t low, int64_t high, int idx) {
    if (!vendor::direct_launches_enabled() || !vendor::supported(target)) return false;
    if (target.numel() == 0) return true;
    const bool narrow = vendor::is_gcu300() && target.dtype() == ScalarType::Int64 &&
                        low >= INT32_MIN && high <= INT32_MAX;
    Tensor work = narrow
        ? vendor::make_like_device(target, target.sizes().vec(), ScalarType::Int32)
        : (target.is_contiguous()
               ? target
               : vendor::make_like_device(target, target.sizes().vec(), target.dtype()));
    vendor::TensorView w_v(work);
    auto state = make_philox_state(idx, static_cast<uint64_t>(work.numel()));
    topsatenScalar_t to_s{};
    to_s.dtype = TOPSATEN_DATA_I64;
    to_s.ival = high;
    if (!vendor::ok(topsatenRandom(w_v, low, to_s, state, vendor::stream()))) return false;
    if (narrow) {
        Tensor widened = vendor::to_int64_index(work);
        copy_device(target, widened, false);
    } else if (work.data_ptr() != target.data_ptr()) {
        copy_device(target, work, false);
    }
    note_device_launch();
    return true;
}
#endif

Tensor rand_impl(const std::vector<int64_t>& sizes, std::optional<DType> dtype,
                 std::optional<Device> device) {
    const DType dt = float_dtype(dtype);
    const int idx = index_of(device);
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::dtype_of(dt) != TOPSATEN_DATA_NONE) {
        Tensor result = make_on(sizes, dt, idx);
        if (result.numel() == 0) return result;
        vendor::TensorView out_v(result);
        auto state = make_philox_state(idx);
        if (vendor::ok(topsatenRngUniform(out_v, 0.0, 1.0, state, vendor::stream()))) {
            note_device_launch();
            return result;
        }
    }
#endif
    return generate(sizes, dt, idx, uniform_value);
}

Tensor randn_impl(const std::vector<int64_t>& sizes, std::optional<DType> dtype,
                  std::optional<Device> device) {
    const DType dt = float_dtype(dtype);
    const int idx = index_of(device);
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::dtype_of(dt) != TOPSATEN_DATA_NONE) {
        Tensor result = make_on(sizes, dt, idx);
        if (result.numel() == 0) return result;
        vendor::TensorView out_v(result);
        auto gen = make_vendor_gen(idx);
        if (vendor::ok(topsatenNormal(out_v, 0.0, 1.0, gen, vendor::stream()))) {
            note_device_launch();
            return result;
        }
    }
#endif
    return generate(sizes, dt, idx, normal_value);
}

Tensor randint_impl(int64_t low, int64_t high, const std::vector<int64_t>& sizes,
                    DType dtype, std::optional<Device> device) {
    const DType out_dtype = integer_dtype(dtype);
    check(high >= low, "randint needs high >= low");
    const int idx = index_of(device);
#if !defined(TP_GCU_SIMULATION)
    if (high > low && vendor::direct_launches_enabled() &&
        vendor::dtype_of(out_dtype) != TOPSATEN_DATA_NONE) {
        Tensor result = make_on(sizes, out_dtype, idx);
        if (launch_vendor_randint_into(result, low, high, idx)) return result;
    }
#endif
    const double from = static_cast<double>(low);
    const double span = static_cast<double>(high - low);
    return generate(sizes, out_dtype, idx, [from, span](DeviceRng& rng) {
        return from + std::floor(rng.uniform() * span);
    });
}

Tensor randperm_impl(int64_t n, DType dtype, std::optional<Device> device) {
    check(n >= 0, "randperm needs a non-negative length");
    const int index = index_of(device);
    DeviceRng& rng = device_rng(index);
    std::vector<double> values(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) values[static_cast<size_t>(i)] = static_cast<double>(i);
    for (int64_t i = n - 1; i > 0; --i) {
        const int64_t j = static_cast<int64_t>(rng.uniform() * static_cast<double>(i + 1));
        std::swap(values[static_cast<size_t>(i)], values[static_cast<size_t>(j)]);
    }
    Tensor result = make_on({n}, integer_dtype(dtype), index);
    publish(result, host_result(result, {n}, values, result.dtype()));
    note_device_launch();
    return result;
}

Tensor rand_like_impl(const Tensor& self, DType dtype, std::optional<Device> device) {
    return rand_impl(self.sizes().vec(), resolve_dtype(dtype, self.dtype()),
                     device ? device : std::optional<Device>(self.device()));
}

Tensor randn_like_impl(const Tensor& self, DType dtype, std::optional<Device> device) {
    return randn_impl(self.sizes().vec(), resolve_dtype(dtype, self.dtype()),
                      device ? device : std::optional<Device>(self.device()));
}

Tensor randint_like_impl(const Tensor& self, int64_t low, int64_t high, DType dtype,
                         std::optional<Device> device) {
    return randint_impl(low, high, self.sizes().vec(), resolve_dtype(dtype, self.dtype()),
                        device ? device : std::optional<Device>(self.device()));
}

// ---- dispatch-level entry points --------------------------------------------

Tensor rand_kernel(const std::vector<int64_t>& sizes, std::optional<DType> dtype,
                   std::optional<Device> device) {
    return rand_impl(sizes, dtype, device);
}

Tensor rand_generator_kernel(const std::vector<int64_t>& sizes, std::optional<Generator>,
                             std::optional<DType> dtype, std::optional<int64_t>,
                             std::optional<Device> device, std::optional<bool>) {
    return rand_impl(sizes, dtype, device);
}

Tensor& rand_out_kernel(const std::vector<int64_t>& sizes, Tensor& out) {
    (void)sizes;
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(out) && out.is_contiguous()) {
        if (out.numel() == 0) return out;
        const int idx = out.device().is_privateuse1()
            ? static_cast<int>(out.device().index()) : current_device();
        vendor::TensorView out_v(out);
        auto state = make_philox_state(idx, static_cast<uint64_t>(out.numel()));
        if (vendor::ok(topsatenRngUniform(out_v, 0.0, 1.0, state, vendor::stream()))) {
            note_device_launch();
            return out;
        }
    }
#endif
    return generate_in_place(out, uniform_value);
}

Tensor& rand_generator_out_kernel(const std::vector<int64_t>& sizes, std::optional<Generator>,
                                  Tensor& out) {
    return rand_out_kernel(sizes, out);
}

Tensor rand_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    return rand_like_impl(self, dtype, device);
}

Tensor rand_like_generator_kernel(const Tensor& self, std::optional<Generator>, std::optional<DType> dtype,
                                  std::optional<int64_t>, std::optional<Device> device,
                                  std::optional<bool>, std::optional<int64_t>) {
    return rand_like_impl(self, resolve_dtype(dtype.value_or(ScalarType::Undefined), self.dtype()),
                          device);
}

Tensor randn_kernel(const std::vector<int64_t>& sizes, std::optional<DType> dtype,
                    std::optional<Device> device) {
    return randn_impl(sizes, dtype, device);
}

Tensor randn_generator_kernel(const std::vector<int64_t>& sizes, std::optional<Generator>,
                              std::optional<DType> dtype, std::optional<int64_t>,
                              std::optional<Device> device, std::optional<bool>) {
    return randn_impl(sizes, dtype, device);
}

Tensor& randn_out_kernel(const std::vector<int64_t>& sizes, Tensor& out) {
    (void)sizes;
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(out) && out.is_contiguous()) {
        if (out.numel() == 0) return out;
        const int idx = out.device().is_privateuse1()
            ? static_cast<int>(out.device().index()) : current_device();
        vendor::TensorView out_v(out);
        auto gen = make_vendor_gen(idx, static_cast<uint64_t>(out.numel()));
        if (vendor::ok(topsatenNormal(out_v, 0.0, 1.0, gen, vendor::stream()))) {
            note_device_launch();
            return out;
        }
    }
#endif
    return generate_in_place(out, normal_value);
}

Tensor& randn_generator_out_kernel(const std::vector<int64_t>& sizes, std::optional<Generator>,
                                   Tensor& out) {
    return randn_out_kernel(sizes, out);
}

Tensor randn_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    return randn_like_impl(self, dtype, device);
}

Tensor randn_like_generator_kernel(const Tensor& self, std::optional<Generator>, std::optional<DType> dtype,
                                   std::optional<int64_t>, std::optional<Device> device,
                                   std::optional<bool>, std::optional<int64_t>) {
    return randn_like_impl(self, resolve_dtype(dtype.value_or(ScalarType::Undefined), self.dtype()),
                           device);
}

Tensor randint_kernel(int64_t low, int64_t high, const std::vector<int64_t>& sizes,
                      DType dtype, std::optional<Device> device) {
    return randint_impl(low, high, sizes, dtype, device);
}

Tensor randint_generator_kernel(int64_t high, const std::vector<int64_t>& sizes,
                                std::optional<Generator>, std::optional<DType> dtype,
                                std::optional<int64_t>, std::optional<Device> device,
                                std::optional<bool>) {
    return randint_impl(0, high, sizes, dtype.value_or(ScalarType::Int64), device);
}

Tensor randint_low_kernel(int64_t low, int64_t high, const std::vector<int64_t>& sizes,
                          std::optional<DType> dtype, std::optional<int64_t>,
                          std::optional<Device> device, std::optional<bool>) {
    return randint_impl(low, high, sizes, dtype.value_or(ScalarType::Int64), device);
}

Tensor& randint_out_kernel(int64_t high, const std::vector<int64_t>& sizes, Tensor& out) {
    (void)sizes;
#if !defined(TP_GCU_SIMULATION)
    const int idx = out.device().is_privateuse1()
        ? static_cast<int>(out.device().index()) : current_device();
    if (high > 0 && launch_vendor_randint_into(out, 0, high, idx)) return out;
#endif
    const double span = static_cast<double>(high);
    return generate_in_place(out, [span](DeviceRng& rng) {
        return std::floor(rng.uniform() * span);
    });
}

Tensor& randint_low_generator_out_kernel(int64_t low, int64_t high,
                                         const std::vector<int64_t>& sizes,
                                         std::optional<Generator>, Tensor& out) {
    (void)sizes;
#if !defined(TP_GCU_SIMULATION)
    const int idx = out.device().is_privateuse1()
        ? static_cast<int>(out.device().index()) : current_device();
    if (high > low && launch_vendor_randint_into(out, low, high, idx)) return out;
#endif
    const double from = static_cast<double>(low);
    const double span = static_cast<double>(high - low);
    return generate_in_place(out, [from, span](DeviceRng& rng) {
        return from + std::floor(rng.uniform() * span);
    });
}

Tensor randint_like_kernel(const Tensor& self, int64_t low, int64_t high, DType dtype,
                           std::optional<Device> device) {
    return randint_like_impl(self, low, high, dtype, device);
}

Tensor randint_like_generator_kernel(const Tensor& self, int64_t high, std::optional<Generator>,
                                     std::optional<DType> dtype, std::optional<int64_t>,
                                     std::optional<Device> device, std::optional<bool>,
                                     std::optional<int64_t>) {
    return randint_like_impl(self, 0, high,
                             resolve_dtype(dtype.value_or(ScalarType::Undefined), self.dtype()),
                             device);
}

Tensor randint_like_low_dtype_kernel(const Tensor& self, int64_t low, int64_t high,
                                     std::optional<DType> dtype, std::optional<int64_t>,
                                     std::optional<Device> device, std::optional<bool>,
                                     std::optional<int64_t>) {
    return randint_like_impl(self, low, high,
                             resolve_dtype(dtype.value_or(ScalarType::Undefined), self.dtype()),
                             device);
}

Tensor randperm_kernel(int64_t n, DType dtype, std::optional<Device> device) {
    return randperm_impl(n, dtype, device);
}

Tensor randperm_generator_kernel(int64_t n, std::optional<Generator>, std::optional<DType> dtype,
                                 std::optional<int64_t>, std::optional<Device> device,
                                 std::optional<bool>) {
    return randperm_impl(n, dtype.value_or(ScalarType::Int64), device);
}

Tensor& randperm_out_kernel(int64_t n, Tensor& out) {
    Tensor drawn = randperm_impl(n, out.dtype(),
                                 out.device().is_privateuse1()
                                     ? std::optional<Device>(out.device())
                                     : std::optional<Device>());
    copy_device(out, drawn, false);
    return out;
}

Tensor bernoulli_kernel(const Tensor& self, std::optional<Generator>) {
    const int index = self.device().is_privateuse1()
        ? static_cast<int>(self.device().index()) : current_device();
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(self)) {
        Tensor in_c = vendor::ensure_dense(self);
        Tensor result = make_on(in_c.sizes().vec(), in_c.dtype(), index);
        if (result.numel() == 0) return result;
        vendor::TensorView out_v(result), in_v(in_c);
        auto gen = make_vendor_gen(index, static_cast<uint64_t>(result.numel()));
        if (vendor::ok(topsatenBernoulli(out_v, in_v, gen, vendor::stream()))) {
            note_device_launch();
            return result;
        }
    }
#endif
    DeviceRng& rng = device_rng(index);
    auto values = values_of(self);
    for (double& value : values) value = rng.uniform() < value ? 1.0 : 0.0;
    Tensor result = make_on(self.sizes().vec(), self.dtype(), index);
    publish(result, host_result(result, self.sizes().vec(), values, self.dtype()));
    note_device_launch();
    return result;
}

Tensor bernoulli_p_kernel(const Tensor& self, double p, std::optional<Generator>) {
    const int index = self.device().is_privateuse1()
        ? static_cast<int>(self.device().index()) : current_device();
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(self)) {
        Tensor result = make_on(self.sizes().vec(), self.dtype(), index);
        if (result.numel() == 0) return result;
        vendor::TensorView out_v(result);
        auto gen = make_vendor_gen(index, static_cast<uint64_t>(result.numel()));
        if (vendor::ok(topsatenBernoulli(out_v, p, gen, vendor::stream()))) {
            note_device_launch();
            return result;
        }
    }
#endif
    DeviceRng& rng = device_rng(index);
    const int64_t count = self.numel();
    std::vector<double> values(static_cast<size_t>(count));
    for (double& value : values) value = rng.uniform() < p ? 1.0 : 0.0;
    Tensor result = make_on(self.sizes().vec(), self.dtype(), index);
    publish(result, host_result(result, self.sizes().vec(), values, self.dtype()));
    note_device_launch();
    return result;
}

Tensor& bernoulli_float_kernel(Tensor& self, double p, std::optional<Generator>) {
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(self) && self.is_contiguous()) {
        if (self.numel() == 0) return self;
        const int idx = self.device().is_privateuse1()
            ? static_cast<int>(self.device().index()) : current_device();
        vendor::TensorView self_v(self);
        auto gen = make_vendor_gen(idx, static_cast<uint64_t>(self.numel()));
        if (vendor::ok(topsatenBernoulli(self_v, p, gen, vendor::stream()))) {
            note_device_launch();
            return self;
        }
    }
#endif
    return generate_in_place(self, [p](DeviceRng& rng) {
        return rng.uniform() < p ? 1.0 : 0.0;
    });
}

Tensor& bernoulli_tensor_kernel(Tensor& self, const Tensor& p, std::optional<Generator>) {
    const int index = self.device().is_privateuse1()
        ? static_cast<int>(self.device().index()) : current_device();
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(self) && vendor::supported(p) &&
        self.is_contiguous() && self.sizes().vec() == p.sizes().vec()) {
        if (self.numel() == 0) return self;
        Tensor p_c = vendor::ensure_dense(p);
        vendor::TensorView self_v(self), p_v(p_c);
        auto gen = make_vendor_gen(index, static_cast<uint64_t>(self.numel()));
        if (vendor::ok(topsatenBernoulli(self_v, p_v, gen, vendor::stream()))) {
            note_device_launch();
            return self;
        }
    }
#endif
    DeviceRng& rng = device_rng(index);
    auto probabilities = values_of(p);
    auto values = values_of(self);
    check(values.size() == probabilities.size(),
          "bernoulli_ needs a probability for every element");
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = rng.uniform() < probabilities[i] ? 1.0 : 0.0;
    }
    publish(self, host_result(self, self.sizes().vec(), values, self.dtype()));
    note_device_launch();
    return self;
}

Tensor& uniform_kernel(Tensor& self, double from, double to, std::optional<Generator>) {
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(self) && self.is_contiguous()) {
        if (self.numel() == 0) return self;
        const int idx = self.device().is_privateuse1()
            ? static_cast<int>(self.device().index()) : current_device();
        vendor::TensorView self_v(self);
        auto state = make_philox_state(idx);
        if (vendor::ok(topsatenRngUniform(self_v, from, to, state, vendor::stream()))) {
            note_device_launch();
            return self;
        }
    }
#endif
    const double span = to - from;
    return generate_in_place(self, [from, span](DeviceRng& rng) {
        return from + rng.uniform() * span;
    });
}

Tensor& normal_kernel(Tensor& self, double mean, double std, std::optional<Generator>) {
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(self) && self.is_contiguous()) {
        if (self.numel() == 0) return self;
        const int idx = self.device().is_privateuse1()
            ? static_cast<int>(self.device().index()) : current_device();
        vendor::TensorView self_v(self);
        auto gen = make_vendor_gen(idx);
        if (vendor::ok(topsatenNormal(self_v, mean, std, gen, vendor::stream()))) {
            note_device_launch();
            return self;
        }
    }
#endif
    return generate_in_place(self, [mean, std](DeviceRng& rng) {
        return mean + std * rng.normal();
    });
}

Tensor& exponential_kernel(Tensor& self, double lambd, std::optional<Generator> generator) {
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(self) && self.is_contiguous()) {
        if (self.numel() == 0) return self;
        const int idx = self.device().is_privateuse1()
            ? static_cast<int>(self.device().index()) : current_device();
        vendor::TensorView self_v(self);
        auto gen = make_vendor_gen(idx);
        if (vendor::ok(topsatenExponential(self_v, lambd, gen, vendor::stream()))) {
            note_device_launch();
            return self;
        }
    }
#endif
    return cpu_fallback::kernel<"exponential_", tensorplay::kernel_signatures::exponential_>(
        self, lambd, generator);
}

Tensor multinomial_kernel(const Tensor& self, int64_t num_samples, bool replacement,
                          std::optional<Generator> generator) {
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(self) &&
        (self.dim() == 1 || self.dim() == 2) && num_samples > 0) {
        Tensor in_c = vendor::ensure_dense(self);
        const int idx = in_c.device().is_privateuse1()
            ? static_cast<int>(in_c.device().index()) : current_device();
        std::vector<int64_t> out_sizes = in_c.dim() == 1
            ? std::vector<int64_t>{num_samples}
            : std::vector<int64_t>{in_c.sizes()[0], num_samples};
        const DType out_dt = vendor::is_gcu300() ? ScalarType::Int32 : ScalarType::Int64;
        Tensor out = vendor::make_like_device(in_c, out_sizes, out_dt);
        vendor::TensorView out_v(out), in_v(in_c);
        auto gen = make_vendor_gen(idx);
        if (vendor::ok(topsatenMultinomial(out_v, in_v, num_samples, replacement, gen, vendor::stream()))) {
            note_device_launch();
            return vendor::is_gcu300() ? vendor::to_int64_index(out) : out;
        }
    }
#endif
    return cpu_fallback::kernel<"multinomial", tensorplay::kernel_signatures::multinomial>(
        self, num_samples, replacement, generator);
}

Tensor poisson_kernel(const Tensor& self, std::optional<Generator> generator) {
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(self)) {
        Tensor in_c = vendor::ensure_dense(self);
        const int idx = in_c.device().is_privateuse1()
            ? static_cast<int>(in_c.device().index()) : current_device();
        Tensor out = vendor::make_like_device(in_c, in_c.sizes().vec(), in_c.dtype());
        vendor::TensorView out_v(out), in_v(in_c);
        auto gen = make_vendor_gen(idx);
        if (vendor::ok(topsatenPoisson(out_v, in_v, gen, vendor::stream()))) {
            note_device_launch();
            return out;
        }
    }
#endif
    return cpu_fallback::kernel<"poisson", tensorplay::kernel_signatures::poisson>(
        self, generator);
}

Tensor& random_kernel(Tensor& self, std::optional<Generator>) {
#if !defined(TP_GCU_SIMULATION)
    if (vendor::direct_launches_enabled() && vendor::supported(self) && self.is_contiguous()) {
        if (self.numel() == 0) return self;
        const int idx = self.device().is_privateuse1()
            ? static_cast<int>(self.device().index()) : current_device();
        vendor::TensorView self_v(self);
        auto state = make_philox_state(idx, static_cast<uint64_t>(self.numel()));
        if (vendor::ok(topsatenRandom(self_v, state, vendor::stream()))) {
            note_device_launch();
            return self;
        }
    }
#endif
    uint64_t low = 0;
    const uint64_t span = integer_span(self.dtype(), low);
    const double from = static_cast<double>(low);
    const double width = static_cast<double>(span);
    return generate_in_place(self, [from, width](DeviceRng& rng) {
        return from + std::floor(rng.uniform() * width);
    });
}

Tensor& random_from_kernel(Tensor& self, int64_t from, std::optional<int64_t> to,
                           std::optional<Generator>) {
#if !defined(TP_GCU_SIMULATION)
    if (to.has_value() && *to > from) {
        const int idx = self.device().is_privateuse1()
            ? static_cast<int>(self.device().index()) : current_device();
        if (launch_vendor_randint_into(self, from, *to, idx)) return self;
    }
#endif
    const double start = static_cast<double>(from);
    const double width = to ? static_cast<double>(*to - from) : 1.0;
    return generate_in_place(self, [start, width](DeviceRng& rng) {
        return start + std::floor(rng.uniform() * width);
    });
}

} // namespace

namespace sig = tensorplay::kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuRandomKernels) {
    m.impl("rand", static_cast<sig::rand*>(&rand_kernel));
    m.impl("rand.generator", static_cast<sig::rand__generator*>(&rand_generator_kernel));
    m.impl("rand.out", static_cast<sig::rand__out*>(&rand_out_kernel));
    m.impl("rand.generator_out", static_cast<sig::rand__generator_out*>(&rand_generator_out_kernel));
    m.impl("rand_like", static_cast<sig::rand_like*>(&rand_like_kernel));
    m.impl("rand_like.generator", static_cast<sig::rand_like__generator*>(&rand_like_generator_kernel));
    m.impl("randn", static_cast<sig::randn*>(&randn_kernel));
    m.impl("randn.generator", static_cast<sig::randn__generator*>(&randn_generator_kernel));
    m.impl("randn.out", static_cast<sig::randn__out*>(&randn_out_kernel));
    m.impl("randn.generator_out", static_cast<sig::randn__generator_out*>(&randn_generator_out_kernel));
    m.impl("randn_like", static_cast<sig::randn_like*>(&randn_like_kernel));
    m.impl("randn_like.generator", static_cast<sig::randn_like__generator*>(&randn_like_generator_kernel));
    m.impl("randint", static_cast<sig::randint*>(&randint_kernel));
    m.impl("randint.generator", static_cast<sig::randint__generator*>(&randint_generator_kernel));
    m.impl("randint.low", static_cast<sig::randint__low*>(&randint_low_kernel));
    m.impl("randint.out", static_cast<sig::randint__out*>(&randint_out_kernel));
    m.impl("randint.low_generator_out", static_cast<sig::randint__low_generator_out*>(&randint_low_generator_out_kernel));
    m.impl("randint_like", static_cast<sig::randint_like*>(&randint_like_kernel));
    m.impl("randint_like.generator", static_cast<sig::randint_like__generator*>(&randint_like_generator_kernel));
    m.impl("randint_like.low_dtype", static_cast<sig::randint_like__low_dtype*>(&randint_like_low_dtype_kernel));
    m.impl("randperm", static_cast<sig::randperm*>(&randperm_kernel));
    m.impl("randperm.generator", static_cast<sig::randperm__generator*>(&randperm_generator_kernel));
    m.impl("randperm.out", static_cast<sig::randperm__out*>(&randperm_out_kernel));
    m.impl("bernoulli", static_cast<sig::bernoulli*>(&bernoulli_kernel));
    m.impl("bernoulli.p", static_cast<sig::bernoulli__p*>(&bernoulli_p_kernel));
    m.impl("bernoulli_.float", static_cast<sig::bernoulli___float*>(&bernoulli_float_kernel));
    m.impl("bernoulli_.Tensor", static_cast<sig::bernoulli___Tensor*>(&bernoulli_tensor_kernel));
    m.impl("uniform_", static_cast<sig::uniform_*>(&uniform_kernel));
    m.impl("normal_", static_cast<sig::normal_*>(&normal_kernel));
    m.impl("exponential_", static_cast<sig::exponential_*>(&exponential_kernel));
    m.impl("multinomial", static_cast<sig::multinomial*>(&multinomial_kernel));
    m.impl("poisson", static_cast<sig::poisson*>(&poisson_kernel));
    m.impl("random_", static_cast<sig::random_*>(&random_kernel));
    m.impl("random_.from", static_cast<sig::random___from*>(&random_from_kernel));
}

} // namespace gcu
} // namespace tensorplay
