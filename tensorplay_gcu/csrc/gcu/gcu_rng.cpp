#include "gcu/gcu_rng.h"

#include <array>
#include <cmath>
#include <random>

namespace tensorplay {
namespace gcu {

namespace {

inline uint64_t rotl(uint64_t value, int bits) {
    return (value << bits) | (value >> (64 - bits));
}

inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

constexpr double kTwoPi = 6.283185307179586476925286766559;

} // namespace

void DeviceRng::manual_seed(uint64_t seed) {
    initial_seed_ = seed;
    philox_offset_ = 0;
    uint64_t mixer = seed;
    for (int i = 0; i < 4; ++i) state_[i] = splitmix64(mixer);
    // A zero state is a fixed point of the transition; keep it out of reach.
    if ((state_[0] | state_[1] | state_[2] | state_[3]) == 0) state_[0] = 1;
    has_spare_ = false;
    spare_ = 0.0;
}

void DeviceRng::seed() {
    std::random_device source;
    uint64_t value = (static_cast<uint64_t>(source()) << 32) ^ source();
    manual_seed(value);
}

uint64_t DeviceRng::next_u64() {
    const uint64_t result = rotl(state_[1] * 5, 7) * 9;
    const uint64_t t = state_[1] << 17;
    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= t;
    state_[3] = rotl(state_[3], 45);
    return result;
}

std::pair<uint64_t, uint64_t> DeviceRng::philox_engine_inputs(uint64_t increment) {
    const uint64_t rounded = ((increment + 3ULL) / 4ULL) * 4ULL;
    const uint64_t step = rounded > 0 ? rounded : 4ULL;
    const uint64_t offset = philox_offset_;
    philox_offset_ += step;
    return {initial_seed_, offset};
}

double DeviceRng::uniform() {
    // 53 significant bits keep the result strictly below one.
    return static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
}

double DeviceRng::normal() {
    if (has_spare_) {
        has_spare_ = false;
        return spare_;
    }
    // Box-Muller with a guard against log(0).
    const double u1 = 1.0 - uniform();
    const double u2 = uniform();
    const double radius = std::sqrt(-2.0 * std::log(u1));
    spare_ = radius * std::sin(kTwoPi * u2);
    has_spare_ = true;
    return radius * std::cos(kTwoPi * u2);
}

void DeviceRng::get_state(uint64_t out[kStateWords]) const {
    for (int i = 0; i < 4; ++i) out[i] = state_[i];
    out[4] = initial_seed_;
    out[5] = philox_offset_;
}

void DeviceRng::set_state(const uint64_t in[kStateWords]) {
    for (int i = 0; i < 4; ++i) state_[i] = in[i];
    initial_seed_ = in[4];
    philox_offset_ = in[5];
    has_spare_ = false;
    spare_ = 0.0;
}

DeviceRng& device_rng(int index) {
    static auto generators = [] {
        std::array<DeviceRng, gcu_sdk::kMaxDevices> created;
        for (int i = 0; i < gcu_sdk::kMaxDevices; ++i) {
            created[static_cast<size_t>(i)].manual_seed(
                static_cast<uint64_t>(i) + 0x853C49E6748FEA9BULL);
        }
        return created;
    }();
    if (index < 0 || index >= gcu_sdk::kMaxDevices) index = 0;
    return generators[static_cast<size_t>(index)];
}

} // namespace gcu
} // namespace tensorplay
