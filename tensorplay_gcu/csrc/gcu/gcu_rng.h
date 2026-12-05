#pragma once

// Per-device pseudo-random number state. The generator maintains both a host
// splitmix-seeded xoshiro256** stream and a monotonic Philox offset counter for
// device-side random kernels, all serialized into fixed-size state snapshots.

#include <cstdint>
#include <utility>

#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

class DeviceRng {
public:
    void manual_seed(uint64_t seed);
    void seed();

    uint64_t next_u64();
    double uniform();          // [0, 1)
    double normal();           // standard normal

    // Returns (seed, offset) for device-side Philox kernels and advances the
    // offset monotonically in multiples of 4.
    std::pair<uint64_t, uint64_t> philox_engine_inputs(uint64_t increment);

    uint64_t initial_seed() const { return initial_seed_; }

    // 4 xoshiro words + initial_seed + philox_offset.
    static constexpr int kStateWords = 6;
    void get_state(uint64_t out[kStateWords]) const;
    void set_state(const uint64_t in[kStateWords]);

private:
    uint64_t state_[4]{};
    uint64_t initial_seed_ = 0;
    uint64_t philox_offset_ = 0;
    bool has_spare_ = false;
    double spare_ = 0.0;
};

// The generator of one device index. Indices outside the usable range map onto
// device zero so a stray call still produces a valid stream.
DeviceRng& device_rng(int index);

} // namespace gcu
} // namespace tensorplay
