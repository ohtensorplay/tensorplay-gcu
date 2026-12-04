#pragma once

// Per-device pseudo-random number state. The generator is a splitmix-seeded
// xoshiro256** stream so that draws are reproducible on any host and a state
// snapshot is a fixed-size block of four 64-bit words.

#include <cstdint>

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

    uint64_t initial_seed() const { return initial_seed_; }

    // The generator state is four words; snapshots round-trip through them.
    static constexpr int kStateWords = 4;
    void get_state(uint64_t out[kStateWords]) const;
    void set_state(const uint64_t in[kStateWords]);

private:
    uint64_t state_[kStateWords]{};
    uint64_t initial_seed_ = 0;
    bool has_spare_ = false;
    double spare_ = 0.0;
};

// The generator of one device index. Indices outside the usable range map onto
// device zero so a stray call still produces a valid stream.
DeviceRng& device_rng(int index);

} // namespace gcu
} // namespace tensorplay
