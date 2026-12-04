#include "distributed/ECCLUtils.hpp"

#include "Exception.h"

namespace tensorplay {
namespace gcu {
namespace eccl {

size_t dtype_size(int code) {
    switch (code) {
        case 0: return 4;
        case 1: return 8;
        case 2: case 3: return 2;
        case 4: return 4;
        case 5: return 8;
        default: return 4;
    }
}

const char* dtype_name(int code) {
    switch (code) {
        case 0: return "f32";
        case 1: return "f64";
        case 2: return "f16";
        case 3: return "bf16";
        case 4: return "i32";
        case 5: return "i64";
        default: return "unknown";
    }
}

void check_rank(int rank, int world_size) {
    TP_CHECK(rank >= 0 && rank < world_size, "gcu: rank outside the process group");
}

} // namespace eccl
} // namespace gcu
} // namespace tensorplay
