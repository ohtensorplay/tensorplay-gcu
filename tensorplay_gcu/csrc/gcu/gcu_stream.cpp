#include "gcu/gcu_stream.h"

namespace tensorplay {
namespace gcu {

GCUStream& GCUStream::getDefaultGCUStream(int device) {
    static thread_local GCUStream stream(device);
    return stream;
}

GCUStream& GCUStream::getCurrentGCUStream(int device) {
    const int index = device < 0 ? gcu_sdk::current_device() : device;
    return getDefaultGCUStream(index);
}

} // namespace gcu
} // namespace tensorplay
