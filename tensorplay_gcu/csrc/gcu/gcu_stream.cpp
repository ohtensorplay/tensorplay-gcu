#include "gcu/gcu_stream.h"

namespace tensorplay {
namespace gcu {

GCUStream& GCUStream::getDefaultGCUStream(int device) {
    const int index = device < 0 ? gcu_sdk::current_device() : device;
    static thread_local GCUStream view(0, nullptr, false);
    view.rebind(index, nullptr);
    return view;
}

GCUStream& GCUStream::getCurrentGCUStream(int device) {
    const int index = device < 0 ? gcu_sdk::current_device() : device;
    static thread_local GCUStream view(0, nullptr, false);
    view.rebind(index, gcu_sdk::current_stream(index));
    return view;
}

} // namespace gcu
} // namespace tensorplay
