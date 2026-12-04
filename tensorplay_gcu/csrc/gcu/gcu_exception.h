#pragma once

#include <string>

#include "Exception.h"
#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

inline void check_status(const std::string& message) {
    TP_CHECK(true, message);
    (void)gcu_sdk::error_string();
}

} // namespace gcu
} // namespace tensorplay
