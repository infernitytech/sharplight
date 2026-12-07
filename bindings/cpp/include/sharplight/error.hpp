// Sharplight C++ bindings: errors (docs/cpp.md). Header-only over the C API (sharplight.h).
#pragma once

#include <sharplight.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace sharplight {

/// The status of a failed call (sharplight_status). Values the library adds later keep their number.
enum class Status : int32_t {
    ok = SHARPLIGHT_OK,
    invalid_argument = SHARPLIGHT_ERROR_INVALID_ARGUMENT,
    abi_mismatch = SHARPLIGHT_ERROR_ABI_MISMATCH,
    invalid_state = SHARPLIGHT_ERROR_INVALID_STATE,
    file = SHARPLIGHT_ERROR_FILE,
    model_unsupported = SHARPLIGHT_ERROR_MODEL_UNSUPPORTED,
    out_of_memory = SHARPLIGHT_ERROR_OUT_OF_MEMORY,
    device_lost = SHARPLIGHT_ERROR_DEVICE_LOST,
    cancelled = SHARPLIGHT_ERROR_CANCELLED,
    internal = SHARPLIGHT_ERROR_INTERNAL,
};

/// The library's name of a status ("invalid_argument", ...; "unknown" for other values).
inline const char *status_name(Status status) noexcept {
    return sharplight_status_name(static_cast<sharplight_status>(status));
}

/// A failed call: its status and the library's message. Every function of these bindings throws it on failure.
class Error : public std::runtime_error {
public:
    Error(Status status, const std::string &message) : std::runtime_error(message), status_(status) {}

    /// The status of the call.
    Status status() const noexcept { return status_; }

    /// Whether the call was cancelled (Status::cancelled).
    bool cancelled() const noexcept { return status_ == Status::cancelled; }

private:
    Status status_;
};

} // namespace sharplight
