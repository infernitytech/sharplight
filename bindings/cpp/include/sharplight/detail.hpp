// Sharplight C++ bindings: internals shared by the headers. Not part of the API.
#pragma once

#include "error.hpp"

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sharplight::detail {

/// Whether the process is ending: set when the main thread's thread_local objects are destroyed (after main returns or in exit()), which
/// is before static objects are destroyed. The library's NativeAOT runtime detaches the main thread at that point, and any call into it
/// afterwards aborts the process (RhFailFast in ThreadStore::AttachCurrentThread). So handles still alive in static objects are not
/// released then; the process is ending anyway.
inline std::atomic<bool> &process_ending() {
    static std::atomic<bool> ending{false};
    return ending;
}

struct MainThreadSentinel {
    ~MainThreadSentinel() { process_ending().store(true); }
};

/// Constructed during static initialization, i.e. on the main thread before main: its destructor marks the end of the process.
inline bool watch_main_thread() {
    process_ending();
    thread_local MainThreadSentinel sentinel;
    (void)sentinel;
    return true;
}

inline const bool main_thread_watched = watch_main_thread();

/// Whether a handle may still be released.
inline bool may_release() noexcept {
    return !process_ending().load();
}

/// Releases what the library returned (sharplight_free).
struct Free {
    void operator()(void *pointer) const noexcept { sharplight_free(pointer); }
};

/// A result of the library: one allocation, released with one sharplight_free.
template <class T>
using Owned = std::unique_ptr<T, Free>;

/// Runs a C call `call(char **error)` and throws an Error when it fails. The message is copied and released.
template <class Call>
void check(Call &&call) {
    char *error = nullptr;
    sharplight_status status = call(&error);
    if (status == SHARPLIGHT_OK) {
        sharplight_free(error);
        return;
    }
    std::string message = error != nullptr ? std::string(error) : std::string(sharplight_status_name(status));
    sharplight_free(error);
    throw Error(static_cast<Status>(status), message);
}

/// An environment variable, "" when it is not set. MSVC deprecates std::getenv (C4996, an error under /W4 /WX): _dupenv_s there.
inline std::string env(const char *name) {
#if defined(_MSC_VER)
    char *value = nullptr;
    size_t length = 0;
    if (_dupenv_s(&value, &length, name) != 0 || value == nullptr) {
        return std::string();
    }
    std::string result(value);
    std::free(value);
    return result;
#else
    const char *value = std::getenv(name);
    return value != nullptr ? std::string(value) : std::string();
#endif
}

/// A string from the library; "" for NULL.
inline std::string str(const char *text) {
    return text != nullptr ? std::string(text) : std::string();
}

/// An optional string from the library; nullopt for NULL.
inline std::optional<std::string> opt(const char *text) {
    if (text == nullptr) {
        return std::nullopt;
    }
    return std::string(text);
}

/// `count` strings of an array from the library.
inline std::vector<std::string> strs(const char *const *items, size_t count) {
    std::vector<std::string> out;
    if (items == nullptr) {
        return out;
    }
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        out.push_back(str(items[i]));
    }
    return out;
}

/// A copy of `count` values of an array from the library.
template <class T>
std::vector<T> copy(const T *items, size_t count) {
    if (items == nullptr || count == 0) {
        return {};
    }
    return std::vector<T>(items, items + count);
}

/// A result field, or `fallback` when the library's struct ends before it (an older library: docs/c-api.md, "Versions").
template <class S, class T>
T field(const S *s, T S::*member, T fallback = T{}) {
    const char *base = reinterpret_cast<const char *>(s);
    const char *at = reinterpret_cast<const char *>(&(s->*member));
    size_t end = static_cast<size_t>(at - base) + sizeof(T);
    return end <= s->struct_size ? s->*member : fallback;
}

/// Element `index` of a strided array from the library (the `*_size` fields).
template <class T>
const T *at(const T *items, uint32_t stride, size_t index) {
    return reinterpret_cast<const T *>(reinterpret_cast<const char *>(items) + index * stride);
}

/// A string argument as a C string; a string with a NUL is an invalid argument (the library would see it cut off).
inline const char *arg(const std::string &text, const char *what = "string") {
    if (text.find('\0') != std::string::npos) {
        throw Error(Status::invalid_argument, std::string("the ") + what + " contains a NUL character");
    }
    return text.c_str();
}

/// An optional string argument; NULL for nullopt.
inline const char *arg(const std::optional<std::string> &text, const char *what = "string") {
    return text ? arg(*text, what) : nullptr;
}

/// An array of C strings that points into `items`, which must outlive it.
inline std::vector<const char *> args(const std::vector<std::string> &items, const char *what = "string") {
    std::vector<const char *> out;
    out.reserve(items.size());
    for (const std::string &item : items) {
        out.push_back(arg(item, what));
    }
    return out;
}

/// Pointer of a vector's elements, or NULL for an empty one (the C API takes NULL with count 0).
template <class T>
const T *data_or_null(const std::vector<T> &items) {
    return items.empty() ? nullptr : items.data();
}

/// A flag bit when `on`, else 0 (no enum / int mix in a conditional: GCC -Wextra).
inline uint32_t flag(bool on, uint32_t bit) noexcept { return on ? bit : 0u; }

/// Catches what a callback throws (callbacks must not unwind into the library), skips its later calls and rethrows it once the C call
/// returned. Callbacks run one at a time and never after the call returned, so no lock is needed.
class CallbackGuard {
public:
    template <class F>
    void run(F &&f) noexcept {
        if (error_) {
            return;
        }
        try {
            f();
        } catch (...) {
            error_ = std::current_exception();
        }
    }

    void rethrow() const {
        if (error_) {
            std::rethrow_exception(error_);
        }
    }

private:
    std::exception_ptr error_;
};

/// Runs a C call with callbacks guarded by `guard`: an exception of a callback wins over the call's own status.
template <class Call>
void check_guarded(CallbackGuard &guard, Call &&call) {
    try {
        check(std::forward<Call>(call));
    } catch (const Error &) {
        guard.rethrow();
        throw;
    }
    guard.rethrow();
}

} // namespace sharplight::detail
