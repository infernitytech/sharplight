// Sharplight C++ bindings: output buffers (sharplight_output_allocator; docs/c-api.md, "Output buffers"). The large arrays of a result
// (samples, pixels, embedding values, depth / class maps, mesh arrays) go into memory the bindings or the caller hand out instead of the
// result's own allocation.
#pragma once

#include "detail.hpp"

#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

namespace sharplight {

namespace detail {

/// The internal allocator of one call: each array the library places goes into a std::vector of the bindings, which the result then takes
/// over with take() (no copy of pixels, frames or samples). The vector's element type follows the alignment the library asks for (1: bytes,
/// 4: floats, 8: doubles); take() of another type, or of an array the library did not place, copies. Thread-safe (allocate runs on engine
/// threads too).
class Buffers {
public:
    Buffers() = default;
    Buffers(const Buffers &) = delete;
    Buffers &operator=(const Buffers &) = delete;

    /// The C allocator; `this` must stay put until the call returned.
    sharplight_output_allocator raw() noexcept {
        sharplight_output_allocator out{};
        out.struct_size = static_cast<uint32_t>(sizeof(sharplight_output_allocator));
        out.allocate = &Buffers::allocate_trampoline;
        out.user_data = this;
        return out;
    }

    /// The `count` values at `p` of a result: the vector the library wrote them into, or a copy (NULL / 0 = empty).
    template <class T>
    std::vector<T> take(const T *p, size_t count) {
        if (p == nullptr || count == 0) {
            return {};
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (Buf &b : list_) {
                if constexpr (std::is_same_v<T, uint8_t>) {
                    if (b.kind == 1 && b.u8.data() == p && b.u8.size() >= count) {
                        b.kind = 0;
                        b.u8.resize(count);
                        return std::move(b.u8);
                    }
                } else if constexpr (std::is_same_v<T, float>) {
                    if (b.kind == 4 && b.f32.data() == p && b.f32.size() >= count) {
                        b.kind = 0;
                        b.f32.resize(count);
                        return std::move(b.f32);
                    }
                } else if constexpr (std::is_same_v<T, double>) {
                    if (b.kind == 8 && b.f64.data() == p && b.f64.size() >= count) {
                        b.kind = 0;
                        b.f64.resize(count);
                        return std::move(b.f64);
                    }
                }
            }
        }
        return std::vector<T>(p, p + count);
    }

private:
    struct Buf {
        int kind = 0; // 0 taken, 1 bytes, 4 floats, 8 doubles
        std::vector<uint8_t> u8;
        std::vector<float> f32;
        std::vector<double> f64;
    };

    void *allocate(size_t size, size_t alignment) {
        Buf b;
        void *p = nullptr;
        if (alignment <= 1) {
            b.kind = 1;
            b.u8.resize(size);
            p = b.u8.data();
        } else if (alignment <= 4) {
            b.kind = 4;
            b.f32.resize((size + 3) / 4);
            p = b.f32.data();
        } else if (alignment <= 8) {
            b.kind = 8;
            b.f64.resize((size + 7) / 8);
            p = b.f64.data();
        } else {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        list_.push_back(std::move(b)); // moving a vector keeps its data pointer
        return p;
    }

    static void *SHARPLIGHT_CALL allocate_trampoline(void *user_data, size_t size, size_t alignment) {
        try {
            return static_cast<Buffers *>(user_data)->allocate(size, alignment);
        } catch (...) {
            return nullptr; // the call fails with out of memory; nothing unwinds into the library
        }
    }

    std::mutex mutex_;
    std::vector<Buf> list_;
};

} // namespace detail

/// Where a result's large float array goes (sharplight_output_allocator): the embedding values of Model::embed_into /
/// Model::embed_multi_vector_into / Model::embed_audio_into, the samples of Model::synthesize_speech_into. The library writes straight
/// into it, so a large result skips the copy out of the library's memory; the result's own values / samples field stays empty.
///
///     std::vector<float> values;
///     sharplight::Output output = sharplight::Output::vector(values);
///     sharplight::Embeddings e = model.embed_into({"a", "b"}, output);   // values.size() == e.size() * e.dimensions, e.values empty
///
/// An Output serves one call at a time and may be reused; placed() lists the arrays of the last call. What it refers to (the vector, the
/// buffer) must outlive it.
class Output {
public:
    /// Receives the number of floats of an array and returns where they go (at least that many), or nullptr to fail the call with
    /// Status::out_of_memory. Runs during the call, on the calling thread or one of the engine's; must not call the engine.
    using Place = std::function<float *(size_t floats)>;

    /// Into `values`, resized to the array's length (cleared when the result has none). One array per call: a result with several needs
    /// Output::with.
    static Output vector(std::vector<float> &values) {
        Output out;
        out.vector_ = &values;
        return out;
    }

    /// Into `buffer`, which holds `capacity` floats (one array, once per call: e.g. a tensor's memory).
    static Output buffer(float *buffer, size_t capacity) {
        Output out;
        out.buffer_ = buffer;
        out.capacity_ = capacity;
        return out;
    }

    /// Into the buffers `place` returns.
    static Output with(Place place) {
        Output out;
        out.place_ = std::move(place);
        return out;
    }

    Output(Output &&other) noexcept { *this = std::move(other); }
    Output &operator=(Output &&other) noexcept {
        vector_ = other.vector_;
        buffer_ = other.buffer_;
        capacity_ = other.capacity_;
        place_ = std::move(other.place_);
        placed_ = std::move(other.placed_);
        return *this;
    }
    Output(const Output &) = delete;
    Output &operator=(const Output &) = delete;

    /// The lengths (floats) of the arrays placed by the last call, in the order the library asked for them.
    std::vector<size_t> placed() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<size_t> out;
        for (const auto &p : placed_) {
            out.push_back(p.second);
        }
        return out;
    }

    /// Internal: starts a call and returns the C allocator (`this` must stay put until the call returned).
    sharplight_output_allocator begin() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            placed_.clear();
            error_ = std::exception_ptr();
            buffer_used_ = false;
            if (vector_ != nullptr) {
                vector_->clear(); // an empty result places nothing: no stale values of the last call
            }
        }
        sharplight_output_allocator out{};
        out.struct_size = static_cast<uint32_t>(sizeof(sharplight_output_allocator));
        out.allocate = &Output::allocate_trampoline;
        out.user_data = this;
        return out;
    }

    /// Internal: runs the C call: the error that made an allocation fail (or an exception of `place`) replaces the call's out of memory.
    template <class Call>
    void check(Call &&call) {
        try {
            detail::check(std::forward<Call>(call));
        } catch (const Error &) {
            std::exception_ptr e;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                e = error_;
            }
            if (e) {
                std::rethrow_exception(e);
            }
            throw;
        }
    }

    /// Internal: makes sure the `count` floats at `p` of a result are in the output: placed there by the library, or copied there now (a
    /// library that did not place them).
    void settle(const float *p, size_t count) {
        if (p == nullptr || count == 0) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto &placed : placed_) {
                if (placed.first == p && placed.second >= count) {
                    return;
                }
            }
        }
        float *dest = place(count);
        std::memcpy(dest, p, count * sizeof(float));
    }

private:
    Output() = default;

    float *place(size_t floats) {
        std::unique_lock<std::mutex> lock(mutex_);
        float *p = nullptr;
        if (vector_ != nullptr) {
            if (!placed_.empty()) {
                throw Error(Status::invalid_argument, "Output::vector takes one array; this result has several (use Output::with)");
            }
            vector_->assign(floats, 0.0f);
            p = vector_->data();
        } else if (buffer_ != nullptr) {
            if (buffer_used_) {
                throw Error(Status::invalid_argument, "Output::buffer takes one array; this result has several (use Output::with)");
            }
            if (capacity_ < floats) {
                throw Error(Status::invalid_argument, "the output buffer holds " + std::to_string(capacity_) + " floats; the result needs " +
                                                          std::to_string(floats));
            }
            buffer_used_ = true;
            p = buffer_;
        } else {
            Place f = place_;
            lock.unlock(); // the callback runs without the lock (it may be slow)
            p = f ? f(floats) : nullptr;
            lock.lock();
            if (p == nullptr) {
                throw Error(Status::out_of_memory, "no output buffer for " + std::to_string(floats) + " floats");
            }
        }
        placed_.emplace_back(p, floats);
        return p;
    }

    void *allocate(size_t size, size_t alignment) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (error_) {
                return nullptr;
            }
        }
        try {
            if (alignment > 4 || size % 4 != 0) {
                throw Error(Status::internal, "an output array of " + std::to_string(size) + " bytes aligned to " + std::to_string(alignment) +
                                                  " is not a float array");
            }
            return place(size / 4);
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            error_ = std::current_exception();
            return nullptr;
        }
    }

    static void *SHARPLIGHT_CALL allocate_trampoline(void *user_data, size_t size, size_t alignment) {
        return static_cast<Output *>(user_data)->allocate(size, alignment);
    }

    std::vector<float> *vector_ = nullptr;
    float *buffer_ = nullptr;
    size_t capacity_ = 0;
    bool buffer_used_ = false;
    Place place_;
    std::vector<std::pair<const float *, size_t>> placed_;
    std::exception_ptr error_;
    mutable std::mutex mutex_;
};

} // namespace sharplight
