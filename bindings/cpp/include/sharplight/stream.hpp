// Sharplight C++ bindings: a streamed answer read piece by piece on the caller's thread (Model::chat on a worker thread).
#pragma once

#include "model.hpp"

#include <condition_variable>
#include <deque>
#include <exception>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace sharplight {

namespace detail {

struct StreamState {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::string> pieces;
    bool done = false;
    std::optional<ChatResult> result;
    std::exception_ptr error;
};

} // namespace detail

/// A streamed answer (Model::stream): a worker thread runs the request and hands its text pieces over. Read them with next() or a range-for
/// loop, then finish() for the result. Destroying the stream before the end cancels the request and waits for the worker. Movable, not
/// copyable; read it from one thread.
class ChatStream {
public:
    /// Starts `request` on `model`. Its cancellation is replaced by the stream's own (cancellation()).
    ChatStream(const Model &model, ChatRequest request) : state_(std::make_shared<detail::StreamState>()) {
        request.cancellation = cancellation_;
        auto state = state_;
        worker_ = std::thread([model, request = std::move(request), state]() {
            std::optional<ChatResult> result;
            std::exception_ptr error;
            try {
                result = model.chat(request, [&](std::string_view piece) {
                    std::lock_guard<std::mutex> lock(state->mutex);
                    state->pieces.emplace_back(piece);
                    state->ready.notify_one();
                });
            } catch (...) {
                error = std::current_exception();
            }
            std::lock_guard<std::mutex> lock(state->mutex);
            state->result = std::move(result);
            state->error = error;
            state->done = true;
            state->ready.notify_one();
        });
    }

    ChatStream(ChatStream &&) noexcept = default;
    ChatStream &operator=(ChatStream &&other) noexcept {
        if (this != &other) {
            stop();
            state_ = std::move(other.state_);
            cancellation_ = std::move(other.cancellation_);
            worker_ = std::move(other.worker_);
        }
        return *this;
    }

    ChatStream(const ChatStream &) = delete;
    ChatStream &operator=(const ChatStream &) = delete;

    ~ChatStream() { stop(); }

    /// The next piece of the answer's text; nullopt at the end (also when the request failed: finish() throws then). Blocks until there
    /// is one.
    std::optional<std::string> next() {
        std::unique_lock<std::mutex> lock(state_->mutex);
        state_->ready.wait(lock, [&] { return !state_->pieces.empty() || state_->done; });
        if (state_->pieces.empty()) {
            return std::nullopt;
        }
        std::string piece = std::move(state_->pieces.front());
        state_->pieces.pop_front();
        return piece;
    }

    /// Waits for the end and returns the answer (its text is all pieces, also those not read), or throws the request's Error.
    ChatResult finish() {
        if (worker_.joinable()) {
            worker_.join();
        }
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->error) {
            std::rethrow_exception(state_->error);
        }
        return *state_->result;
    }

    /// Cancels the request: the stream ends soon and finish() throws an Error with Status::cancelled.
    void cancel() const noexcept { cancellation_.cancel(); }

    /// The request's cancellation.
    const Cancellation &cancellation() const noexcept { return cancellation_; }

    /// Input iterator over the pieces (range-for).
    class iterator {
    public:
        using iterator_category = std::input_iterator_tag;
        using value_type = std::string;
        using difference_type = std::ptrdiff_t;
        using pointer = const std::string *;
        using reference = const std::string &;

        iterator() = default;
        explicit iterator(ChatStream *stream) : stream_(stream) { advance(); }

        reference operator*() const { return *piece_; }
        pointer operator->() const { return &*piece_; }

        iterator &operator++() {
            advance();
            return *this;
        }

        bool operator==(const iterator &other) const { return stream_ == other.stream_; }
        bool operator!=(const iterator &other) const { return stream_ != other.stream_; }

    private:
        void advance() {
            piece_ = stream_->next();
            if (!piece_) {
                stream_ = nullptr;
            }
        }

        ChatStream *stream_ = nullptr;
        std::optional<std::string> piece_;
    };

    iterator begin() { return iterator(this); }
    iterator end() { return iterator(); }

private:
    void stop() noexcept {
        if (worker_.joinable()) {
            bool done = false;
            {
                std::lock_guard<std::mutex> lock(state_->mutex);
                done = state_->done;
            }
            if (!done) {
                cancellation_.cancel();
            }
            worker_.join();
        }
    }

    std::shared_ptr<detail::StreamState> state_;
    Cancellation cancellation_;
    std::thread worker_;
};

inline ChatStream Model::stream(ChatRequest request) const {
    return ChatStream(*this, std::move(request));
}

} // namespace sharplight
