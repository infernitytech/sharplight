// Sharplight C++ bindings: live transcription and speech conversations, sessions that take audio as it arrives and deliver results on an
// engine thread (docs/c-api.md, "Live transcription", "Speech conversations").
#pragma once

#include "tasks.hpp"

#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sharplight {

/// Kinds of transcript updates (sharplight_transcript_kind).
enum class TranscriptKind : uint32_t {
    /// The whole unconfirmed text after the last final text; replaces the previous partial text.
    partial = SHARPLIGHT_TRANSCRIPT_PARTIAL,
    /// Newly confirmed text; it never changes, the next final text follows it.
    final_text = SHARPLIGHT_TRANSCRIPT_FINAL,
};

/// One update of a live transcription (sharplight_transcript_update). The transcript so far is every final text followed by the latest
/// partial text; texts keep the leading space that separates them from what precedes them.
struct TranscriptUpdate {
    TranscriptKind kind = TranscriptKind::partial;
    /// Start of the text, from the first pushed sample.
    double start_ms = 0;
    double end_ms = 0;
    /// The audio received when the update was made (its latency is received_ms - end_ms).
    double received_ms = 0;
    /// May be "" (a partial text when nothing is unconfirmed).
    std::string text;
    /// ISO 639-1, given or detected; nullopt when unknown.
    std::optional<std::string> language;

    bool is_final() const noexcept { return kind == TranscriptKind::final_text; }
};

/// Receives the updates of a live transcription. Runs on an engine thread, one call at a time and in order, never after finish() returned.
/// Return quickly (the transcription waits for it); do not push or call the engine from it (Cancellation::cancel is fine).
using TranscriptCallback = std::function<void(const TranscriptUpdate &)>;

/// Options of Model::transcribe_live (sharplight_live_transcription_options).
struct LiveTranscriptionOptions {
    /// ISO 639-1, e.g. "en"; nullopt = detected.
    std::optional<std::string> language;
    /// Words or spelling to prefer (models with prompts, e.g. Whisper).
    std::optional<std::string> prompt;
    /// Translate into English (models that can).
    bool translate = false;
    /// Only final updates.
    bool no_partials = false;
    /// How much new audio triggers the next update, 100..30000; 0 = 1000.
    uint32_t update_interval_ms = 0;
    /// The longest unconfirmed audio decoded at once, 1000..600000; 0 = 24000.
    uint32_t max_pending_audio_ms = 0;
    /// Consecutive decodes that must agree on a word to confirm it, 1..10; 0 = 2.
    int32_t agreement_passes = 0;
    /// Stops the transcription; nullopt = the session's own (LiveTranscription::cancel).
    std::optional<Cancellation> cancellation;
    /// Receives the updates; empty = they are queued for LiveTranscription::poll.
    TranscriptCallback on_update;
};

/// Sampling of a speech conversation's audio codes and text tokens (temperature 0 = greedy; top_k 0 and top_p 0 / 1 = off).
struct ConversationSampling {
    float audio_temperature = 0;
    int32_t audio_top_k = 0;
    float audio_top_p = 0;
    float text_temperature = 0;
    int32_t text_top_k = 0;
    float text_top_p = 0;
};

/// One event of a speech conversation: a piece of the model's text or of its audio.
struct ConversationEvent {
    enum class Kind { text, audio };
    Kind kind = Kind::text;
    /// Kind::text: the piece (with its leading space when it starts a word).
    std::string text;
    /// Kind::text: from the start of the conversation.
    double time_ms = 0;
    /// Kind::audio: the samples (copied).
    Audio audio;
    /// Kind::audio: from the start of the conversation.
    double start_ms = 0;
};

/// Receives a piece of the text the model speaks and its time from the start of the conversation. Runs on an engine thread.
using ConversationTextCallback = std::function<void(std::string_view text, double time_ms)>;

/// Options of Model::converse (sharplight_speech_conversation_options).
struct ConversationOptions {
    /// One of the model's voices (Qwen2.5-Omni: "Chelsie", "Ethan"); nullopt = its default.
    std::optional<std::string> voice;
    /// Reproducible sampling.
    std::optional<uint64_t> seed;
    /// nullopt = the model's own settings.
    std::optional<ConversationSampling> sampling;
    /// How long a full-duplex model (Moshi) keeps listening to silence after the input ended, up to 600000; 0 = 5000.
    uint32_t listen_after_ms = 0;
    /// Stop when the input ends (listen_after_ms must be 0).
    bool no_listen_after = false;
    /// Full-duplex models: codec frames per audio chunk (Moshi: 80 ms each), 1..1000; 0 = 4.
    uint32_t chunk_frames = 0;
    /// Stops the conversation; nullopt = the session's own (SpeechConversation::cancel).
    std::optional<Cancellation> cancellation;
    /// Receives the model's text (engine thread, one call at a time, in order: a chunk's text before its audio).
    ConversationTextCallback on_text;
    /// Receives the model's audio (borrowed; engine thread, start_ms from the start of the conversation).
    AudioCallback on_audio;
};

namespace detail {

/// What the callbacks of a session share with it: the user's callbacks, the queued events without one, the texts and a callback's
/// exception. Callbacks run on engine threads while the owner pushes or reads, so everything is behind the mutex.
template <class Event>
struct SessionShared {
    std::mutex mutex;
    std::deque<Event> queue;
    std::exception_ptr error;
    std::string final_text;
    std::string partial_text;
    /// Set at the start: the options' cancellation or the session's own.
    std::optional<Cancellation> cancellation;
    /// Whether `cancellation` is the session's own (a callback's exception cancels only that one: the caller's may serve other calls).
    bool own_cancellation = false;

    /// Runs a user callback: an exception is rethrown by finish() and skips the later callbacks; it stops the session when the session
    /// has its own cancellation.
    template <class F>
    void guard(F &&f) noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (error) {
                return;
            }
        }
        try {
            f();
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                error = std::current_exception();
            }
            if (own_cancellation) {
                cancellation->cancel();
            }
        }
    }
};

using FinishFunction = sharplight_status (*)(void *, char **);
using PushFunction = sharplight_status (*)(void *, const float *, size_t, uint32_t, uint32_t, char **);

inline sharplight_status live_push(void *h, const float *samples, size_t frames, uint32_t rate, uint32_t channels, char **e) {
    return sharplight_live_transcription_push(static_cast<sharplight_live_transcription *>(h), samples, frames, rate, channels, e);
}

inline sharplight_status live_finish(void *h, char **e) {
    return sharplight_live_transcription_finish(static_cast<sharplight_live_transcription *>(h), e);
}

inline sharplight_status conversation_push(void *h, const float *samples, size_t frames, uint32_t rate, uint32_t channels, char **e) {
    return sharplight_speech_conversation_push(static_cast<sharplight_speech_conversation *>(h), samples, frames, rate, channels, e);
}

inline sharplight_status conversation_finish(void *h, char **e) {
    return sharplight_speech_conversation_finish(static_cast<sharplight_speech_conversation *>(h), e);
}

/// The handle side of a session: push, finish, release on destruction.
template <class Event>
class Session {
public:
    Session() = default;
    Session(const Session &) = delete;
    Session &operator=(const Session &) = delete;

    ~Session() { release(); }

    void push(const float *samples, size_t frames, uint32_t sample_rate, uint32_t channels) {
        if (channels == 0) {
            throw Error(Status::invalid_argument, "audio needs at least one channel");
        }
        std::lock_guard<std::mutex> lock(push_mutex_);
        if (handle_ == nullptr) {
            throw Error(Status::invalid_state, "the session is finished");
        }
        check([&](char **e) { return push_(handle_, samples, frames, sample_rate, channels, e); });
    }

    /// Ends the input, waits for the rest and releases the handle; a callback's exception wins over the call's status.
    void finish() {
        void *handle = nullptr;
        {
            std::lock_guard<std::mutex> lock(push_mutex_);
            handle = std::exchange(handle_, nullptr);
        }
        if (handle == nullptr) {
            throw Error(Status::invalid_state, "the session is finished");
        }
        std::exception_ptr status;
        try {
            check([&](char **e) { return finish_(handle, e); });
        } catch (...) {
            status = std::current_exception();
        }
        std::exception_ptr callback;
        {
            std::lock_guard<std::mutex> lock(shared_->mutex);
            callback = shared_->error;
        }
        if (callback) {
            std::rethrow_exception(callback);
        }
        if (status) {
            std::rethrow_exception(status);
        }
    }

    bool finished() const {
        std::lock_guard<std::mutex> lock(push_mutex_);
        return handle_ == nullptr;
    }

    std::vector<Event> poll() {
        if (has_callback_) {
            throw Error(Status::invalid_state, "the events go to the callback given at the start");
        }
        std::lock_guard<std::mutex> lock(shared_->mutex);
        std::vector<Event> out(std::make_move_iterator(shared_->queue.begin()), std::make_move_iterator(shared_->queue.end()));
        shared_->queue.clear();
        return out;
    }

    // Set up by the start functions.
    SessionShared<Event> *shared_ = nullptr; // owned by the session's sink, which outlives it
    const Cancellation *cancel_ = nullptr;
    std::shared_ptr<void> keep_alive_; // the model, which must outlive the handle
    void *handle_ = nullptr;
    bool own_cancellation_ = false;
    bool has_callback_ = false;
    PushFunction push_ = nullptr;
    FinishFunction finish_ = nullptr;
    mutable std::mutex push_mutex_;

private:
    /// Not finished: stop at once (only an own cancellation: the caller's may serve other calls) and release, ignoring errors.
    void release() noexcept {
        if (handle_ == nullptr || !may_release()) {
            return;
        }
        if (own_cancellation_ && cancel_ != nullptr) {
            cancel_->cancel();
        }
        finish_(std::exchange(handle_, nullptr), nullptr);
    }
};

inline TranscriptUpdate transcript_update(const sharplight_transcript_update *u) {
    TranscriptUpdate out;
    out.kind = static_cast<TranscriptKind>(u->kind);
    out.start_ms = u->start_ms;
    out.end_ms = u->end_ms;
    out.received_ms = u->received_ms;
    out.text = str(u->text);
    out.language = opt(field(u, &sharplight_transcript_update::language));
    return out;
}

struct LiveSink {
    SessionShared<TranscriptUpdate> shared;
    TranscriptCallback on_update;
};

inline void SHARPLIGHT_CALL transcript_trampoline(void *user_data, const sharplight_transcript_update *update) {
    auto *sink = static_cast<LiveSink *>(user_data);
    try {
        TranscriptUpdate u = transcript_update(update);
        {
            std::lock_guard<std::mutex> lock(sink->shared.mutex);
            if (u.is_final()) {
                sink->shared.final_text += u.text;
                sink->shared.partial_text.clear();
            } else {
                sink->shared.partial_text = u.text;
            }
            if (!sink->on_update) {
                sink->shared.queue.push_back(std::move(u));
                return;
            }
        }
        sink->shared.guard([&] { sink->on_update(u); });
    } catch (...) {
        // Out of memory copying the update: nothing may unwind into the library.
    }
}

struct ConversationSink {
    SessionShared<ConversationEvent> shared;
    ConversationTextCallback on_text;
    AudioCallback on_audio;
};

inline void SHARPLIGHT_CALL conversation_text_trampoline(void *user_data, const char *text, double time_ms) {
    auto *sink = static_cast<ConversationSink *>(user_data);
    try {
        std::string_view piece = text != nullptr ? std::string_view(text) : std::string_view();
        {
            std::lock_guard<std::mutex> lock(sink->shared.mutex);
            sink->shared.final_text.append(piece.data(), piece.size());
            if (!sink->on_text) {
                ConversationEvent event;
                event.kind = ConversationEvent::Kind::text;
                event.text = std::string(piece);
                event.time_ms = time_ms;
                sink->shared.queue.push_back(std::move(event));
                return;
            }
        }
        sink->shared.guard([&] { sink->on_text(piece, time_ms); });
    } catch (...) {
    }
}

inline void SHARPLIGHT_CALL conversation_audio_trampoline(void *user_data, const sharplight_audio_chunk *chunk) {
    auto *sink = static_cast<ConversationSink *>(user_data);
    try {
        AudioChunk c = audio_chunk(chunk);
        if (!sink->on_audio) {
            ConversationEvent event;
            event.kind = ConversationEvent::Kind::audio;
            event.audio.samples = c.copy();
            event.audio.channels = c.channels;
            event.audio.sample_rate = c.sample_rate;
            event.start_ms = c.start_ms;
            std::lock_guard<std::mutex> lock(sink->shared.mutex);
            sink->shared.queue.push_back(std::move(event));
            return;
        }
        sink->shared.guard([&] { sink->on_audio(c); });
    } catch (...) {
    }
}

inline Cancellation session_cancellation(const std::optional<Cancellation> &given, bool &own) {
    own = !given.has_value();
    return given ? *given : Cancellation();
}

} // namespace detail

/// A live transcription (Model::transcribe_live): audio pushed as it arrives, transcript updates coming back on an engine thread (to the
/// options' on_update, or queued for poll()). Move-only. finish() ends the input and waits for the rest; destroying an unfinished session
/// stops it at once (cancels its own cancellation) and releases it. A model runs one live transcription at a time.
class LiveTranscription {
public:
    LiveTranscription(LiveTranscription &&) noexcept = default;

    /// At process exit the handle is not finished (see detail::may_release), so the engine may still call the callbacks: their state is
    /// left alive then.
    ~LiveTranscription() {
        if (session_ != nullptr && session_->handle_ != nullptr && !detail::may_release()) {
            (void)sink_.release();
        }
    }

    /// Releases this session first (its callbacks may still run until then), then takes `other`'s.
    LiveTranscription &operator=(LiveTranscription &&other) noexcept {
        if (this != &other) {
            session_.reset();
            sink_ = std::move(other.sink_);
            session_ = std::move(other.session_);
        }
        return *this;
    }

    /// Internal: starts the session on `model`, keeping `keep` (the model) alive with it (Model::transcribe_live).
    static LiveTranscription start(sharplight_model *model, const LiveTranscriptionOptions &options, std::shared_ptr<void> keep);

    /// Pushes `frames` frames of `channels` interleaved float samples at `sample_rate` Hz (copied; any rate and channel count, also
    /// changing between pushes). Returns at once; push from one thread, or keep the order yourself. Throws the transcription's error once
    /// it failed or was cancelled.
    void push(const float *samples, size_t frames, uint32_t sample_rate, uint32_t channels = 1) const {
        session_->push(samples, frames, sample_rate, channels);
    }

    /// Pushes audio.
    void push(const Audio &audio) const { push(detail::data_or_null(audio.samples), audio.frames(), audio.sample_rate, audio.channels); }

    /// Ends the input, waits until the rest is transcribed and releases the session; returns the final transcript. Throws the
    /// transcription's error (Status::cancelled when it was cancelled), or what the update callback threw (which also stopped it
    /// unless the options gave a cancellation).
    std::string finish() {
        session_->finish();
        return final_text();
    }

    /// Stops the transcription (finish() then throws Status::cancelled). Any thread.
    void cancel() const { sink_->shared.cancellation->cancel(); }

    /// The cancellation that stops it (the options' or the session's own).
    Cancellation cancellation() const { return *sink_->shared.cancellation; }

    bool finished() const { return session_->finished(); }

    /// The transcript so far: every final text and the latest partial text.
    std::string text() const {
        std::lock_guard<std::mutex> lock(sink_->shared.mutex);
        return sink_->shared.final_text + sink_->shared.partial_text;
    }

    /// The confirmed transcript so far.
    std::string final_text() const {
        std::lock_guard<std::mutex> lock(sink_->shared.mutex);
        return sink_->shared.final_text;
    }

    /// The updates that came since the last poll (without an on_update callback; Status::invalid_state with one).
    std::vector<TranscriptUpdate> poll() const { return session_->poll(); }

    /// The C handle, for calls of the C API; nullptr once finished.
    sharplight_live_transcription *handle() const noexcept { return static_cast<sharplight_live_transcription *>(session_->handle_); }

private:
    LiveTranscription() = default;

    // The sink is declared first so that it is destroyed after the session (whose destructor still lets callbacks run).
    std::unique_ptr<detail::LiveSink> sink_;
    std::unique_ptr<detail::Session<TranscriptUpdate>> session_;
};

inline LiveTranscription LiveTranscription::start(sharplight_model *model, const LiveTranscriptionOptions &options, std::shared_ptr<void> keep) {
    LiveTranscription out;
    out.sink_ = std::make_unique<detail::LiveSink>();
    out.session_ = std::make_unique<detail::Session<TranscriptUpdate>>();
    detail::Session<TranscriptUpdate> &s = *out.session_;
    out.sink_->on_update = options.on_update;
    out.sink_->shared.cancellation = detail::session_cancellation(options.cancellation, s.own_cancellation_);
    out.sink_->shared.own_cancellation = s.own_cancellation_;
    s.shared_ = &out.sink_->shared;
    s.cancel_ = &*out.sink_->shared.cancellation;
    s.has_callback_ = static_cast<bool>(options.on_update);
    s.keep_alive_ = std::move(keep);
    s.push_ = detail::live_push;
    s.finish_ = detail::live_finish;
    sharplight_live_transcription_options raw = SHARPLIGHT_LIVE_TRANSCRIPTION_OPTIONS_INIT;
    raw.flags = detail::flag(options.translate, SHARPLIGHT_TRANSCRIBE_TRANSLATE) | detail::flag(options.no_partials, SHARPLIGHT_LIVE_NO_PARTIALS);
    raw.language = detail::arg(options.language, "language");
    raw.prompt = detail::arg(options.prompt, "prompt");
    raw.cancellation = out.sink_->shared.cancellation->handle();
    raw.on_update = detail::transcript_trampoline;
    raw.user_data = out.sink_.get();
    raw.update_interval_ms = options.update_interval_ms;
    raw.max_pending_audio_ms = options.max_pending_audio_ms;
    raw.agreement_passes = options.agreement_passes;
    sharplight_live_transcription *live = nullptr;
    detail::check([&](char **e) { return sharplight_live_transcription_start(model, &raw, &live, e); });
    s.handle_ = live;
    return out;
}

/// A spoken conversation (Model::converse): the user's audio pushed as it arrives, the model's spoken reply and its text coming back on an
/// engine thread (to the options' callbacks, or queued for poll()). Move-only. A full-duplex model (Moshi) listens and speaks at once; a
/// turn-based one (Qwen2.5-Omni, MiniCPM-o) answers once the input is finished. finish() ends the input and waits for the reply;
/// destroying an unfinished conversation stops it at once and releases it.
class SpeechConversation {
public:
    SpeechConversation(SpeechConversation &&) noexcept = default;

    /// At process exit the handle is not finished (see detail::may_release), so the engine may still call the callbacks: their state is
    /// left alive then.
    ~SpeechConversation() {
        if (session_ != nullptr && session_->handle_ != nullptr && !detail::may_release()) {
            (void)sink_.release();
        }
    }

    /// Releases this session first (its callbacks may still run until then), then takes `other`'s.
    SpeechConversation &operator=(SpeechConversation &&other) noexcept {
        if (this != &other) {
            session_.reset();
            sink_ = std::move(other.sink_);
            session_ = std::move(other.session_);
        }
        return *this;
    }

    /// Internal: starts the session on `model`, keeping `keep` (the model) alive with it (Model::converse).
    static SpeechConversation start(sharplight_model *model, const ConversationOptions &options, std::shared_ptr<void> keep);

    /// Pushes the user's audio: `frames` frames of `channels` interleaved float samples at `sample_rate` Hz (copied). Returns at once.
    void push(const float *samples, size_t frames, uint32_t sample_rate, uint32_t channels = 1) const {
        session_->push(samples, frames, sample_rate, channels);
    }

    /// Pushes audio.
    void push(const Audio &audio) const { push(detail::data_or_null(audio.samples), audio.frames(), audio.sample_rate, audio.channels); }

    /// Ends the input, waits until the model's reply is delivered and releases the conversation; returns the text the model spoke.
    /// Throws its error (Status::cancelled when it was cancelled), or what a callback threw (which also stopped it unless the
    /// options gave a cancellation).
    std::string finish() {
        session_->finish();
        return text();
    }

    /// Stops the conversation (finish() then throws Status::cancelled). Any thread.
    void cancel() const { sink_->shared.cancellation->cancel(); }

    /// The cancellation that stops it (the options' or the conversation's own).
    Cancellation cancellation() const { return *sink_->shared.cancellation; }

    bool finished() const { return session_->finished(); }

    /// The text the model spoke so far.
    std::string text() const {
        std::lock_guard<std::mutex> lock(sink_->shared.mutex);
        return sink_->shared.final_text;
    }

    /// The events that came since the last poll: text pieces without an on_text callback, audio without an on_audio callback (copied).
    /// Status::invalid_state when both callbacks were given.
    std::vector<ConversationEvent> poll() const { return session_->poll(); }

    /// The C handle, for calls of the C API; nullptr once finished.
    sharplight_speech_conversation *handle() const noexcept { return static_cast<sharplight_speech_conversation *>(session_->handle_); }

private:
    SpeechConversation() = default;

    std::unique_ptr<detail::ConversationSink> sink_;
    std::unique_ptr<detail::Session<ConversationEvent>> session_;
};

inline SpeechConversation SpeechConversation::start(sharplight_model *model, const ConversationOptions &options, std::shared_ptr<void> keep) {
    SpeechConversation out;
    out.sink_ = std::make_unique<detail::ConversationSink>();
    out.session_ = std::make_unique<detail::Session<ConversationEvent>>();
    detail::Session<ConversationEvent> &s = *out.session_;
    out.sink_->on_text = options.on_text;
    out.sink_->on_audio = options.on_audio;
    out.sink_->shared.cancellation = detail::session_cancellation(options.cancellation, s.own_cancellation_);
    out.sink_->shared.own_cancellation = s.own_cancellation_;
    s.shared_ = &out.sink_->shared;
    s.cancel_ = &*out.sink_->shared.cancellation;
    s.has_callback_ = options.on_text && options.on_audio;
    s.keep_alive_ = std::move(keep);
    s.push_ = detail::conversation_push;
    s.finish_ = detail::conversation_finish;
    sharplight_speech_conversation_options raw = SHARPLIGHT_SPEECH_CONVERSATION_OPTIONS_INIT;
    raw.flags = detail::flag(options.seed.has_value(), SHARPLIGHT_CONVERSATION_SEED) | detail::flag(options.sampling.has_value(), SHARPLIGHT_CONVERSATION_SAMPLING) |
                detail::flag(options.no_listen_after, SHARPLIGHT_CONVERSATION_NO_LISTEN_AFTER);
    raw.voice = detail::arg(options.voice, "voice");
    raw.cancellation = out.sink_->shared.cancellation->handle();
    raw.on_text = detail::conversation_text_trampoline;
    raw.on_audio = detail::conversation_audio_trampoline;
    raw.user_data = out.sink_.get();
    raw.seed = options.seed.value_or(0);
    raw.listen_after_ms = options.listen_after_ms;
    raw.chunk_frames = options.chunk_frames;
    if (options.sampling) {
        raw.audio_temperature = options.sampling->audio_temperature;
        raw.audio_top_k = options.sampling->audio_top_k;
        raw.audio_top_p = options.sampling->audio_top_p;
        raw.text_temperature = options.sampling->text_temperature;
        raw.text_top_k = options.sampling->text_top_k;
        raw.text_top_p = options.sampling->text_top_p;
    }
    sharplight_speech_conversation *conversation = nullptr;
    detail::check([&](char **e) { return sharplight_speech_conversation_start(model, &raw, &conversation, e); });
    s.handle_ = conversation;
    return out;
}

} // namespace sharplight
