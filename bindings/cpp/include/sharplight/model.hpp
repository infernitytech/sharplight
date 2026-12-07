// Sharplight C++ bindings: models (load, state, chat, tasks).
#pragma once

#include "tasks.hpp"
#include "text_tasks.hpp"
#include "time_series.hpp"
#include "audio_tasks.hpp"
#include "vision.hpp"
#include "generation.hpp"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sharplight {

class ChatStream;
class LiveTranscription;
class SpeechConversation;
struct LiveTranscriptionOptions;
struct SpeechConversationOptions;

namespace detail {

struct ModelState {
    sharplight_model *handle = nullptr;
    // Held so that the engine is destroyed after its last model.
    std::shared_ptr<EngineState> engine;

    ModelState() = default;
    ModelState(const ModelState &) = delete;
    ModelState &operator=(const ModelState &) = delete;

    ~ModelState() {
        if (handle != nullptr && may_release()) {
            sharplight_model_destroy(handle, nullptr);
        }
    }
};

} // namespace detail

/// A model of an engine: its file and load settings, loaded or not (sharplight_model). Copies share one model; it is unloaded and destroyed
/// when the last copy is gone. Every member may be called from any thread, concurrently: chat requests are batched over the model's slots.
class Model {
public:
    /// Loads the model (weights, kernels, upload). Blocks until it is loaded; nothing to do when it is. Cancelling ends the load with
    /// Status::cancelled and leaves the model unloaded.
    void load(const LoadOptions &options = {}) const {
        detail::ProgressSink sink;
        sink.callback = &options.on_progress;
        sharplight_load_options raw = SHARPLIGHT_LOAD_OPTIONS_INIT;
        if (options.on_progress) {
            raw.progress = detail::progress_trampoline;
            raw.progress_user_data = &sink;
        }
        raw.cancellation = detail::handle(options.cancellation);
        detail::check_guarded(sink.guard, [&](char **e) { return sharplight_model_load(state_->handle, &raw, e); });
    }

    /// Unloads the model and returns its device memory; running requests may take up to `drain_ms` milliseconds.
    void unload(uint32_t drain_ms = 0) const {
        detail::check([&](char **e) { return sharplight_model_unload(state_->handle, drain_ms, e); });
    }

    /// The model's state and memory.
    ModelInfo info() const {
        sharplight_model_info *info = nullptr;
        detail::check([&](char **e) { return sharplight_model_get_info(state_->handle, &info, e); });
        detail::Owned<sharplight_model_info> owned(info);
        ModelInfo out;
        out.state = static_cast<ModelState>(info->state);
        out.resident_bytes = info->resident_bytes;
        out.estimated_bytes = info->estimated_bytes;
        out.idle_ms = info->idle_ms;
        out.path = detail::str(info->path);
        out.device_id = detail::opt(info->device_id);
        out.error = detail::opt(info->error);
        out.active_requests = detail::field(info, &sharplight_model_info::active_requests);
        return out;
    }

    /// How the loaded model was loaded and compiled. Status::invalid_state when it is not loaded.
    LoadStatistics load_statistics() const {
        sharplight_load_statistics *s = nullptr;
        detail::check([&](char **e) { return sharplight_model_get_load_statistics(state_->handle, &s, e); });
        detail::Owned<sharplight_load_statistics> owned(s);
        LoadStatistics out;
        out.device_count = s->device_count;
        out.reading_ms = s->reading_ms;
        out.building_ms = s->building_ms;
        out.placing_ms = s->placing_ms;
        out.compiling_ms = s->compiling_ms;
        out.device_compiling_ms = s->device_compiling_ms;
        out.uploading_ms = s->uploading_ms;
        out.kernels = s->kernels;
        out.kernels_from_cache = s->kernels_from_cache;
        out.pipelines = s->pipelines;
        out.pipelines_from_device_code = s->pipelines_from_device_code;
        out.rejected_device_code = s->rejected_device_code;
        out.pipeline_ms = s->pipeline_ms;
        out.model_artifact_entries = detail::field(s, &sharplight_load_statistics::model_artifact_entries);
        return out;
    }

    /// What the loaded model offers for its task. Status::invalid_state when it is not loaded.
    TaskInfo task_info() const {
        sharplight_task_info *t = nullptr;
        detail::check([&](char **e) { return sharplight_model_get_task_info(state_->handle, &t, e); });
        detail::Owned<sharplight_task_info> owned(t);
        TaskInfo out;
        uint32_t flags = t->flags;
        out.detects_language = (flags & SHARPLIGHT_TASK_INFO_DETECTS_LANGUAGE) != 0;
        out.requires_language = (flags & SHARPLIGHT_TASK_INFO_REQUIRES_LANGUAGE) != 0;
        out.translates = (flags & SHARPLIGHT_TASK_INFO_TRANSLATES) != 0;
        out.scores_images = (flags & SHARPLIGHT_TASK_INFO_SCORES_IMAGES) != 0;
        out.task = detail::str(t->task);
        out.model_name = detail::str(t->model_name);
        out.architecture = detail::str(t->architecture);
        out.dimensions = t->dimensions;
        out.sample_rate = t->sample_rate;
        out.channels = t->channels;
        out.max_sequence_length = t->max_sequence_length;
        out.voices = detail::strs(t->voices, t->voice_count);
        out.languages = detail::strs(t->languages, t->language_count);
        out.labels = detail::strs(t->labels, t->label_count);
        const char *const *names = detail::field(t, &sharplight_task_info::prompt_names);
        const char *const *prompts = detail::field(t, &sharplight_task_info::prompts);
        size_t prompt_count = detail::field(t, &sharplight_task_info::prompt_count);
        for (size_t i = 0; names != nullptr && prompts != nullptr && i < prompt_count; ++i) {
            out.prompts.push_back({detail::str(names[i]), detail::str(prompts[i])});
        }
        out.guidance_scales = detail::copy(detail::field(t, &sharplight_task_info::guidance_scales),
                                           detail::field(t, &sharplight_task_info::guidance_scale_count));
        return out;
    }

    /// Answers a chat request on the loaded model. Blocks until the answer is complete.
    ChatResult chat(const ChatRequest &request) const { return run_chat(request, nullptr, nullptr, false); }

    /// Answers a chat request; `on_text` receives the answer's text as it is generated.
    ChatResult chat(const ChatRequest &request, const TextCallback &on_text) const {
        return run_chat(request, on_text ? &on_text : nullptr, nullptr, false);
    }

    /// A spoken answer in the model's own voice (MiniCPM-o, Qwen2.5-Omni): `on_audio` receives its audio, `on_text` (may be empty) its text.
    ChatResult chat_spoken(const ChatRequest &request, const AudioCallback &on_audio, const TextCallback &on_text = {}) const {
        if (!on_audio) {
            throw Error(Status::invalid_argument, "chat_spoken needs an audio callback");
        }
        return run_chat(request, on_text ? &on_text : nullptr, &on_audio, false);
    }

    /// Streams an answer: its text pieces come from the returned ChatStream as they are generated, on the caller's thread (defined in
    /// stream.hpp). The request's cancellation is replaced by the stream's own.
    ChatStream stream(ChatRequest request) const;

    /// Prefills the prompt prefix that requests starting with these messages share into the prefix cache, without an answer.
    ChatResult warm_up(const ChatRequest &prefix) const { return run_chat(prefix, nullptr, nullptr, true); }

    /// Transcribes a whole recording: `frames` frames of `channels` interleaved float samples at `sample_rate` Hz.
    Transcription transcribe(const float *samples, size_t frames, uint32_t sample_rate, uint32_t channels = 1,
                             const TranscriptionOptions &options = {}) const {
        sharplight_transcription_options raw = SHARPLIGHT_TRANSCRIPTION_OPTIONS_INIT;
        raw.flags = options.translate ? SHARPLIGHT_TRANSCRIBE_TRANSLATE : 0u;
        raw.language = detail::arg(options.language, "language");
        raw.prompt = detail::arg(options.prompt, "prompt");
        raw.cancellation = detail::handle(options.cancellation);
        sharplight_transcription_result *r = nullptr;
        detail::check([&](char **e) {
            return sharplight_model_transcribe(state_->handle, samples, frames, sample_rate, channels, &raw, &r, e);
        });
        detail::Owned<sharplight_transcription_result> owned(r);
        Transcription out;
        out.duration_ms = r->duration_ms;
        out.wait_ms = r->wait_ms;
        out.total_ms = r->total_ms;
        out.text = detail::str(r->text);
        out.language = detail::opt(r->language);
        for (size_t i = 0; r->segments != nullptr && i < r->segment_count; ++i) {
            const sharplight_transcription_segment *s = detail::at(r->segments, r->segment_size, i);
            TranscriptionSegment segment;
            segment.start_ms = s->start_ms;
            segment.end_ms = s->end_ms;
            segment.text = detail::str(s->text);
            segment.language = detail::opt(s->language);
            segment.speaker = detail::opt(detail::field(s, &sharplight_transcription_segment::speaker));
            out.segments.push_back(std::move(segment));
        }
        return out;
    }

    /// Transcribes a whole recording.
    Transcription transcribe(const Audio &audio, const TranscriptionOptions &options = {}) const {
        return transcribe(detail::data_or_null(audio.samples), audio.frames(), audio.sample_rate, audio.channels, options);
    }

    /// Embeds texts on a text embedding model (task "text-embedding"), one embedding per text.
    Embeddings embed(const std::vector<std::string> &texts, const EmbeddingOptions &options = {}) const {
        std::vector<const char *> items = detail::args(texts, "text");
        sharplight_embedding_options raw = SHARPLIGHT_EMBEDDING_OPTIONS_INIT;
        raw.flags = (options.query ? SHARPLIGHT_EMBED_QUERY : 0u) | (options.document ? SHARPLIGHT_EMBED_DOCUMENT : 0u) |
                    (options.no_truncate ? SHARPLIGHT_EMBED_NO_TRUNCATE : 0u);
        raw.prompt = detail::arg(options.prompt, "prompt");
        raw.cancellation = detail::handle(options.cancellation);
        raw.dimensions = options.dimensions;
        sharplight_embedding_result *r = nullptr;
        detail::check([&](char **e) {
            return sharplight_model_embed(state_->handle, detail::data_or_null(items), items.size(), &raw, &r, e);
        });
        detail::Owned<sharplight_embedding_result> owned(r);
        Embeddings out;
        out.dimensions = r->dimensions;
        out.values = detail::copy(r->embeddings, r->count * r->dimensions);
        out.token_counts = detail::copy(r->token_counts, r->count);
        out.total_tokens = r->total_tokens;
        out.total_ms = r->total_ms;
        return out;
    }

    /// Scores how relevant each document is to `query` on a reranking model (task "text-reranking").
    Rerank rerank(const std::string &query, const std::vector<std::string> &documents, const RerankOptions &options = {}) const {
        std::vector<const char *> items = detail::args(documents, "document");
        const char *q = detail::arg(query, "query");
        sharplight_rerank_options raw = SHARPLIGHT_RERANK_OPTIONS_INIT;
        raw.flags = options.no_truncate ? SHARPLIGHT_RERANK_NO_TRUNCATE : 0u;
        raw.instruction = detail::arg(options.instruction, "instruction");
        raw.cancellation = detail::handle(options.cancellation);
        sharplight_rerank_result *r = nullptr;
        detail::check([&](char **e) {
            return sharplight_model_rerank(state_->handle, q, detail::data_or_null(items), items.size(), &raw, &r, e);
        });
        detail::Owned<sharplight_rerank_result> owned(r);
        Rerank out;
        out.scores = detail::copy(r->scores, r->count);
        out.logits = detail::copy(r->logits, r->count);
        out.token_counts = detail::copy(r->token_counts, r->count);
        out.total_tokens = r->total_tokens;
        out.total_ms = r->total_ms;
        return out;
    }

    /// Classifies texts on a text classification model (task "text-classification"). `pairs` (empty or one per text) makes text i and
    /// pairs[i] one input (sentence-pair models: NLI, paraphrase).
    Classifications classify_text(const std::vector<std::string> &texts, const std::vector<std::string> &pairs = {},
                                  const ClassificationOptions &options = {}) const {
        if (!pairs.empty() && pairs.size() != texts.size()) {
            throw Error(Status::invalid_argument, "classify_text needs one pair per text, or none");
        }
        std::vector<const char *> items = detail::args(texts, "text");
        std::vector<const char *> second = detail::args(pairs, "text pair");
        sharplight_classification_options raw = SHARPLIGHT_CLASSIFICATION_OPTIONS_INIT;
        raw.flags = options.no_truncate ? SHARPLIGHT_CLASSIFY_NO_TRUNCATE : 0u;
        raw.cancellation = detail::handle(options.cancellation);
        raw.top_k = options.top_k;
        sharplight_classification_result *r = nullptr;
        detail::check([&](char **e) {
            return sharplight_model_classify_text(state_->handle, detail::data_or_null(items), detail::data_or_null(second), items.size(),
                                                  &raw, &r, e);
        });
        detail::Owned<sharplight_classification_result> owned(r);
        Classifications out;
        out.total_ms = r->total_ms;
        for (size_t i = 0; r->texts != nullptr && i < r->text_count; ++i) {
            const sharplight_text_classification *t = sharplight_classification_at(r, i);
            TextClassification text;
            text.token_count = t->token_count;
            for (size_t j = 0; t->labels != nullptr && j < t->label_count; ++j) {
                const sharplight_label_score *l = sharplight_label_at(t, j);
                text.labels.push_back({l->index, l->score, l->logit, detail::str(l->label)});
            }
            out.texts.push_back(std::move(text));
        }
        return out;
    }

    /// Speaks `text` on a speech synthesis model (task "speech-synthesis"); `on_audio` (may be empty) receives the pieces as they come.
    Speech synthesize_speech(const std::string &text, const SpeechOptions &options = {}, const AudioCallback &on_audio = {}) const {
        const char *t = detail::arg(text, "text");
        detail::StreamSink sink;
        sink.on_audio = &on_audio;
        sharplight_speech_options raw = SHARPLIGHT_SPEECH_OPTIONS_INIT;
        raw.flags = options.seed ? SHARPLIGHT_SPEECH_SEED : 0u;
        raw.voice = detail::arg(options.voice, "voice");
        raw.language = detail::arg(options.language, "language");
        raw.instructions = detail::arg(options.instructions, "instructions");
        raw.cancellation = detail::handle(options.cancellation);
        if (on_audio) {
            raw.on_audio = detail::audio_trampoline;
            raw.user_data = &sink;
        }
        if (options.voice_reference) {
            raw.voice_samples = detail::data_or_null(options.voice_reference->samples);
            raw.voice_frames = options.voice_reference->frames();
            raw.voice_sample_rate = options.voice_reference->sample_rate;
            raw.voice_channels = options.voice_reference->channels;
        }
        raw.voice_text = detail::arg(options.voice_text, "voice text");
        raw.seed = options.seed.value_or(0);
        raw.speed = options.speed;
        sharplight_speech_result *r = nullptr;
        detail::check_guarded(sink.guard, [&](char **e) { return sharplight_model_synthesize_speech(state_->handle, t, &raw, &r, e); });
        detail::Owned<sharplight_speech_result> owned(r);
        Speech out;
        out.audio.channels = r->channels;
        out.audio.sample_rate = detail::field(r, &sharplight_speech_result::sample_rate);
        out.audio.samples = detail::copy(r->samples, r->frames * r->channels);
        out.voice = detail::opt(r->voice);
        out.duration_ms = r->duration_ms;
        out.total_ms = r->total_ms;
        return out;
    }

    // ---- text tasks (text_tasks.hpp) ----
    // ---- end text tasks ----

    // ---- time series (time_series.hpp) ----
    // ---- end time series ----

    // ---- audio tasks (audio_tasks.hpp) ----
    // ---- end audio tasks ----

    // ---- vision (vision.hpp) ----
    // ---- end vision ----

    // ---- generation (generation.hpp) ----
    // ---- end generation ----

    // ---- sessions (sessions.hpp) ----
    // ---- end sessions ----

    /// The engine the model belongs to.
    Engine engine() const {
        Engine out(state_->engine);
        return out;
    }

    /// The C handle, for calls of the C API. Valid while this model lives.
    sharplight_model *handle() const noexcept { return state_->handle; }

private:
    friend class Engine;

    explicit Model(std::shared_ptr<detail::ModelState> state) : state_(std::move(state)) {}

    ChatResult run_chat(const ChatRequest &request, const TextCallback *on_text, const AudioCallback *on_audio, bool warm_up) const {
        detail::ChatCall call(request);
        detail::StreamSink sink;
        sink.on_text = on_text;
        sink.on_audio = on_audio;
        sharplight_chat_request &raw = call.raw();
        if (on_text != nullptr || on_audio != nullptr) {
            raw.user_data = &sink;
            raw.on_text = on_text != nullptr ? detail::text_trampoline : nullptr;
            raw.on_audio = on_audio != nullptr ? detail::audio_trampoline : nullptr;
        }
        sharplight_chat_result *r = nullptr;
        detail::check_guarded(sink.guard, [&](char **e) {
            return warm_up ? sharplight_model_warm_up(state_->handle, &raw, &r, e) : sharplight_model_chat(state_->handle, &raw, &r, e);
        });
        detail::Owned<sharplight_chat_result> owned(r);
        return detail::chat_result(r);
    }

    std::shared_ptr<detail::ModelState> state_;
};

inline Model Engine::create_model(const ModelOptions &options) const {
    sharplight_model_options raw = detail::model_options(options);
    auto state = std::make_shared<detail::ModelState>();
    state->engine = state_;
    detail::check([&](char **e) { return sharplight_model_create(state_->handle, &raw, &state->handle, e); });
    return Model(std::move(state));
}

inline Model Engine::load_model(const ModelOptions &options, const LoadOptions &load) const {
    Model model = create_model(options);
    model.load(load);
    return model;
}

} // namespace sharplight
