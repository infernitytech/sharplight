// Sharplight C++ bindings: audio tasks (docs/c-api.md, "Audio tasks"): voice activity, audio embeddings and zero-shot audio
// classification (CLAP), source separation, neural audio codecs, music and audio generation. Audio in is an Audio (interleaved float
// samples at any rate); the samples and codes of the results are written straight into their vectors (an internal output allocator).
#pragma once

#include "tasks.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sharplight {

/// Progress of a long audio request (sharplight_audio_progress): separation, music and audio generation.
struct AudioProgress {
    /// Units done: denoising steps, generated code frames, separated segments (0 when the task reports only a fraction).
    uint64_t step = 0;
    /// Units of the request; 0 = unknown.
    uint64_t total_steps = 0;
    /// 0..1.
    double fraction = 0;
    /// Since the call started.
    double elapsed_ms = 0;
};

/// Receives the progress of an audio request. Runs on the calling thread, one call at a time.
using AudioProgressCallback = std::function<void(const AudioProgress &)>;

/// Audio a task produced (sharplight_audio_result): decoding, music and audio generation.
struct GeneratedAudio {
    Audio audio;
    /// Generation: the seed the noise or sampling was drawn from (the requested one, or the one picked); else 0.
    uint64_t seed = 0;
    double duration_ms = 0;
    double total_ms = 0;
};

// ---- Voice activity ------------------------------------------------------------------------------------------------------------------

/// Options of Model::detect_voice (sharplight_vad_options); 0 / nullopt = the default.
struct VoiceActivityOptions {
    /// A frame is speech at this probability or more, 0..1; 0 = 0.5.
    float threshold = 0;
    /// Inside speech, a frame below this is silence; 0 = max(threshold - 0.15, 0.01).
    float negative_threshold = 0;
    /// Shorter segments are dropped; 0 = 250.
    uint32_t min_speech_ms = 0;
    /// Longer segments are split (at a silence when there is one); 0 = unlimited.
    uint32_t max_speech_ms = 0;
    /// Silence this long ends a segment; 0 = 100.
    uint32_t min_silence_ms = 0;
    /// Every segment grows by this on both sides; nullopt = 30, 0 = no padding.
    std::optional<uint32_t> speech_pad_ms;
    /// Split an overlong segment at its last silence instead of its longest one.
    bool split_at_last = false;
    std::optional<Cancellation> cancellation;
};

/// One stretch of speech (sharplight_voice_segment).
struct VoiceSegment {
    double start_ms = 0;
    double end_ms = 0;
    /// The first frame of the segment, in frames of the input audio.
    uint64_t start_frame = 0;
    /// The frame after its last one.
    uint64_t end_frame = 0;
    /// The mean speech probability of the segment's frames.
    float probability = 0;
};

/// The result of Model::detect_voice (sharplight_vad_result).
struct VoiceActivity {
    /// In time order.
    std::vector<VoiceSegment> segments;
    /// The speech probability of every model frame; frame i covers [i * frame_ms, (i + 1) * frame_ms).
    std::vector<float> probabilities;
    double frame_ms = 0;
    /// Length of the input audio.
    double duration_ms = 0;
    double total_ms = 0;
};

// ---- Audio embeddings and classification ---------------------------------------------------------------------------------------------

/// What a model of fixed-length clips (CLAP: 10 s) does with longer audio (SHARPLIGHT_LONG_AUDIO_*).
enum class LongAudio : int32_t {
    /// Only the first clip.
    first = SHARPLIGHT_LONG_AUDIO_FIRST,
    /// Every clip, the embeddings averaged.
    average = SHARPLIGHT_LONG_AUDIO_AVERAGE,
    /// The whole recording through the model's feature fusion (fused CLAP models; others: the first clip).
    fusion = SHARPLIGHT_LONG_AUDIO_FUSION
};

/// Options of Model::embed_audio and Model::embed_audio_text (sharplight_audio_embedding_options).
struct AudioEmbeddingOptions {
    /// Audio only.
    LongAudio long_audio = LongAudio::first;
    /// Keep the embeddings' length (they are scaled to unit length by default).
    bool no_normalize = false;
    std::optional<Cancellation> cancellation;
};

/// Options of Model::classify_audio (sharplight_audio_classification_options).
struct AudioClassificationOptions {
    /// The best k labels; 0 = every label.
    int32_t top_k = 0;
    LongAudio long_audio = LongAudio::first;
    std::optional<Cancellation> cancellation;
};

/// The result of Model::classify_audio (sharplight_audio_classification_result).
struct AudioClassification {
    /// Best first; `index` is the label's position in the call's labels, `logit` the scaled similarity, `score` the softmax over the
    /// labels.
    std::vector<LabelScore> labels;
    double total_ms = 0;

    /// The best label, or nullptr when there is none.
    const std::string *label() const noexcept { return labels.empty() ? nullptr : &labels.front().label; }
};

/// Options of Model::identify_language (sharplight_language_id_options).
struct LanguageIdOptions {
    /// The languages the answer may be (ISO 639 codes, BCP-47 locales such as "en-US" or English names), reported in this spelling with
    /// the probabilities renormalized over them; unknown ones are left out. Empty = every language of the model.
    std::vector<std::string> candidates;
    /// The best k languages; 0 = every language.
    int32_t top_k = 0;
    std::optional<Cancellation> cancellation;
};

/// The result of Model::identify_language (a sharplight_audio_classification_result).
struct LanguageIdentification {
    /// Best first: `label` the language (an ISO 639 code such as "en", or the candidate's spelling), `score` its probability, `index` its
    /// position in the model's languages (TaskInfo::languages), `logit` the model's raw output.
    std::vector<LabelScore> languages;
    double total_ms = 0;

    /// The most likely language, or nullptr when there is none.
    const std::string *language() const noexcept { return languages.empty() ? nullptr : &languages.front().label; }
};

// ---- Separation ----------------------------------------------------------------------------------------------------------------------

/// Options of Model::separate_audio (sharplight_separation_options).
struct SeparationOptions {
    /// The fraction of a segment shared with the next, 0..<1 (cross-faded); nullopt = 0.25.
    std::optional<float> overlap;
    std::optional<Cancellation> cancellation;
};

/// One separated stem (sharplight_audio_stem).
struct Stem {
    /// "drums", "bass", "other", "vocals", ...
    std::string name;
    /// As long as the mixture, at the model's rate and channels.
    Audio audio;
};

/// The result of Model::separate_audio (sharplight_separation_result).
struct Separation {
    /// In the model's order.
    std::vector<Stem> stems;
    double total_ms = 0;

    /// The stem called `name`, or nullptr.
    const Stem *stem(const std::string &name) const noexcept {
        for (const Stem &s : stems) {
            if (s.name == name) {
                return &s;
            }
        }
        return nullptr;
    }
};

// ---- Codecs --------------------------------------------------------------------------------------------------------------------------

/// Options of Model::encode_audio / Model::decode_audio (sharplight_audio_codec_options).
struct AudioCodecOptions {
    /// Encode: how many codebooks to keep (the bit rate), clamped to the codec's; 0 = the codec's default. Decode: ignored.
    int32_t codebooks = 0;
    std::optional<Cancellation> cancellation;
};

/// Discrete codes of a codec: one code per codebook per frame (sharplight_audio_codes). Model::encode_audio returns them;
/// Model::decode_audio takes them back (it reads only `codebooks`, `frames`, `codes` and `scales`).
struct AudioCodes {
    /// Residual quantizer stages in `codes`.
    uint32_t codebooks = 0;
    size_t frames = 0;
    /// codebooks * frames, codebook-major: codes[codebook * frames + frame].
    std::vector<int32_t> codes;
    /// Normalizing codecs (EnCodec 48 kHz): one scale per chunk of the audio; else empty.
    std::vector<float> scales;
    /// Frames per second.
    double frame_rate = 0;
    /// Of the audio the codec takes and returns.
    uint32_t sample_rate = 0;
    uint32_t channels = 0;
    /// Codebooks the codec has.
    uint32_t codebook_count = 0;
    /// Entries per codebook.
    uint32_t codebook_size = 0;
    double total_ms = 0;

    /// The codes of `codebook` (one per frame), borrowed from `codes`; nullptr when out of range.
    const int32_t *codebook_data(size_t codebook) const noexcept {
        return codebook < codebooks && codes.size() >= (codebook + 1) * frames ? codes.data() + codebook * frames : nullptr;
    }
};

// ---- Music and audio generation ------------------------------------------------------------------------------------------------------

/// Options of Model::generate_music (sharplight_music_options); 0 / nullopt = the model's default.
struct MusicOptions {
    /// A reference melody (melody models; the first 30 s are read).
    std::optional<Audio> melody;
    /// Reproducible sampling.
    std::optional<uint64_t> seed;
    /// Greedy decoding (deterministic) instead of sampling.
    bool greedy = false;
    /// 0 = 10 s (or the model's longest when shorter); more than the model's longest is an error.
    uint32_t duration_ms = 0;
    /// Classifier-free guidance (1 = off).
    float guidance_scale = 0;
    float temperature = 0;
    /// -1 = every code.
    int32_t top_k = 0;
    /// 1 = every code.
    float top_p = 0;
    std::optional<Cancellation> cancellation;
};

/// Options of Model::generate_audio (sharplight_audio_generation_options); 0 / nullopt = the model's default.
struct AudioGenerationOptions {
    /// What the audio should not sound like (models that take one).
    std::optional<std::string> negative_prompt;
    /// Song lyrics with the model's section tags ("[verse]"), models that sing; nullopt = instrumental.
    std::optional<std::string> lyrics;
    /// Language of the lyrics ("en").
    std::optional<std::string> language;
    /// Reproducible noise.
    std::optional<uint64_t> seed;
    /// 0 = 10 s (or the model's longest when shorter); more than the model's longest is an error.
    uint32_t duration_ms = 0;
    /// Denoising steps.
    int32_t steps = 0;
    /// Classifier-free guidance (1 = off).
    float guidance_scale = 0;
    /// Timestep schedule shift (models that take one).
    float shift = 0;
    std::optional<Cancellation> cancellation;
};

namespace detail {

/// The callbacks of one audio request; they share the C call's user_data.
struct AudioTaskSink {
    const AudioProgressCallback *on_progress = nullptr;
    const AudioCallback *on_audio = nullptr;
    CallbackGuard guard;
};

inline void SHARPLIGHT_CALL audio_progress_trampoline(void *user_data, const sharplight_audio_progress *progress) {
    auto *sink = static_cast<AudioTaskSink *>(user_data);
    sink->guard.run([&] {
        AudioProgress report;
        report.step = field(progress, &sharplight_audio_progress::step);
        report.total_steps = field(progress, &sharplight_audio_progress::total_steps);
        report.fraction = field(progress, &sharplight_audio_progress::fraction);
        report.elapsed_ms = field(progress, &sharplight_audio_progress::elapsed_ms);
        (*sink->on_progress)(report);
    });
}

inline void SHARPLIGHT_CALL audio_task_chunk_trampoline(void *user_data, const sharplight_audio_chunk *chunk) {
    auto *sink = static_cast<AudioTaskSink *>(user_data);
    sink->guard.run([&] { (*sink->on_audio)(audio_chunk(chunk)); });
}

/// The audio of a sharplight_audio_result, its samples moved out of `buffers`.
inline GeneratedAudio audio_result(const sharplight_audio_result *r, Buffers &buffers) {
    GeneratedAudio out;
    uint32_t channels = r->channels;
    out.audio.channels = channels;
    out.audio.sample_rate = field(r, &sharplight_audio_result::sample_rate);
    out.audio.samples = buffers.take(field(r, &sharplight_audio_result::samples), r->frames * channels);
    out.seed = field(r, &sharplight_audio_result::seed);
    out.duration_ms = r->duration_ms;
    out.total_ms = r->total_ms;
    return out;
}

inline VoiceActivity detect_voice(sharplight_model *model, const Audio &audio, const VoiceActivityOptions &options) {
    sharplight_vad_options raw = SHARPLIGHT_VAD_OPTIONS_INIT;
    raw.flags = detail::flag(options.speech_pad_ms && *options.speech_pad_ms == 0, SHARPLIGHT_VAD_NO_PAD) |
                detail::flag(options.split_at_last, SHARPLIGHT_VAD_SPLIT_AT_LAST);
    raw.cancellation = handle(options.cancellation);
    raw.threshold = options.threshold;
    raw.negative_threshold = options.negative_threshold;
    raw.min_speech_ms = options.min_speech_ms;
    raw.max_speech_ms = options.max_speech_ms;
    raw.min_silence_ms = options.min_silence_ms;
    raw.speech_pad_ms = options.speech_pad_ms.value_or(0);
    sharplight_vad_result *r = nullptr;
    check([&](char **e) {
        return sharplight_model_detect_voice(model, data_or_null(audio.samples), audio.frames(), audio.sample_rate, audio.channels, &raw, &r,
                                             e);
    });
    Owned<sharplight_vad_result> owned(r);
    VoiceActivity out;
    const sharplight_voice_segment *segments = field(r, &sharplight_vad_result::segments);
    uint32_t stride = field(r, &sharplight_vad_result::segment_size);
    size_t count = segments != nullptr ? field(r, &sharplight_vad_result::segment_count) : 0;
    for (size_t i = 0; i < count; ++i) {
        const sharplight_voice_segment *s = at(segments, stride, i);
        VoiceSegment segment;
        segment.start_ms = field(s, &sharplight_voice_segment::start_ms);
        segment.end_ms = field(s, &sharplight_voice_segment::end_ms);
        segment.start_frame = field(s, &sharplight_voice_segment::start_frame);
        segment.end_frame = field(s, &sharplight_voice_segment::end_frame);
        segment.probability = field(s, &sharplight_voice_segment::probability);
        out.segments.push_back(segment);
    }
    out.probabilities = copy(field(r, &sharplight_vad_result::probabilities), field(r, &sharplight_vad_result::probability_count));
    out.frame_ms = field(r, &sharplight_vad_result::frame_ms);
    out.duration_ms = field(r, &sharplight_vad_result::duration_ms);
    out.total_ms = field(r, &sharplight_vad_result::total_ms);
    return out;
}

inline sharplight_audio_embedding_options audio_embedding_options(const AudioEmbeddingOptions &options,
                                                                   const sharplight_output_allocator *output) {
    sharplight_audio_embedding_options raw = SHARPLIGHT_AUDIO_EMBEDDING_OPTIONS_INIT;
    raw.flags = detail::flag(options.no_normalize, SHARPLIGHT_AUDIO_EMBED_NO_NORMALIZE);
    raw.cancellation = handle(options.cancellation);
    raw.long_audio = static_cast<int32_t>(options.long_audio);
    raw.output = output;
    return raw;
}

/// The embeddings of a result; the values move out of `buffers`, or (`into`) settle in the caller's Output and stay out of the result.
inline Embeddings audio_embeddings(const sharplight_embedding_result *r, Buffers &buffers, Output *into) {
    Embeddings out;
    out.count = r->count;
    out.dimensions = r->dimensions;
    size_t values = r->count * r->dimensions;
    if (into != nullptr) {
        into->settle(r->embeddings, values);
    } else {
        out.values = buffers.take(r->embeddings, values);
    }
    out.token_counts = copy(r->token_counts, r->count);
    out.total_tokens = r->total_tokens;
    out.total_ms = r->total_ms;
    return out;
}

inline Embeddings embed_audio(sharplight_model *model, const Audio &audio, const AudioEmbeddingOptions &options, Output *into = nullptr) {
    Buffers buffers;
    sharplight_output_allocator allocator = into != nullptr ? into->begin() : buffers.raw();
    sharplight_audio_embedding_options raw = audio_embedding_options(options, &allocator);
    sharplight_embedding_result *r = nullptr;
    auto call = [&](char **e) {
        return sharplight_model_embed_audio(model, data_or_null(audio.samples), audio.frames(), audio.sample_rate, audio.channels, &raw, &r,
                                            e);
    };
    if (into != nullptr) {
        into->check(call);
    } else {
        check(call);
    }
    Owned<sharplight_embedding_result> owned(r);
    return audio_embeddings(r, buffers, into);
}

inline Embeddings embed_audio_text(sharplight_model *model, const std::vector<std::string> &texts, const AudioEmbeddingOptions &options) {
    std::vector<const char *> items = args(texts, "text");
    Buffers buffers;
    sharplight_output_allocator allocator = buffers.raw();
    sharplight_audio_embedding_options raw = audio_embedding_options(options, &allocator);
    sharplight_embedding_result *r = nullptr;
    check([&](char **e) { return sharplight_model_embed_audio_text(model, data_or_null(items), items.size(), &raw, &r, e); });
    Owned<sharplight_embedding_result> owned(r);
    return audio_embeddings(r, buffers, nullptr);
}

inline std::vector<LabelScore> audio_labels(const sharplight_audio_classification_result *r) {
    std::vector<LabelScore> out;
    const sharplight_label_score *scores = field(r, &sharplight_audio_classification_result::labels);
    uint32_t stride = field(r, &sharplight_audio_classification_result::label_size);
    size_t count = scores != nullptr ? field(r, &sharplight_audio_classification_result::label_count) : 0;
    for (size_t i = 0; i < count; ++i) {
        const sharplight_label_score *l = at(scores, stride, i);
        out.push_back({field(l, &sharplight_label_score::index), field(l, &sharplight_label_score::score),
                       field(l, &sharplight_label_score::logit), str(field(l, &sharplight_label_score::label))});
    }
    return out;
}

inline AudioClassification classify_audio(sharplight_model *model, const Audio &audio, const std::vector<std::string> &labels,
                                          const AudioClassificationOptions &options) {
    std::vector<const char *> items = args(labels, "label");
    sharplight_audio_classification_options raw = SHARPLIGHT_AUDIO_CLASSIFICATION_OPTIONS_INIT;
    raw.cancellation = handle(options.cancellation);
    raw.top_k = options.top_k;
    raw.long_audio = static_cast<int32_t>(options.long_audio);
    sharplight_audio_classification_result *r = nullptr;
    check([&](char **e) {
        return sharplight_model_classify_audio(model, data_or_null(audio.samples), audio.frames(), audio.sample_rate, audio.channels,
                                               data_or_null(items), items.size(), &raw, &r, e);
    });
    Owned<sharplight_audio_classification_result> owned(r);
    AudioClassification out;
    out.labels = audio_labels(r);
    out.total_ms = field(r, &sharplight_audio_classification_result::total_ms);
    return out;
}

inline LanguageIdentification identify_language(sharplight_model *model, const Audio &audio, const LanguageIdOptions &options) {
    std::vector<const char *> items = args(options.candidates, "candidate");
    sharplight_language_id_options raw = SHARPLIGHT_LANGUAGE_ID_OPTIONS_INIT;
    raw.cancellation = handle(options.cancellation);
    raw.candidates = data_or_null(items);
    raw.candidate_count = items.size();
    raw.top_k = options.top_k;
    sharplight_audio_classification_result *r = nullptr;
    check([&](char **e) {
        return sharplight_model_identify_language(model, data_or_null(audio.samples), audio.frames(), audio.sample_rate, audio.channels,
                                                  &raw, &r, e);
    });
    Owned<sharplight_audio_classification_result> owned(r);
    LanguageIdentification out;
    out.languages = audio_labels(r);
    out.total_ms = field(r, &sharplight_audio_classification_result::total_ms);
    return out;
}

inline Separation separate_audio(sharplight_model *model, const Audio &audio, const SeparationOptions &options,
                                 const AudioProgressCallback &on_progress) {
    Buffers buffers;
    sharplight_output_allocator allocator = buffers.raw();
    AudioTaskSink sink;
    sink.on_progress = &on_progress;
    sharplight_separation_options raw = SHARPLIGHT_SEPARATION_OPTIONS_INIT;
    raw.flags = detail::flag(options.overlap.has_value(), SHARPLIGHT_SEPARATION_OVERLAP);
    raw.cancellation = handle(options.cancellation);
    if (on_progress) {
        raw.on_progress = audio_progress_trampoline;
        raw.user_data = &sink;
    }
    raw.overlap = options.overlap.value_or(0.0f);
    raw.output = &allocator;
    sharplight_separation_result *r = nullptr;
    check_guarded(sink.guard, [&](char **e) {
        return sharplight_model_separate_audio(model, data_or_null(audio.samples), audio.frames(), audio.sample_rate, audio.channels, &raw,
                                               &r, e);
    });
    Owned<sharplight_separation_result> owned(r);
    Separation out;
    const sharplight_audio_stem *stems = field(r, &sharplight_separation_result::stems);
    uint32_t stride = field(r, &sharplight_separation_result::stem_size);
    size_t count = stems != nullptr ? field(r, &sharplight_separation_result::stem_count) : 0;
    for (size_t i = 0; i < count; ++i) {
        const sharplight_audio_stem *s = at(stems, stride, i);
        Stem stem;
        stem.name = str(field(s, &sharplight_audio_stem::name));
        stem.audio.channels = field(s, &sharplight_audio_stem::channels);
        stem.audio.sample_rate = field(s, &sharplight_audio_stem::sample_rate);
        stem.audio.samples = buffers.take(field(s, &sharplight_audio_stem::samples), field(s, &sharplight_audio_stem::frames) * stem.audio.channels);
        out.stems.push_back(std::move(stem));
    }
    out.total_ms = field(r, &sharplight_separation_result::total_ms);
    return out;
}

inline sharplight_audio_codec_options audio_codec_options(const AudioCodecOptions &options, const sharplight_output_allocator *output) {
    sharplight_audio_codec_options raw = SHARPLIGHT_AUDIO_CODEC_OPTIONS_INIT;
    raw.cancellation = handle(options.cancellation);
    raw.codebooks = options.codebooks;
    raw.output = output;
    return raw;
}

inline AudioCodes encode_audio(sharplight_model *model, const Audio &audio, const AudioCodecOptions &options) {
    Buffers buffers;
    sharplight_output_allocator allocator = buffers.raw();
    sharplight_audio_codec_options raw = audio_codec_options(options, &allocator);
    sharplight_audio_codes *r = nullptr;
    check([&](char **e) {
        return sharplight_model_encode_audio(model, data_or_null(audio.samples), audio.frames(), audio.sample_rate, audio.channels, &raw, &r,
                                             e);
    });
    Owned<sharplight_audio_codes> owned(r);
    AudioCodes out;
    out.codebooks = r->codebooks;
    out.frames = r->frames;
    out.codes = buffers.take(r->codes, static_cast<size_t>(r->codebooks) * r->frames);
    out.scales = buffers.take(r->scales, r->scale_count);
    out.frame_rate = field(r, &sharplight_audio_codes::frame_rate);
    out.sample_rate = field(r, &sharplight_audio_codes::sample_rate);
    out.channels = field(r, &sharplight_audio_codes::channels);
    out.codebook_count = field(r, &sharplight_audio_codes::codebook_count);
    out.codebook_size = field(r, &sharplight_audio_codes::codebook_size);
    out.total_ms = field(r, &sharplight_audio_codes::total_ms);
    return out;
}

inline GeneratedAudio decode_audio(sharplight_model *model, const AudioCodes &codes, const AudioCodecOptions &options) {
    size_t needed = static_cast<size_t>(codes.codebooks) * codes.frames;
    if (codes.codes.size() < needed) {
        throw Error(Status::invalid_argument, std::to_string(codes.codebooks) + " codebooks of " + std::to_string(codes.frames) +
                                                  " frames need " + std::to_string(needed) + " codes, got " +
                                                  std::to_string(codes.codes.size()));
    }
    sharplight_audio_codes raw_codes{};
    raw_codes.struct_size = static_cast<uint32_t>(sizeof(sharplight_audio_codes));
    raw_codes.codebooks = codes.codebooks;
    raw_codes.frames = codes.frames;
    raw_codes.codes = data_or_null(codes.codes);
    raw_codes.scale_count = codes.scales.size();
    raw_codes.scales = data_or_null(codes.scales);
    Buffers buffers;
    sharplight_output_allocator allocator = buffers.raw();
    AudioCodecOptions decode_options;
    decode_options.cancellation = options.cancellation;
    sharplight_audio_codec_options raw = audio_codec_options(decode_options, &allocator);
    sharplight_audio_result *r = nullptr;
    check([&](char **e) { return sharplight_model_decode_audio(model, &raw_codes, &raw, &r, e); });
    Owned<sharplight_audio_result> owned(r);
    return audio_result(r, buffers);
}

inline GeneratedAudio generate_music(sharplight_model *model, const std::string &prompt, const MusicOptions &options,
                                     const AudioProgressCallback &on_progress, const AudioCallback &on_audio) {
    const char *text = arg(prompt, "prompt");
    Buffers buffers;
    sharplight_output_allocator allocator = buffers.raw();
    AudioTaskSink sink;
    sink.on_progress = &on_progress;
    sink.on_audio = &on_audio;
    sharplight_music_options raw = SHARPLIGHT_MUSIC_OPTIONS_INIT;
    raw.flags = detail::flag(options.seed.has_value(), SHARPLIGHT_MUSIC_SEED) | detail::flag(options.greedy, SHARPLIGHT_MUSIC_GREEDY);
    raw.cancellation = handle(options.cancellation);
    if (on_progress) {
        raw.on_progress = audio_progress_trampoline;
    }
    if (on_audio) {
        raw.on_audio = audio_task_chunk_trampoline;
    }
    raw.user_data = &sink;
    if (options.melody) {
        raw.melody_samples = data_or_null(options.melody->samples);
        raw.melody_frames = options.melody->frames();
        raw.melody_sample_rate = options.melody->sample_rate;
        raw.melody_channels = options.melody->channels;
    }
    raw.seed = options.seed.value_or(0);
    raw.duration_ms = options.duration_ms;
    raw.guidance_scale = options.guidance_scale;
    raw.temperature = options.temperature;
    raw.top_k = options.top_k;
    raw.top_p = options.top_p;
    raw.output = &allocator;
    sharplight_audio_result *r = nullptr;
    check_guarded(sink.guard, [&](char **e) { return sharplight_model_generate_music(model, text, &raw, &r, e); });
    Owned<sharplight_audio_result> owned(r);
    return audio_result(r, buffers);
}

inline GeneratedAudio generate_audio(sharplight_model *model, const std::string &prompt, const AudioGenerationOptions &options,
                                     const AudioProgressCallback &on_progress) {
    const char *text = arg(prompt, "prompt");
    Buffers buffers;
    sharplight_output_allocator allocator = buffers.raw();
    AudioTaskSink sink;
    sink.on_progress = &on_progress;
    sharplight_audio_generation_options raw = SHARPLIGHT_AUDIO_GENERATION_OPTIONS_INIT;
    raw.flags = detail::flag(options.seed.has_value(), SHARPLIGHT_AUDIO_GENERATION_SEED);
    raw.cancellation = handle(options.cancellation);
    if (on_progress) {
        raw.on_progress = audio_progress_trampoline;
        raw.user_data = &sink;
    }
    raw.negative_prompt = arg(options.negative_prompt, "negative prompt");
    raw.lyrics = arg(options.lyrics, "lyrics");
    raw.language = arg(options.language, "language");
    raw.seed = options.seed.value_or(0);
    raw.duration_ms = options.duration_ms;
    raw.steps = options.steps;
    raw.guidance_scale = options.guidance_scale;
    raw.shift = options.shift;
    raw.output = &allocator;
    sharplight_audio_result *r = nullptr;
    check_guarded(sink.guard, [&](char **e) { return sharplight_model_generate_audio(model, text, &raw, &r, e); });
    Owned<sharplight_audio_result> owned(r);
    return audio_result(r, buffers);
}

} // namespace detail

namespace detail {
struct VoiceActivityStreamAccess;
} // namespace detail

// ---- Voice activity stream -----------------------------------------------------------------------------------------------------------

/// The rates and frame length of a VoiceActivityStream (sharplight_vad_stream_info).
struct VoiceActivityStreamInfo {
    /// The rate of the mono audio the stream takes.
    uint32_t sample_rate = 0;
    /// The detector's own rate; frame_samples counts samples at this rate.
    uint32_t detector_sample_rate = 0;
    /// The detector's samples one probability covers.
    uint32_t frame_samples = 0;
    /// The duration one probability covers: probability i covers [i * frame_ms, (i + 1) * frame_ms) from the start.
    double frame_ms = 0;
};

/// A streaming voice activity analysis of one audio stream (sharplight_vad_stream, Model::create_voice_activity_stream): mono audio pushed
/// in pieces of any size as it arrives, the speech probabilities of the frames each piece completed coming back. The state carries over
/// from frame to frame, so the probabilities equal those of Model::detect_voice on the same audio, whatever the piece sizes. Move-only;
/// the destructor releases the stream. One stream must not be used from two threads at once; several streams of one model may. Unloading
/// the model invalidates it (Status::invalid_state from its calls; releasing it is still fine). Keeps the model alive.
class VoiceActivityStream {
public:
    VoiceActivityStream(VoiceActivityStream &&other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)), keep_alive_(std::move(other.keep_alive_)) {}

    VoiceActivityStream &operator=(VoiceActivityStream &&other) noexcept {
        if (this != &other) {
            release();
            handle_ = std::exchange(other.handle_, nullptr);
            keep_alive_ = std::move(other.keep_alive_);
        }
        return *this;
    }

    VoiceActivityStream(const VoiceActivityStream &) = delete;
    VoiceActivityStream &operator=(const VoiceActivityStream &) = delete;

    ~VoiceActivityStream() { release(); }

    /// The stream's rates and frame length.
    VoiceActivityStreamInfo info() const {
        sharplight_vad_stream_info raw{};
        raw.struct_size = sizeof(raw);
        detail::check([&](char **e) { return sharplight_vad_stream_get_info(live(), &raw, e); });
        VoiceActivityStreamInfo out;
        out.sample_rate = raw.sample_rate;
        out.detector_sample_rate = raw.detector_sample_rate;
        out.frame_samples = raw.frame_samples;
        out.frame_ms = raw.frame_ms;
        return out;
    }

    /// How many probabilities pushing `samples` more samples returns now.
    size_t frame_count(size_t samples) const {
        size_t count = 0;
        detail::check([&](char **e) { return sharplight_vad_stream_frame_count(live(), samples, &count, e); });
        return count;
    }

    /// Analyzes the next piece of audio (`count` mono samples at the stream's rate; any number, also 0): the probabilities of the frames
    /// it completed, in time order (the samples of an incomplete frame wait for the next call). After a failure call reset().
    std::vector<float> push(const float *samples, size_t count) {
        std::vector<float> out(frame_count(count));
        size_t written = 0;
        detail::check([&](char **e) {
            return sharplight_vad_stream_push(live(), count == 0 ? nullptr : samples, count, out.empty() ? nullptr : out.data(), out.size(),
                                              &written, e);
        });
        out.resize(written);
        return out;
    }

    std::vector<float> push(const std::vector<float> &samples) { return push(samples.data(), samples.size()); }

    /// Ends the audio: completes the last, partial frame with zeros (as detect_voice does at the end of a recording), returns its
    /// probability (none without a partial frame, up to 2 when resampling) and starts the stream over as reset() does.
    std::vector<float> flush() {
        std::vector<float> out(2);
        size_t written = 0;
        detail::check([&](char **e) { return sharplight_vad_stream_flush(live(), out.data(), out.size(), &written, e); });
        out.resize(written);
        return out;
    }

    /// Starts over: clears the detector's state, the context and the buffered samples (the next probability is frame 0 again).
    void reset() {
        detail::check([&](char **e) { return sharplight_vad_stream_reset(live(), e); });
    }

    /// The C handle, for calls of the C API; nullptr after a move. Valid while this object lives.
    sharplight_vad_stream *handle() const noexcept { return handle_; }

private:
    friend struct detail::VoiceActivityStreamAccess;

    VoiceActivityStream(sharplight_vad_stream *handle, std::shared_ptr<void> keep_alive) noexcept
        : handle_(handle), keep_alive_(std::move(keep_alive)) {}

    sharplight_vad_stream *live() const {
        if (handle_ == nullptr) {
            throw Error(Status::invalid_state, "the voice activity stream was moved from");
        }
        return handle_;
    }

    void release() noexcept {
        if (handle_ != nullptr && detail::may_release()) {
            sharplight_vad_stream_destroy(handle_, nullptr);
        }
        handle_ = nullptr;
        keep_alive_.reset();
    }

    sharplight_vad_stream *handle_ = nullptr;
    std::shared_ptr<void> keep_alive_; // the model, which must outlive the handle
};

namespace detail {

/// Internal: creates VoiceActivityStream objects.
struct VoiceActivityStreamAccess {
    static VoiceActivityStream create(sharplight_model *model, uint32_t sample_rate, std::shared_ptr<void> keep_alive) {
        sharplight_vad_stream *handle = nullptr;
        check([&](char **e) { return sharplight_vad_stream_create(model, sample_rate, &handle, e); });
        return VoiceActivityStream(handle, std::move(keep_alive));
    }
};

} // namespace detail

} // namespace sharplight
