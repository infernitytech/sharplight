// Sharplight C++ bindings: models (load, state, chat, tasks).
#pragma once

#include "tasks.hpp"
#include "text_tasks.hpp"
#include "time_series.hpp"
#include "audio_tasks.hpp"
#include "vision.hpp"
#include "generation.hpp"
#include "sessions.hpp"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sharplight {

class ChatStream;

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
/// when the last copy is gone. Every member may be called from any thread, concurrently: chat requests run on the model's slots (one
/// session each, one slot by default), the rest wait in order.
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

    /// Prefills the prompt prefix that requests starting with these messages share into an idle session's context, without an answer.
    ChatResult warm_up(const ChatRequest &prefix) const { return run_chat(prefix, nullptr, nullptr, true); }

    /// Transcribes a whole recording: `frames` frames of `channels` interleaved float samples at `sample_rate` Hz.
    Transcription transcribe(const float *samples, size_t frames, uint32_t sample_rate, uint32_t channels = 1,
                             const TranscriptionOptions &options = {}) const {
        sharplight_transcription_options raw = SHARPLIGHT_TRANSCRIPTION_OPTIONS_INIT;
        raw.flags = detail::flag(options.translate, SHARPLIGHT_TRANSCRIBE_TRANSLATE);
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
        return run_embed(texts, options, nullptr);
    }

    /// Embeds texts into `output` (Output::vector, Output::buffer, Output::with): the library writes the embedding values straight into
    /// it (size() * dimensions floats); the result's `values` stays empty.
    Embeddings embed_into(const std::vector<std::string> &texts, Output &output, const EmbeddingOptions &options = {}) const {
        return run_embed(texts, options, &output);
    }

    /// Scores how relevant each document is to `query` on a reranking model (task "text-reranking").
    Rerank rerank(const std::string &query, const std::vector<std::string> &documents, const RerankOptions &options = {}) const {
        std::vector<const char *> items = detail::args(documents, "document");
        const char *q = detail::arg(query, "query");
        sharplight_rerank_options raw = SHARPLIGHT_RERANK_OPTIONS_INIT;
        raw.flags = detail::flag(options.no_truncate, SHARPLIGHT_RERANK_NO_TRUNCATE);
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
        raw.flags = detail::flag(options.no_truncate, SHARPLIGHT_CLASSIFY_NO_TRUNCATE);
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
        return run_speech(text, options, on_audio, nullptr);
    }

    /// Speaks `text` into `output` (Output::vector, Output::buffer, Output::with): the library writes the samples straight into it
    /// (frames * channels floats); the result's audio.samples stays empty.
    Speech synthesize_speech_into(const std::string &text, Output &output, const SpeechOptions &options = {},
                                  const AudioCallback &on_audio = {}) const {
        return run_speech(text, options, on_audio, &output);
    }

    // ---- text tasks (text_tasks.hpp) ----

    /// Embeds texts as one vector per token on a late-interaction model (ColBERT; task "multi-vector-embedding"). Score a query against a
    /// document with MultiVectorEmbeddings::max_sim.
    MultiVectorEmbeddings embed_multi_vector(const std::vector<std::string> &texts, const MultiVectorOptions &options = {}) const {
        return detail::embed_multi_vector(state_->handle, texts, options, nullptr);
    }

    /// Embeds texts as one vector per token into `output` (see Output); the result's `values` stays empty (`offsets` index rows of the output).
    MultiVectorEmbeddings embed_multi_vector_into(const std::vector<std::string> &texts, Output &output,
                                                  const MultiVectorOptions &options = {}) const {
        return detail::embed_multi_vector(state_->handle, texts, options, &output);
    }

    /// Embeds texts as sparse vocabulary-weight vectors on a learned-sparse model (SPLADE; task "sparse-embedding"). Score with
    /// SparseVector::dot.
    SparseEmbeddings embed_sparse(const std::vector<std::string> &texts, const SparseEmbeddingOptions &options = {}) const {
        return detail::embed_sparse(state_->handle, texts, options);
    }

    /// Classifies texts into candidate `labels` of your choosing on an NLI model (task "zero-shot-classification"); every label per text,
    /// best first, LabelScore::index the label's position in `labels`.
    Classifications classify_zero_shot(const std::vector<std::string> &texts, const std::vector<std::string> &labels,
                                       const ZeroShotOptions &options = {}) const {
        return detail::classify_zero_shot(state_->handle, texts, labels, options);
    }

    /// Tags the tokens of texts on a token classification model (NER, POS; task "token-classification"); one TextEntities per text.
    std::vector<TextEntities> classify_tokens(const std::vector<std::string> &texts, const TokenClassificationOptions &options = {}) const {
        return detail::classify_tokens(state_->handle, texts, options);
    }

    /// Finds entities of the types in `labels` (e.g. "person", "company") in texts on an open-type entity model (GLiNER; task
    /// "entity-extraction"); one TextEntities per text.
    std::vector<TextEntities> extract_entities(const std::vector<std::string> &texts, const std::vector<std::string> &labels,
                                               const EntityOptions &options = {}) const {
        return detail::extract_entities(state_->handle, texts, labels, options);
    }

    /// Scores the options of one prompt in one forward pass on a decision model (task "span-scoring").
    SpanScores score_spans(const std::vector<Segment> &segments, const SpanScoringOptions &options = {}) const {
        return detail::score_spans(state_->handle, segments, options);
    }

    /// Answers typed questions about `state` on a decision model (task "span-scoring"), as the server's /v1/systemone does.
    Decisions decide(const std::string &state, const std::vector<Question> &questions, const DecisionOptions &options = {}) const {
        return detail::decide(state_->handle, state, questions, options);
    }
    // ---- end text tasks ----

    // ---- time series (time_series.hpp) ----

    /// Forecasts series (oldest value first, NaN = missing) on a time series model (Chronos, Chronos-Bolt, Chronos-2, TimesFM, Moirai; task
    /// "time-series"). The series are independent unless ForecastOptions::joint or covariates make them one multivariate forecast.
    Forecasts forecast(const std::vector<std::vector<float>> &series, const ForecastOptions &options = {}) const {
        return detail::forecast(state_->handle, series, options);
    }
    // ---- end time series ----

    // ---- audio tasks (audio_tasks.hpp) ----

    /// Finds the speech in a recording on a voice activity model (task "voice-activity": Silero VAD, ...).
    VoiceActivity detect_voice(const Audio &audio, const VoiceActivityOptions &options = {}) const {
        return detail::detect_voice(state_->handle, audio, options);
    }

    /// Starts a streaming voice activity analysis on a voice activity model (task "voice-activity"): mono audio at `sample_rate` Hz
    /// (1000..768000; 0 = the detector's own rate; other rates are resampled on the fly) pushed in pieces of any size. The stream keeps
    /// this model alive.
    VoiceActivityStream create_voice_activity_stream(uint32_t sample_rate = 0) const {
        return detail::VoiceActivityStreamAccess::create(state_->handle, sample_rate, std::shared_ptr<void>(state_));
    }

    /// Embeds a recording on an audio embedding model (task "audio-embedding": CLAP): one embedding, no tokens.
    Embeddings embed_audio(const Audio &audio, const AudioEmbeddingOptions &options = {}) const {
        return detail::embed_audio(state_->handle, audio, options);
    }

    /// Like embed_audio, with the values written into `output` (see Output); the result's `values` stays empty.
    Embeddings embed_audio_into(const Audio &audio, Output &output, const AudioEmbeddingOptions &options = {}) const {
        return detail::embed_audio(state_->handle, audio, options, &output);
    }

    /// Embeds captions ("the sound of a dog barking") into the audio embedding space of an audio embedding model, so they compare with
    /// embed_audio's vectors by dot product.
    Embeddings embed_audio_text(const std::vector<std::string> &texts, const AudioEmbeddingOptions &options = {}) const {
        return detail::embed_audio_text(state_->handle, texts, options);
    }

    /// Scores a recording against candidate labels ("a dog barking") on an audio embedding model (zero-shot audio tagging).
    AudioClassification classify_audio(const Audio &audio, const std::vector<std::string> &labels,
                                       const AudioClassificationOptions &options = {}) const {
        return detail::classify_audio(state_->handle, audio, labels, options);
    }

    /// Identifies the spoken language of a recording (any rate and channel count; up to the model's first 30 s are analyzed) on a
    /// spoken-language identification model (task "spoken-language-identification"): the languages best first with their probabilities.
    /// Throws Status::invalid_argument when no candidate is one of the model's languages.
    LanguageIdentification identify_language(const Audio &audio, const LanguageIdOptions &options = {}) const {
        return detail::identify_language(state_->handle, audio, options);
    }

    /// Separates a mixture into its stems on a separation model (task "audio-separation": Demucs), at the model's rate and channels.
    /// `on_progress` (may be empty) runs on this thread after every segment.
    Separation separate_audio(const Audio &audio, const SeparationOptions &options = {},
                              const AudioProgressCallback &on_progress = {}) const {
        return detail::separate_audio(state_->handle, audio, options, on_progress);
    }

    /// Encodes a recording to discrete codes on a neural audio codec (task "audio-codec": EnCodec, DAC, Mimi, SNAC, ...); the audio is
    /// converted to the codec's rate and channels and padded to whole frames.
    AudioCodes encode_audio(const Audio &audio, const AudioCodecOptions &options = {}) const {
        return detail::encode_audio(state_->handle, audio, options);
    }

    /// Decodes codes back to audio at the codec's rate and channels (fewer codebooks than the codec has: lower quality).
    GeneratedAudio decode_audio(const AudioCodes &codes, const AudioCodecOptions &options = {}) const {
        return detail::decode_audio(state_->handle, codes, options);
    }

    /// Generates music for `prompt` (genre, instruments, mood) on a music model (task "music-generation": MusicGen); stereo models give
    /// two interleaved channels. `on_progress` (step = generated code frames) and `on_audio` (preview pieces that differ slightly from
    /// the result at the window borders) may be empty; both run on this thread.
    GeneratedAudio generate_music(const std::string &prompt, const MusicOptions &options = {}, const AudioProgressCallback &on_progress = {},
                                  const AudioCallback &on_audio = {}) const {
        return detail::generate_music(state_->handle, prompt, options, on_progress, on_audio);
    }

    /// Generates music or sound for `prompt` on an audio generation model (task "audio-generation": Stable Audio, ACE-Step).
    /// `on_progress` (may be empty) runs on this thread after every denoising step.
    GeneratedAudio generate_audio(const std::string &prompt, const AudioGenerationOptions &options = {},
                                  const AudioProgressCallback &on_progress = {}) const {
        return detail::generate_audio(state_->handle, prompt, options, on_progress);
    }

    // ---- end audio tasks ----

    // ---- vision (vision.hpp) ----
    /// Classifies an image. Without candidates: over the labels of an image classification model (task "image-classification").
    /// With candidate labels (e.g. "a photo of a cat"): zero-shot over them on an image embedding model with a text side (CLIP, SigLIP);
    /// LabelScore::index is then the candidate's index. Of `options`: top_k, cancellation.
    ImageClassification classify_image(const Image &image, const std::vector<std::string> &candidates = {},
                                       const VisionOptions &options = {}) const {
        return detail::classify_image(state_->handle, image, candidates, options);
    }

    /// Embeds images on an image embedding model (task "image-embedding"); embedding i belongs to images[i]. Unit length unless
    /// VisionOptions::no_normalize.
    Embeddings embed_images(const std::vector<Image> &images, const VisionOptions &options = {}) const {
        return detail::embed_images(state_->handle, images, options);
    }

    /// Embeds texts with the text side of an image embedding model (CLIP, SigLIP), in the space of its image embeddings.
    Embeddings embed_image_texts(const std::vector<std::string> &texts, const VisionOptions &options = {}) const {
        return detail::embed_image_texts(state_->handle, texts, options);
    }

    /// Finds the objects in an image on an object detection model (task "object-detection"). Of `options`: score_threshold,
    /// max_detections, nms_iou, no_masks, class_agnostic_nms.
    Detection detect_objects(const Image &image, const VisionOptions &options = {}) const {
        return detail::detect_objects(state_->handle, image, options);
    }

    /// Estimates the depth of every pixel on a depth estimation model (task "depth-estimation"). Of `options`: model_size.
    Depth estimate_depth(const Image &image, const VisionOptions &options = {}) const {
        return detail::estimate_depth(state_->handle, image, options);
    }

    /// Segments the object a prompt points at on a promptable segmentation model (task "image-segmentation": SAM 2). Encodes the image
    /// on each call: to prompt one image several times use encode_image().
    Segmentation segment_image(const Image &image, const SegmentPrompt &prompt, const VisionOptions &options = {}) const {
        return detail::segment_image(state_->handle, image, prompt, options);
    }

    /// Encodes an image once for any number of prompts (EncodedImage::segment). The result keeps this model alive.
    EncodedImage encode_image(const Image &image, const VisionOptions &options = {}) const {
        return detail::encode_image(state_->handle, image, options, std::shared_ptr<void>(state_));
    }

    /// Labels every pixel with a class on a semantic segmentation model (task "image-segmentation-semantic"). Of `options`: model_size,
    /// logits.
    SemanticSegmentation segment_semantic(const Image &image, const VisionOptions &options = {}) const {
        return detail::segment_semantic(state_->handle, image, options);
    }

    /// Reads the text in an image on an OCR model (task "ocr"). Of `options`: mode, input, max_tokens.
    TextRecognition recognize_text(const Image &image, const VisionOptions &options = {}) const {
        return detail::recognize_text(state_->handle, image, options);
    }

    /// Upscales an image on an image upscaling model (task "image-upscaling"). Of `options`: tile_size, tile_padding.
    Upscaled upscale_image(const Image &image, const VisionOptions &options = {}) const {
        return detail::upscale_image(state_->handle, image, options);
    }
    // ---- end vision ----

    // ---- generation (generation.hpp) ----
    /// The defaults and capabilities of an image generation model (task "image-generation"; sharplight_model_get_image_generation_info).
    ImageGenerationInfo image_generation_info() const { return detail::image_generation_info(state_->handle); }

    /// Generates images from `prompt` on an image generation model (Stable Diffusion, SDXL, SD3, FLUX, Z-Image, Qwen-Image, ...):
    /// text-to-image, image-to-image, inpainting, editing with reference images, ControlNets. `on_progress` (optional) reports the steps
    /// and previews on this thread (sharplight_model_generate_image).
    GeneratedImages generate_image(const std::string &prompt, const ImageGenerationOptions &options = {},
                                   const GenerationCallback &on_progress = {}) const {
        return detail::generate_image(state_->handle, prompt, options, on_progress);
    }

    /// The defaults and capabilities of a video generation model (task "video-generation"; sharplight_model_get_video_generation_info).
    VideoGenerationInfo video_generation_info() const { return detail::video_generation_info(state_->handle); }

    /// Generates a video from `prompt` on a video generation model (CogVideoX, Wan, LTX-Video, Mochi, HunyuanVideo, ...);
    /// `on_progress` (optional) reports conditioning, denoising, decoding and preview clips on this thread
    /// (sharplight_model_generate_video).
    Video generate_video(const std::string &prompt, const VideoGenerationOptions &options = {},
                         const GenerationCallback &on_progress = {}) const {
        return detail::generate_video(state_->handle, prompt, options, on_progress);
    }

    /// The defaults of a video enhancement model (task "video-enhancement"; sharplight_model_get_video_enhancement_info).
    VideoEnhancementInfo video_enhancement_info() const { return detail::video_enhancement_info(state_->handle); }

    /// Restores and upscales frames (a video, or one image; all of one size) on a video enhancement model (SeedVR2, ...);
    /// `on_progress` (optional) reports encoding, restoring and decoding on this thread (sharplight_model_enhance_video).
    Video enhance_video(const std::vector<Image> &frames, const VideoEnhancementOptions &options = {},
                        const GenerationCallback &on_progress = {}) const {
        return detail::enhance_video(state_->handle, frames, options, on_progress);
    }

    /// The defaults and capabilities of a 3D generation model (task "3d-generation"; sharplight_model_get_mesh_generation_info).
    MeshGenerationInfo mesh_generation_info() const { return detail::mesh_generation_info(state_->handle); }

    /// Generates a 3D object from views (photos; none for text-to-3D models) on a 3D generation model (TripoSR, Hunyuan3D, ...);
    /// `on_progress` (optional) reports GenerationPhase::working with a fraction (sharplight_model_generate_mesh).
    Mesh generate_mesh(const std::vector<MeshView> &views = {}, const MeshGenerationOptions &options = {},
                       const GenerationCallback &on_progress = {}) const {
        return detail::generate_mesh(state_->handle, views, options, on_progress);
    }
    // ---- end generation ----

    // ---- sessions (sessions.hpp) ----
    /// Starts a live transcription on a speech recognition model: push audio as it arrives, updates come back on an engine thread
    /// (options.on_update) or from LiveTranscription::poll. One at a time per model (another start: Status::invalid_state). The session
    /// keeps the model alive.
    LiveTranscription transcribe_live(const LiveTranscriptionOptions &options = {}) const {
        return LiveTranscription::start(state_->handle, options, state_);
    }

    /// Starts a spoken conversation on a speech-to-speech model (Moshi, full-duplex) or a chat model that hears and speaks (Qwen2.5-Omni,
    /// MiniCPM-o with their speech models; turn-based). The model's text and audio come back on an engine thread (options.on_text /
    /// on_audio) or from SpeechConversation::poll. The conversation keeps the model alive.
    SpeechConversation converse(const ConversationOptions &options = {}) const {
        return SpeechConversation::start(state_->handle, options, state_);
    }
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

    Speech run_speech(const std::string &text, const SpeechOptions &options, const AudioCallback &on_audio, Output *output) const {
        const char *t = detail::arg(text, "text");
        detail::StreamSink sink;
        sink.on_audio = &on_audio;
        sharplight_speech_options raw = SHARPLIGHT_SPEECH_OPTIONS_INIT;
        raw.flags = detail::flag(options.seed.has_value(), SHARPLIGHT_SPEECH_SEED);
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
        sharplight_output_allocator allocator{};
        if (output != nullptr) {
            allocator = output->begin();
            raw.output = &allocator;
        }
        sharplight_speech_result *r = nullptr;
        auto call = [&](char **e) { return sharplight_model_synthesize_speech(state_->handle, t, &raw, &r, e); };
        if (output != nullptr) {
            // A callback's exception wins, then the error that made the Output refuse an allocation, then the call's status.
            try {
                output->check(call);
            } catch (const Error &) {
                sink.guard.rethrow();
                throw;
            }
            sink.guard.rethrow();
        } else {
            detail::check_guarded(sink.guard, call);
        }
        detail::Owned<sharplight_speech_result> owned(r);
        Speech out;
        out.audio.channels = r->channels;
        out.audio.sample_rate = detail::field(r, &sharplight_speech_result::sample_rate);
        if (output != nullptr) {
            output->settle(r->samples, r->frames * r->channels);
        } else {
            out.audio.samples = detail::copy(r->samples, r->frames * r->channels);
        }
        out.voice = detail::opt(r->voice);
        out.duration_ms = r->duration_ms;
        out.total_ms = r->total_ms;
        return out;
    }

    Embeddings run_embed(const std::vector<std::string> &texts, const EmbeddingOptions &options, Output *output) const {
        std::vector<const char *> items = detail::args(texts, "text");
        sharplight_embedding_options raw = SHARPLIGHT_EMBEDDING_OPTIONS_INIT;
        raw.flags = detail::flag(options.query, SHARPLIGHT_EMBED_QUERY) | detail::flag(options.document, SHARPLIGHT_EMBED_DOCUMENT) |
                    detail::flag(options.no_truncate, SHARPLIGHT_EMBED_NO_TRUNCATE);
        raw.prompt = detail::arg(options.prompt, "prompt");
        raw.cancellation = detail::handle(options.cancellation);
        raw.dimensions = options.dimensions;
        sharplight_output_allocator allocator{};
        if (output != nullptr) {
            allocator = output->begin();
            raw.output = &allocator;
        }
        sharplight_embedding_result *r = nullptr;
        auto call = [&](char **e) {
            return sharplight_model_embed(state_->handle, detail::data_or_null(items), items.size(), &raw, &r, e);
        };
        if (output != nullptr) {
            output->check(call);
        } else {
            detail::check(call);
        }
        detail::Owned<sharplight_embedding_result> owned(r);
        Embeddings out;
        out.count = r->count;
        out.dimensions = r->dimensions;
        if (output != nullptr) {
            output->settle(r->embeddings, r->count * r->dimensions);
        } else {
            out.values = detail::copy(r->embeddings, r->count * r->dimensions);
        }
        out.token_counts = detail::copy(r->token_counts, r->count);
        out.total_tokens = r->total_tokens;
        out.total_ms = r->total_ms;
        return out;
    }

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
