// Sharplight C++ bindings: options and results of the task requests (transcription, embeddings, reranking, text classification, speech
// synthesis; docs/c-api.md, "Tasks").
#pragma once

#include "chat.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace sharplight {

/// Options of Model::transcribe (sharplight_transcription_options).
struct TranscriptionOptions {
    /// ISO 639-1, e.g. "en"; nullopt = detected.
    std::optional<std::string> language;
    /// Words or spelling to prefer (models with prompts, e.g. Whisper).
    std::optional<std::string> prompt;
    /// Translate into English (models that can).
    bool translate = false;
    std::optional<Cancellation> cancellation;
};

/// One segment of a transcription (sharplight_transcription_segment).
struct TranscriptionSegment {
    double start_ms = 0;
    double end_ms = 0;
    /// Keeps the leading space that separates it from the previous segment.
    std::string text;
    std::optional<std::string> language;
    /// A label such as "0" for models that tell speakers apart.
    std::optional<std::string> speaker;
};

/// A transcription (sharplight_transcription_result).
struct Transcription {
    std::string text;
    std::optional<std::string> language;
    std::vector<TranscriptionSegment> segments;
    double duration_ms = 0;
    double wait_ms = 0;
    double total_ms = 0;
};

/// Options of Model::embed (sharplight_embedding_options).
struct EmbeddingOptions {
    /// Embed as search queries (the model's "query" prompt).
    bool query = false;
    /// Embed as documents (the model's "document" / "passage" prompt); not with `query`.
    bool document = false;
    /// A text longer than the model's sequence length is an error instead of being cut.
    bool no_truncate = false;
    /// The name of one of the model's prompts (TaskInfo::prompts).
    std::optional<std::string> prompt;
    /// Keep the first n dimensions (Matryoshka models), re-normalized; 0 = all.
    int32_t dimensions = 0;
    std::optional<Cancellation> cancellation;
};

/// Embeddings, one per text (sharplight_embedding_result).
struct Embeddings {
    /// Embeddings (texts); also set when `values` went to an Output.
    size_t count = 0;
    /// Floats per embedding.
    uint32_t dimensions = 0;
    /// count * dimensions floats; embedding i starts at i * dimensions (empty when they went to an Output).
    std::vector<float> values;
    /// Tokens of each text (after truncation).
    std::vector<int32_t> token_counts;
    uint64_t total_tokens = 0;
    double total_ms = 0;

    size_t size() const noexcept { return count; }
    bool empty() const noexcept { return size() == 0; }

    /// Embedding `index`, borrowed from `values`.
    const float *data(size_t index) const { return values.data() + index * dimensions; }

    /// Embedding `index` as a copy.
    std::vector<float> get(size_t index) const {
        if (index >= size() || values.size() < (index + 1) * dimensions) {
            throw Error(Status::invalid_argument, "embedding index out of range");
        }
        return std::vector<float>(data(index), data(index) + dimensions);
    }
};

/// Options of Model::rerank (sharplight_rerank_options).
struct RerankOptions {
    /// The task instruction of instruction-following rerankers (Qwen3-Reranker).
    std::optional<std::string> instruction;
    /// A query-document pair longer than the model's sequence length is an error instead of being cut.
    bool no_truncate = false;
    std::optional<Cancellation> cancellation;
};

/// Relevance scores, one per document in the order of the documents (sharplight_rerank_result).
struct Rerank {
    /// 0..1, higher = more relevant.
    std::vector<float> scores;
    /// Raw scores before the sigmoid.
    std::vector<float> logits;
    std::vector<int32_t> token_counts;
    uint64_t total_tokens = 0;
    double total_ms = 0;

    /// Document indices, most relevant first.
    std::vector<size_t> ranking() const {
        std::vector<size_t> order(scores.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
        return order;
    }
};

/// Options of Model::classify_text (sharplight_classification_options).
struct ClassificationOptions {
    /// The best k labels per text; 0 = every label.
    int32_t top_k = 0;
    /// A text longer than the model's sequence length is an error instead of being cut.
    bool no_truncate = false;
    std::optional<Cancellation> cancellation;
};

/// One label of a text's classification (sharplight_label_score).
struct LabelScore {
    /// The label's index in TaskInfo::labels.
    int32_t index = 0;
    /// Probability (softmax, or sigmoid for multi-label models).
    float score = 0;
    float logit = 0;
    std::string label;
};

/// The classification of one text: its labels, best first (sharplight_text_classification).
struct TextClassification {
    std::vector<LabelScore> labels;
    int32_t token_count = 0;
};

/// The classifications of a call, one per text (sharplight_classification_result).
struct Classifications {
    std::vector<TextClassification> texts;
    double total_ms = 0;
};

/// Options of Model::synthesize_speech (sharplight_speech_options).
struct SpeechOptions {
    /// One of the model's voices (TaskInfo::voices); nullopt = its default voice (or the reference recording below).
    std::optional<std::string> voice;
    /// ISO 639-1; nullopt = the model's default or detected from the text.
    std::optional<std::string> language;
    /// How to speak, for models that take instructions.
    std::optional<std::string> instructions;
    /// A recording to clone the voice of (models that clone voices); not together with `voice`.
    std::optional<Audio> voice_reference;
    /// What is said in voice_reference.
    std::optional<std::string> voice_text;
    /// Reproducible sampling.
    std::optional<uint64_t> seed;
    /// Speaking rate, 0.25..4; 0 = 1.
    float speed = 0;
    std::optional<Cancellation> cancellation;
};

/// Synthesized speech (sharplight_speech_result).
struct Speech {
    Audio audio;
    /// The voice that spoke, when the model names it.
    std::optional<std::string> voice;
    double duration_ms = 0;
    double total_ms = 0;
};

} // namespace sharplight
