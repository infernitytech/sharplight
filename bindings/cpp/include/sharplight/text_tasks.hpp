// Sharplight C++ bindings: multi-vector and sparse embeddings, zero-shot and token classification, entity extraction, span scoring and
// typed decisions (docs/c-api.md, "Multi-vector and sparse embeddings" .. "Typed decisions").
#pragma once

#include "tasks.hpp"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sharplight {

// ---- Multi-vector embeddings ----------------------------------------------------------------------------------------------------

/// Options of Model::embed_multi_vector (sharplight_multi_vector_options).
struct MultiVectorOptions {
    /// Embed the texts as queries (ColBERT's query marker and length).
    bool query = false;
    /// Embed the texts as documents; not with `query`.
    bool document = false;
    /// A text longer than the model's sequence length is an error instead of being cut.
    bool no_truncate = false;
    std::optional<Cancellation> cancellation;
};

/// MaxSim of a query's vectors against a document's (row-major, `dimensions` floats per row): the sum over the query rows of the best dot
/// product with any document row; 0 when either has no rows.
inline float max_sim(const float *query, size_t query_rows, const float *document, size_t document_rows, size_t dimensions) {
    if (dimensions == 0 || query_rows == 0 || document_rows == 0) {
        return 0.0f;
    }
    float sum = 0.0f;
    for (size_t q = 0; q < query_rows; ++q) {
        float best = -INFINITY;
        for (size_t d = 0; d < document_rows; ++d) {
            float dot = 0.0f;
            for (size_t k = 0; k < dimensions; ++k) {
                dot += query[q * dimensions + k] * document[d * dimensions + k];
            }
            best = dot > best ? dot : best;
        }
        sum += best;
    }
    return sum;
}

/// MaxSim of vectors held in vectors (row-major, `dimensions` floats per row).
inline float max_sim(const std::vector<float> &query, const std::vector<float> &document, size_t dimensions) {
    if (dimensions == 0) {
        return 0.0f;
    }
    return max_sim(query.data(), query.size() / dimensions, document.data(), document.size() / dimensions, dimensions);
}

/// The result of Model::embed_multi_vector: one vector per token of each text (sharplight_multi_vector_result).
struct MultiVectorEmbeddings {
    /// Floats per vector.
    uint32_t dimensions = 0;
    /// size() + 1 row offsets: the vectors of text i are rows offsets[i] .. offsets[i + 1] - 1.
    std::vector<size_t> offsets{0};
    /// offsets.back() * dimensions floats, row-major; empty for Model::embed_multi_vector_into (the vectors are in its Output).
    std::vector<float> values;
    /// The token id of each row, -1 where the model does not report it.
    std::vector<int32_t> token_ids;
    /// Tokens of each text (after truncation).
    std::vector<int32_t> token_counts;
    uint64_t total_tokens = 0;
    double total_ms = 0;

    /// Texts.
    size_t size() const noexcept { return offsets.size() - 1; }
    bool empty() const noexcept { return size() == 0; }

    /// Vectors of all texts.
    size_t rows_total() const noexcept { return offsets.back(); }

    /// Vectors of text `index`.
    size_t rows(size_t index) const {
        if (index >= size()) {
            throw Error(Status::invalid_argument, "text index out of range");
        }
        return offsets[index + 1] - offsets[index];
    }

    /// The vectors of text `index`: rows(index) * dimensions floats, borrowed from `values` (nullptr without values).
    const float *data(size_t index) const {
        rows(index);
        return values.size() < offsets[index + 1] * dimensions ? nullptr : values.data() + offsets[index] * dimensions;
    }

    /// The vectors of text `index` as a copy.
    std::vector<float> get(size_t index) const {
        const float *p = data(index);
        if (p == nullptr) {
            throw Error(Status::invalid_argument, "the embeddings hold no values");
        }
        return std::vector<float>(p, p + rows(index) * dimensions);
    }

    /// MaxSim (late interaction) of text `query` of these embeddings against text `document` of `documents`.
    float max_sim(size_t query, const MultiVectorEmbeddings &documents, size_t document) const {
        if (dimensions != documents.dimensions) {
            throw Error(Status::invalid_argument, "embeddings of different models");
        }
        const float *q = data(query);
        const float *d = documents.data(document);
        if (q == nullptr || d == nullptr) {
            throw Error(Status::invalid_argument, "the embeddings hold no values");
        }
        return sharplight::max_sim(q, rows(query), d, documents.rows(document), dimensions);
    }
};

// ---- Sparse embeddings ----------------------------------------------------------------------------------------------------------

/// Options of Model::embed_sparse (sharplight_sparse_embedding_options).
struct SparseEmbeddingOptions {
    /// Embed as search queries.
    bool query = false;
    /// Embed as documents; not with `query`.
    bool document = false;
    /// A text longer than the model's sequence length is an error instead of being cut.
    bool no_truncate = false;
    /// Keep the n largest weights per text; 0 = every non-zero weight.
    int32_t max_entries = 0;
    std::optional<Cancellation> cancellation;
};

/// One sparse vector: vocabulary ids (ascending) with their non-zero weights.
struct SparseVector {
    std::vector<int32_t> indices;
    std::vector<float> weights;
    /// Tokens of the text (after truncation).
    int32_t token_count = 0;

    /// Entries.
    size_t size() const noexcept { return indices.size(); }
    bool empty() const noexcept { return indices.empty(); }

    /// The dot product over shared indices (the score of a query against a document).
    float dot(const SparseVector &other) const {
        size_t i = 0;
        size_t j = 0;
        float sum = 0.0f;
        while (i < indices.size() && j < other.indices.size()) {
            if (indices[i] < other.indices[j]) {
                ++i;
            } else if (indices[i] > other.indices[j]) {
                ++j;
            } else {
                sum += weights[i] * other.weights[j];
                ++i;
                ++j;
            }
        }
        return sum;
    }
};

/// The result of Model::embed_sparse (sharplight_sparse_embedding_result).
struct SparseEmbeddings {
    /// The range of the indices.
    uint32_t vocabulary_size = 0;
    /// One per text, in order.
    std::vector<SparseVector> vectors;
    uint64_t total_tokens = 0;
    double total_ms = 0;
};

// ---- Zero-shot classification ---------------------------------------------------------------------------------------------------

/// Options of Model::classify_zero_shot (sharplight_zero_shot_options).
struct ZeroShotOptions {
    /// Score each label on its own (entailment vs contradiction) instead of a softmax over the labels.
    bool multi_label = false;
    /// A text longer than the model's sequence length is an error instead of being cut.
    bool no_truncate = false;
    /// The hypothesis of each label, "{}" standing for the label; nullopt = "This example is {}.".
    std::optional<std::string> hypothesis_template;
    std::optional<Cancellation> cancellation;
};

// ---- Entities -------------------------------------------------------------------------------------------------------------------

/// One labelled piece of an input text (sharplight_entity). `start` / `end` are byte offsets into the UTF-8 text.
struct Entity {
    /// Entity extraction: the type as given; token classification: the type ("PER"), or the token's tag ("B-PER") with Aggregation::none.
    std::string label;
    /// The covered text.
    std::string text;
    /// The first byte.
    size_t start = 0;
    /// The byte after the last one: the entity is text.substr(start, end - start).
    size_t end = 0;
    /// The label's probability.
    float score = 0;
    /// Token classification: the position of the (first) token, special tokens not counted; nullopt for entity extraction.
    std::optional<size_t> token_index;

    /// The range in characters (code points) of `input`, the text the entity was found in: {first, one past the last}.
    std::pair<size_t, size_t> char_range(const std::string &input) const {
        auto count = [&](size_t from, size_t to) {
            size_t n = 0;
            for (size_t i = from; i < to && i < input.size(); ++i) {
                n += (static_cast<unsigned char>(input[i]) & 0xC0u) != 0x80u ? 1u : 0u;
            }
            return n;
        };
        size_t first = count(0, start);
        return {first, first + count(start, end)};
    }
};

/// The entities of one text, in text order (sharplight_text_entities).
struct TextEntities {
    std::vector<Entity> entities;
    int32_t token_count = 0;
};

/// How token classification merges tokens into entities (sharplight_aggregation).
enum class Aggregation : uint32_t {
    /// Aggregation::simple.
    default_ = SHARPLIGHT_AGGREGATION_DEFAULT,
    /// One entry per token, labelled with its tag.
    none = SHARPLIGHT_AGGREGATION_NONE,
    /// Adjacent tokens of one entity (B- then I- tags) merge; scores averaged.
    simple = SHARPLIGHT_AGGREGATION_SIMPLE,
    /// Words take the label of their first token, then merge.
    first = SHARPLIGHT_AGGREGATION_FIRST,
    /// Words take the label of their tokens' averaged scores, then merge.
    average = SHARPLIGHT_AGGREGATION_AVERAGE,
    /// Words take the label of their best-scoring token, then merge.
    max = SHARPLIGHT_AGGREGATION_MAX,
};

/// Options of Model::classify_tokens (sharplight_token_classification_options).
struct TokenClassificationOptions {
    Aggregation aggregation = Aggregation::default_;
    /// Labels (after aggregation) left out of the result; nullopt = {"O"} (the outside tag), an empty vector = none.
    std::optional<std::vector<std::string>> ignore_labels;
    std::optional<Cancellation> cancellation;
};

/// Options of Model::extract_entities (sharplight_entity_options).
struct EntityOptions {
    /// A span may lie inside a kept one (never partly overlap it); default: no two kept spans overlap.
    bool nested = false;
    /// The same span may be kept with several types.
    bool multi_label = false;
    /// Spans whose probability is not above it are dropped, 0..1; 0 = 0.5.
    float threshold = 0;
    std::optional<Cancellation> cancellation;
};

// ---- Span scoring ---------------------------------------------------------------------------------------------------------------

/// The kind of a question (sharplight_question_kind; span scoring and decisions).
enum class QuestionKind : uint32_t {
    /// Pick one of several options.
    choice = SHARPLIGHT_QUESTION_CHOICE,
    /// Yes / no.
    binary = SHARPLIGHT_QUESTION_BINARY,
    /// A rating.
    score = SHARPLIGHT_QUESTION_SCORE,
};

/// What a prompt segment is (sharplight_segment_role).
enum class SegmentRole : uint32_t {
    /// Context, instructions, markup.
    text = SHARPLIGHT_SEGMENT_TEXT,
    /// A question span: its options are scored for it.
    question = SHARPLIGHT_SEGMENT_QUESTION,
    /// An option span.
    option = SHARPLIGHT_SEGMENT_OPTION,
    /// The model's image markers (Clef): each image placeholder takes the next of SpanScoringOptions::images.
    media = SHARPLIGHT_SEGMENT_MEDIA,
};

/// One piece of a span scoring prompt, in the model's prompt format; each is tokenized on its own (sharplight_prompt_segment).
struct Segment {
    std::string text;
    SegmentRole role = SegmentRole::text;
    /// Question segments only.
    QuestionKind kind = QuestionKind::choice;

    /// Context, instructions, markup.
    static Segment plain(std::string text) { return Segment{std::move(text), SegmentRole::text, QuestionKind::choice}; }
    /// A question span of `kind`.
    static Segment question(std::string text, QuestionKind kind) { return Segment{std::move(text), SegmentRole::question, kind}; }
    /// An option span (of the last question before it, or of the first after it).
    static Segment option(std::string text) { return Segment{std::move(text), SegmentRole::option, QuestionKind::choice}; }
    /// Image markers.
    static Segment media(std::string text) { return Segment{std::move(text), SegmentRole::media, QuestionKind::choice}; }
};

/// Options of Model::score_spans (sharplight_span_scoring_options).
struct SpanScoringOptions {
    /// Special-token text in the segments stays plain text instead of becoming special tokens.
    bool no_special_tokens = false;
    /// Images in placeholder order (media segments; models that score images: Clef with its vision tower), at most 8.
    std::vector<Image> images;
    std::optional<Cancellation> cancellation;
};

/// The result of Model::score_spans: one entry per option segment, in prompt order (sharplight_span_scoring_result).
struct SpanScores {
    /// Raw scores (logits).
    std::vector<float> scores;
    /// Softmax of the scores over the options of each question.
    std::vector<float> probabilities;
    /// The question (0-based, in prompt order) each option belongs to.
    std::vector<int32_t> option_questions;
    /// The best option of each question (an index into the option lists).
    std::vector<int32_t> best_options;
    /// Tokens of the prompt.
    int32_t token_count = 0;
    double total_ms = 0;
};

// ---- Typed decisions ------------------------------------------------------------------------------------------------------------

/// The prompt format of typed decisions (sharplight_decision_format).
enum class DecisionFormat : uint32_t {
    /// The model's own, from its span head type.
    model = SHARPLIGHT_DECISION_FORMAT_MODEL,
    /// Clef: every question in one prompt; takes images.
    clef = SHARPLIGHT_DECISION_FORMAT_CLEF,
    /// vLLM Decision 2.0: one prompt per question; text only.
    decision2 = SHARPLIGHT_DECISION_FORMAT_DECISION2,
};

/// An option of a decision question (sharplight_decision_option).
struct DecisionOption {
    /// Choice: the option's key (unique); yes/no: "true" or "false"; score: ignored (level i has key "i").
    std::string key;
    /// JSON with DecisionOptions::json.
    std::optional<std::string> description;
};

/// A typed question about the state (sharplight_decision_question).
struct Question {
    /// Unique; names the answer.
    std::string id;
    QuestionKind kind = QuestionKind::choice;
    /// Required, not empty; JSON with DecisionOptions::json.
    std::string instructions;
    /// Choice: the options; score: the levels, lowest first (2 to 10); yes/no: optional descriptions of "true" / "false".
    std::vector<DecisionOption> options;

    /// Pick one of `options`: (key, description) pairs.
    static Question choice(std::string id, std::string instructions, const std::vector<std::pair<std::string, std::string>> &options) {
        Question q{std::move(id), QuestionKind::choice, std::move(instructions), {}};
        for (const auto &o : options) {
            q.options.push_back({o.first, o.second});
        }
        return q;
    }

    /// A rating over `levels` (their descriptions, lowest first; level i has key "i").
    static Question score(std::string id, std::string instructions, const std::vector<std::string> &levels) {
        Question q{std::move(id), QuestionKind::score, std::move(instructions), {}};
        for (size_t i = 0; i < levels.size(); ++i) {
            q.options.push_back({std::to_string(i), levels[i]});
        }
        return q;
    }

    /// Yes / no.
    static Question binary(std::string id, std::string instructions) {
        return Question{std::move(id), QuestionKind::binary, std::move(instructions), {}};
    }
};

/// Options of Model::decide (sharplight_decision_options).
struct DecisionOptions {
    /// The state, instructions and descriptions are JSON text (an object, an array, a "string", ...) instead of plain text, as in a
    /// /v1/systemone request.
    bool json = false;
    /// Special-token text in the values stays plain text instead of becoming special tokens.
    bool no_special_tokens = false;
    DecisionFormat format = DecisionFormat::model;
    /// Images of the state (Clef with its vision tower), at most 8.
    std::vector<Image> images;
    std::optional<Cancellation> cancellation;
};

/// The answer to one question (sharplight_decision_answer). Values that do not apply to the question's kind are nullopt.
struct DecisionAnswer {
    /// The question's id.
    std::string id;
    QuestionKind kind = QuestionKind::choice;
    /// Choice: the most probable key.
    std::optional<std::string> choice;
    /// Score: the expected level (0 = the first level).
    std::optional<double> score;
    /// Choice / score: 0 (no idea) to 1.
    std::optional<double> confidence;
    /// Yes/no: the probability of "true".
    std::optional<double> probability_true;
    /// (key, calibrated probability) in the model's order, summing to 1 (Clef sorts a choice by key; yes/no keys are "true" / "false";
    /// score keys "0", "1", ...).
    std::vector<std::pair<std::string, double>> probabilities;

    /// The probability of option `key`; nullopt for an unknown key.
    std::optional<double> probability(const std::string &key) const {
        for (const auto &p : probabilities) {
            if (p.first == key) {
                return p.second;
            }
        }
        return std::nullopt;
    }
};

/// The result of Model::decide: one answer per question, in question order (sharplight_decision_result).
struct Decisions {
    std::vector<DecisionAnswer> answers;
    /// Tokens of all prompts (image rows included).
    int32_t input_tokens = 0;
    double total_ms = 0;

    /// The answer to question `id`; nullptr when there is none.
    const DecisionAnswer *get(const std::string &id) const {
        for (const DecisionAnswer &a : answers) {
            if (a.id == id) {
                return &a;
            }
        }
        return nullptr;
    }
};

namespace detail {

inline uint32_t embed_flags(bool query, bool document, bool no_truncate) {
    return detail::flag(query, SHARPLIGHT_EMBED_QUERY) | detail::flag(document, SHARPLIGHT_EMBED_DOCUMENT) |
           detail::flag(no_truncate, SHARPLIGHT_EMBED_NO_TRUNCATE);
}

/// NaN (a value that does not apply) as nullopt.
inline std::optional<double> not_nan(double value) {
    if (std::isnan(value)) {
        return std::nullopt;
    }
    return value;
}

/// The result without its values; `values` and `value_count` tell where the floats are.
inline MultiVectorEmbeddings multi_vector_result(const sharplight_multi_vector_result *r, const float **values, size_t *value_count) {
    MultiVectorEmbeddings out;
    size_t count = field(r, &sharplight_multi_vector_result::count);
    out.dimensions = field(r, &sharplight_multi_vector_result::dimensions);
    out.total_tokens = field(r, &sharplight_multi_vector_result::total_tokens);
    out.total_ms = field(r, &sharplight_multi_vector_result::total_ms);
    const size_t *offsets = field(r, &sharplight_multi_vector_result::offsets, static_cast<const size_t *>(nullptr));
    out.offsets = offsets != nullptr ? copy(offsets, count + 1) : std::vector<size_t>{0};
    size_t rows = out.offsets.back();
    out.token_ids = copy(field(r, &sharplight_multi_vector_result::token_ids, static_cast<const int32_t *>(nullptr)), rows);
    out.token_counts = copy(field(r, &sharplight_multi_vector_result::token_counts, static_cast<const int32_t *>(nullptr)), count);
    *values = field(r, &sharplight_multi_vector_result::vectors, static_cast<const float *>(nullptr));
    *value_count = rows * out.dimensions;
    return out;
}

inline MultiVectorEmbeddings embed_multi_vector(sharplight_model *model, const std::vector<std::string> &texts,
                                                const MultiVectorOptions &options, Output *output) {
    std::vector<const char *> items = args(texts, "text");
    Buffers buffers;
    sharplight_output_allocator allocator{};
    sharplight_multi_vector_options raw = SHARPLIGHT_MULTI_VECTOR_OPTIONS_INIT;
    raw.flags = embed_flags(options.query, options.document, options.no_truncate);
    raw.cancellation = handle(options.cancellation);
    allocator = output != nullptr ? output->begin() : buffers.raw();
    raw.output = &allocator;
    sharplight_multi_vector_result *r = nullptr;
    auto call = [&](char **e) { return sharplight_model_embed_multi_vector(model, data_or_null(items), items.size(), &raw, &r, e); };
    if (output != nullptr) {
        output->check(call);
    } else {
        check(call);
    }
    Owned<sharplight_multi_vector_result> owned(r);
    const float *values = nullptr;
    size_t value_count = 0;
    MultiVectorEmbeddings out = multi_vector_result(r, &values, &value_count);
    if (output != nullptr) {
        output->settle(values, value_count);
    } else {
        out.values = buffers.take(values, value_count);
    }
    return out;
}

inline SparseEmbeddings embed_sparse(sharplight_model *model, const std::vector<std::string> &texts, const SparseEmbeddingOptions &options) {
    std::vector<const char *> items = args(texts, "text");
    sharplight_sparse_embedding_options raw = SHARPLIGHT_SPARSE_EMBEDDING_OPTIONS_INIT;
    raw.flags = embed_flags(options.query, options.document, options.no_truncate);
    raw.cancellation = handle(options.cancellation);
    raw.max_entries = options.max_entries;
    sharplight_sparse_embedding_result *r = nullptr;
    check([&](char **e) { return sharplight_model_embed_sparse(model, data_or_null(items), items.size(), &raw, &r, e); });
    Owned<sharplight_sparse_embedding_result> owned(r);
    SparseEmbeddings out;
    out.vocabulary_size = field(r, &sharplight_sparse_embedding_result::vocabulary_size);
    out.total_tokens = field(r, &sharplight_sparse_embedding_result::total_tokens);
    out.total_ms = field(r, &sharplight_sparse_embedding_result::total_ms);
    size_t count = field(r, &sharplight_sparse_embedding_result::count);
    const size_t *offsets = field(r, &sharplight_sparse_embedding_result::offsets, static_cast<const size_t *>(nullptr));
    const int32_t *indices = field(r, &sharplight_sparse_embedding_result::indices, static_cast<const int32_t *>(nullptr));
    const float *weights = field(r, &sharplight_sparse_embedding_result::weights, static_cast<const float *>(nullptr));
    const int32_t *token_counts = field(r, &sharplight_sparse_embedding_result::token_counts, static_cast<const int32_t *>(nullptr));
    for (size_t i = 0; offsets != nullptr && i < count; ++i) {
        SparseVector v;
        size_t n = offsets[i + 1] - offsets[i];
        v.indices = copy(indices != nullptr ? indices + offsets[i] : nullptr, n);
        v.weights = copy(weights != nullptr ? weights + offsets[i] : nullptr, n);
        v.token_count = token_counts != nullptr ? token_counts[i] : 0;
        out.vectors.push_back(std::move(v));
    }
    return out;
}

inline Classifications classification_result(const sharplight_classification_result *r) {
    Classifications out;
    out.total_ms = r->total_ms;
    for (size_t i = 0; r->texts != nullptr && i < r->text_count; ++i) {
        const sharplight_text_classification *t = sharplight_classification_at(r, i);
        TextClassification text;
        text.token_count = t->token_count;
        for (size_t j = 0; t->labels != nullptr && j < t->label_count; ++j) {
            const sharplight_label_score *l = sharplight_label_at(t, j);
            text.labels.push_back({l->index, l->score, l->logit, str(l->label)});
        }
        out.texts.push_back(std::move(text));
    }
    return out;
}

inline Classifications classify_zero_shot(sharplight_model *model, const std::vector<std::string> &texts, const std::vector<std::string> &labels,
                                          const ZeroShotOptions &options) {
    std::vector<const char *> items = args(texts, "text");
    std::vector<const char *> label_items = args(labels, "label");
    sharplight_zero_shot_options raw = SHARPLIGHT_ZERO_SHOT_OPTIONS_INIT;
    raw.flags = detail::flag(options.multi_label, SHARPLIGHT_ZERO_SHOT_MULTI_LABEL) |
                detail::flag(options.no_truncate, SHARPLIGHT_ZERO_SHOT_NO_TRUNCATE);
    raw.hypothesis_template = arg(options.hypothesis_template, "hypothesis template");
    raw.cancellation = handle(options.cancellation);
    sharplight_classification_result *r = nullptr;
    check([&](char **e) {
        return sharplight_model_classify_zero_shot(model, data_or_null(items), items.size(), data_or_null(label_items), label_items.size(), &raw,
                                                   &r, e);
    });
    Owned<sharplight_classification_result> owned(r);
    return classification_result(r);
}

inline std::vector<TextEntities> entity_result(const sharplight_entity_result *r) {
    std::vector<TextEntities> out;
    const sharplight_text_entities *texts = field(r, &sharplight_entity_result::texts, static_cast<const sharplight_text_entities *>(nullptr));
    if (texts == nullptr) {
        return out;
    }
    uint32_t stride = field(r, &sharplight_entity_result::text_size);
    size_t count = field(r, &sharplight_entity_result::text_count);
    for (size_t i = 0; i < count; ++i) {
        const sharplight_text_entities *t = at(texts, stride, i);
        TextEntities text;
        text.token_count = field(t, &sharplight_text_entities::token_count);
        const sharplight_entity *entities = field(t, &sharplight_text_entities::entities, static_cast<const sharplight_entity *>(nullptr));
        uint32_t entity_stride = field(t, &sharplight_text_entities::entity_size);
        size_t entity_count = entities != nullptr ? field(t, &sharplight_text_entities::entity_count) : 0;
        for (size_t j = 0; j < entity_count; ++j) {
            const sharplight_entity *e = at(entities, entity_stride, j);
            Entity entity;
            entity.label = str(field(e, &sharplight_entity::label, static_cast<const char *>(nullptr)));
            entity.text = str(field(e, &sharplight_entity::text, static_cast<const char *>(nullptr)));
            entity.start = field(e, &sharplight_entity::start);
            entity.end = field(e, &sharplight_entity::end);
            entity.score = field(e, &sharplight_entity::score);
            int32_t token_index = field(e, &sharplight_entity::token_index, int32_t{-1});
            if (token_index >= 0) {
                entity.token_index = static_cast<size_t>(token_index);
            }
            text.entities.push_back(std::move(entity));
        }
        out.push_back(std::move(text));
    }
    return out;
}

inline std::vector<TextEntities> classify_tokens(sharplight_model *model, const std::vector<std::string> &texts,
                                                 const TokenClassificationOptions &options) {
    std::vector<const char *> items = args(texts, "text");
    std::vector<const char *> ignore;
    sharplight_token_classification_options raw = SHARPLIGHT_TOKEN_CLASSIFICATION_OPTIONS_INIT;
    raw.aggregation = static_cast<uint32_t>(options.aggregation);
    raw.cancellation = handle(options.cancellation);
    if (options.ignore_labels) {
        ignore = args(*options.ignore_labels, "ignored label");
        static const char *const none[] = {nullptr}; // non-NULL with count 0 = no label ignored
        raw.ignore_labels = ignore.empty() ? none : ignore.data();
        raw.ignore_label_count = ignore.size();
    }
    sharplight_entity_result *r = nullptr;
    check([&](char **e) { return sharplight_model_classify_tokens(model, data_or_null(items), items.size(), &raw, &r, e); });
    Owned<sharplight_entity_result> owned(r);
    return entity_result(r);
}

inline std::vector<TextEntities> extract_entities(sharplight_model *model, const std::vector<std::string> &texts,
                                                  const std::vector<std::string> &labels, const EntityOptions &options) {
    std::vector<const char *> items = args(texts, "text");
    std::vector<const char *> label_items = args(labels, "label");
    sharplight_entity_options raw = SHARPLIGHT_ENTITY_OPTIONS_INIT;
    raw.flags = detail::flag(options.nested, SHARPLIGHT_ENTITIES_NESTED) |
                detail::flag(options.multi_label, SHARPLIGHT_ENTITIES_MULTI_LABEL);
    raw.cancellation = handle(options.cancellation);
    raw.threshold = options.threshold;
    sharplight_entity_result *r = nullptr;
    check([&](char **e) {
        return sharplight_model_extract_entities(model, data_or_null(items), items.size(), data_or_null(label_items), label_items.size(), &raw, &r,
                                                 e);
    });
    Owned<sharplight_entity_result> owned(r);
    return entity_result(r);
}

inline SpanScores score_spans(sharplight_model *model, const std::vector<Segment> &segments, const SpanScoringOptions &options) {
    std::vector<sharplight_prompt_segment> raw_segments;
    raw_segments.reserve(segments.size());
    for (const Segment &s : segments) {
        sharplight_prompt_segment raw{};
        raw.text = arg(s.text, "segment text");
        raw.role = static_cast<uint32_t>(s.role);
        raw.kind = static_cast<uint32_t>(s.kind);
        raw_segments.push_back(raw);
    }
    std::vector<sharplight_image> images = image_args(options.images);
    sharplight_span_scoring_options raw = SHARPLIGHT_SPAN_SCORING_OPTIONS_INIT;
    raw.flags = detail::flag(options.no_special_tokens, SHARPLIGHT_SPANS_NO_SPECIAL_TOKENS);
    raw.cancellation = handle(options.cancellation);
    raw.images = data_or_null(images);
    raw.image_count = images.size();
    sharplight_span_scoring_result *r = nullptr;
    check([&](char **e) { return sharplight_model_score_spans(model, data_or_null(raw_segments), raw_segments.size(), &raw, &r, e); });
    Owned<sharplight_span_scoring_result> owned(r);
    SpanScores out;
    size_t options_count = field(r, &sharplight_span_scoring_result::option_count);
    size_t questions = field(r, &sharplight_span_scoring_result::question_count);
    out.scores = copy(field(r, &sharplight_span_scoring_result::scores, static_cast<const float *>(nullptr)), options_count);
    out.probabilities = copy(field(r, &sharplight_span_scoring_result::probabilities, static_cast<const float *>(nullptr)), options_count);
    out.option_questions = copy(field(r, &sharplight_span_scoring_result::option_questions, static_cast<const int32_t *>(nullptr)), options_count);
    out.best_options = copy(field(r, &sharplight_span_scoring_result::best_options, static_cast<const int32_t *>(nullptr)), questions);
    out.token_count = field(r, &sharplight_span_scoring_result::token_count);
    out.total_ms = field(r, &sharplight_span_scoring_result::total_ms);
    return out;
}

inline Decisions decide(sharplight_model *model, const std::string &state, const std::vector<Question> &questions,
                        const DecisionOptions &options) {
    const char *state_text = arg(state, "state");
    std::vector<std::vector<sharplight_decision_option>> option_lists;
    option_lists.reserve(questions.size());
    std::vector<sharplight_decision_question> raw_questions;
    raw_questions.reserve(questions.size());
    for (const Question &q : questions) {
        std::vector<sharplight_decision_option> list;
        for (const DecisionOption &o : q.options) {
            sharplight_decision_option raw{};
            raw.key = arg(o.key, "option key");
            raw.description = arg(o.description, "option description");
            list.push_back(raw);
        }
        option_lists.push_back(std::move(list));
        sharplight_decision_question raw{};
        raw.id = arg(q.id, "question id");
        raw.kind = static_cast<uint32_t>(q.kind);
        raw.instructions = arg(q.instructions, "instructions");
        raw.options = data_or_null(option_lists.back());
        raw.option_count = option_lists.back().size();
        raw_questions.push_back(raw);
    }
    std::vector<sharplight_image> images = image_args(options.images);
    sharplight_decision_options raw = SHARPLIGHT_DECISION_OPTIONS_INIT;
    raw.flags = detail::flag(options.json, SHARPLIGHT_DECISION_JSON) |
                detail::flag(options.no_special_tokens, SHARPLIGHT_DECISION_NO_SPECIAL_TOKENS);
    raw.format = static_cast<uint32_t>(options.format);
    raw.cancellation = handle(options.cancellation);
    raw.images = data_or_null(images);
    raw.image_count = images.size();
    sharplight_decision_result *r = nullptr;
    check([&](char **e) { return sharplight_model_decide(model, state_text, data_or_null(raw_questions), raw_questions.size(), &raw, &r, e); });
    Owned<sharplight_decision_result> owned(r);
    Decisions out;
    out.input_tokens = field(r, &sharplight_decision_result::input_tokens);
    out.total_ms = field(r, &sharplight_decision_result::total_ms);
    const sharplight_decision_answer *answers =
        field(r, &sharplight_decision_result::answers, static_cast<const sharplight_decision_answer *>(nullptr));
    uint32_t stride = field(r, &sharplight_decision_result::answer_size);
    size_t count = answers != nullptr ? field(r, &sharplight_decision_result::answer_count) : 0;
    for (size_t i = 0; i < count; ++i) {
        const sharplight_decision_answer *a = at(answers, stride, i);
        DecisionAnswer answer;
        answer.id = str(field(a, &sharplight_decision_answer::id, static_cast<const char *>(nullptr)));
        answer.kind = static_cast<QuestionKind>(field(a, &sharplight_decision_answer::kind));
        answer.choice = opt(field(a, &sharplight_decision_answer::choice, static_cast<const char *>(nullptr)));
        answer.score = not_nan(field(a, &sharplight_decision_answer::score, double(NAN)));
        answer.confidence = not_nan(field(a, &sharplight_decision_answer::confidence, double(NAN)));
        answer.probability_true = not_nan(field(a, &sharplight_decision_answer::probability_true, double(NAN)));
        size_t n = field(a, &sharplight_decision_answer::option_count);
        const char *const *keys = field(a, &sharplight_decision_answer::option_keys, static_cast<const char *const *>(nullptr));
        const double *probabilities = field(a, &sharplight_decision_answer::probabilities, static_cast<const double *>(nullptr));
        for (size_t j = 0; keys != nullptr && probabilities != nullptr && j < n; ++j) {
            answer.probabilities.emplace_back(str(keys[j]), probabilities[j]);
        }
        out.answers.push_back(std::move(answer));
    }
    return out;
}

} // namespace detail

} // namespace sharplight
