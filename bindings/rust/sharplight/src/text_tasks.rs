//! The other text tasks and time series: multi-vector and sparse embeddings, zero-shot and token classification, entity extraction,
//! span scoring, typed decisions, forecasting (docs/c-api.md, "Multi-vector and sparse embeddings", "Zero-shot classification",
//! "Entities", "Span scoring", "Typed decisions", "Time series").
use std::ops::Range;
use std::ptr;

use sharplight_sys as sys;

use crate::error::{check, Error, Result, Status};
use crate::image::{images_ptr, raw_images, Image};
use crate::output::{Buffers, Output};
use crate::tasks::{cancel_ptr, read_classifications, TextClassification};
use crate::util::{self, field, Arena, Owned};
use crate::{Cancellation, Model};

pub(crate) fn embed_flags(query: bool, document: bool, no_truncate: bool) -> u32 {
    let mut flags = 0;
    if query {
        flags |= sys::SHARPLIGHT_EMBED_QUERY;
    }
    if document {
        flags |= sys::SHARPLIGHT_EMBED_DOCUMENT;
    }
    if no_truncate {
        flags |= sys::SHARPLIGHT_EMBED_NO_TRUNCATE;
    }
    flags
}

/// NaN (a value that does not apply) as `None`.
fn optional(value: f64) -> Option<f64> {
    if value.is_nan() {
        None
    } else {
        Some(value)
    }
}

// ---- Multi-vector embeddings -------------------------------------------------------------------------------------------------------

/// Options of [`Model::embed_multi_vector`].
#[derive(Debug, Clone, Default)]
pub struct MultiVectorOptions {
    /// Embed the texts as queries (ColBERT's query marker and length).
    pub query: bool,
    /// Embed the texts as documents.
    pub document: bool,
    /// A text longer than the model's sequence length is an error instead of being cut.
    pub no_truncate: bool,
    pub cancellation: Option<Cancellation>,
}

/// The result of [`Model::embed_multi_vector`]: one vector per token of each text.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiVectorEmbeddings {
    /// Floats per vector.
    pub dimensions: usize,
    /// `count + 1` row offsets: the vectors of text i are rows `offsets[i] .. offsets[i + 1]`.
    pub offsets: Vec<usize>,
    /// `offsets[count] * dimensions` floats, row-major.
    pub values: Vec<f32>,
    /// The token id of each row, -1 where the model does not report it.
    pub token_ids: Vec<i32>,
    /// Tokens of each text (after truncation).
    pub token_counts: Vec<i32>,
    pub total_tokens: u64,
    pub total_ms: f64,
}

impl MultiVectorEmbeddings {
    /// Texts.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Vectors of all texts.
    pub fn rows_total(&self) -> usize {
        self.offsets.last().copied().unwrap_or(0)
    }

    /// Vectors of text `index`.
    pub fn rows(&self, index: usize) -> usize {
        self.offsets[index + 1] - self.offsets[index]
    }

    /// The vectors of text `index`: `rows(index) * dimensions` floats, row-major.
    pub fn get(&self, index: usize) -> Option<&[f32]> {
        if index >= self.len() {
            return None;
        }
        self.values.get(self.offsets[index] * self.dimensions..self.offsets[index + 1] * self.dimensions)
    }

    /// The vectors of text `index`, one slice per row.
    pub fn vectors(&self, index: usize) -> impl Iterator<Item = &[f32]> {
        self.get(index).unwrap_or(&[]).chunks(self.dimensions.max(1))
    }

    /// MaxSim (late interaction) of text `query` of these embeddings against text `document` of `documents`: the sum over the query's
    /// vectors of the best dot product with any of the document's.
    pub fn max_sim(&self, query: usize, documents: &MultiVectorEmbeddings, document: usize) -> f32 {
        assert_eq!(self.dimensions, documents.dimensions, "embeddings of one model");
        max_sim(self.get(query).unwrap_or(&[]), documents.get(document).unwrap_or(&[]), self.dimensions)
    }
}

/// MaxSim of a query's vectors against a document's (row-major, `dimensions` floats each): the sum over query rows of the best dot
/// product with any document row; 0 when either has no rows.
pub fn max_sim(query: &[f32], document: &[f32], dimensions: usize) -> f32 {
    if dimensions == 0 || document.is_empty() {
        return 0.0;
    }
    query
        .chunks_exact(dimensions)
        .map(|q| {
            document.chunks_exact(dimensions).map(|d| q.iter().zip(d).map(|(a, b)| a * b).sum::<f32>()).fold(f32::NEG_INFINITY, f32::max)
        })
        .sum()
}

// ---- Sparse embeddings -------------------------------------------------------------------------------------------------------------

/// Options of [`Model::embed_sparse`].
#[derive(Debug, Clone, Default)]
pub struct SparseEmbeddingOptions {
    pub query: bool,
    pub document: bool,
    pub no_truncate: bool,
    /// Keep the n largest weights per text; 0 = every non-zero weight.
    pub max_entries: i32,
    pub cancellation: Option<Cancellation>,
}

/// One sparse vector: vocabulary ids (ascending) with their non-zero weights.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SparseVector {
    pub indices: Vec<i32>,
    pub weights: Vec<f32>,
    /// Tokens of the text (after truncation).
    pub token_count: i32,
}

impl SparseVector {
    /// Entries.
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// The dot product over shared indices (the score of a query against a document).
    pub fn dot(&self, other: &SparseVector) -> f32 {
        let (mut i, mut j, mut sum) = (0, 0, 0.0);
        while i < self.indices.len() && j < other.indices.len() {
            match self.indices[i].cmp(&other.indices[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    sum += self.weights[i] * other.weights[j];
                    i += 1;
                    j += 1;
                }
            }
        }
        sum
    }
}

/// The result of [`Model::embed_sparse`].
#[derive(Debug, Clone, PartialEq)]
pub struct SparseEmbeddings {
    /// The range of the indices.
    pub vocabulary_size: u32,
    /// One per text, in order.
    pub vectors: Vec<SparseVector>,
    pub total_tokens: u64,
    pub total_ms: f64,
}

// ---- Zero-shot classification ------------------------------------------------------------------------------------------------------

/// Options of [`Model::classify_zero_shot`].
#[derive(Debug, Clone, Default)]
pub struct ZeroShotOptions {
    /// Score each label on its own (entailment vs contradiction) instead of a softmax over the labels.
    pub multi_label: bool,
    pub no_truncate: bool,
    /// The hypothesis of each label, "{}" standing for the label; `None` = "This example is {}.".
    pub hypothesis_template: Option<String>,
    pub cancellation: Option<Cancellation>,
}

// ---- Entities ----------------------------------------------------------------------------------------------------------------------

/// One labelled piece of an input text. `start` / `end` are **byte** offsets into the UTF-8 text, so `&text[e.start..e.end]` is the
/// entity (Rust strings index bytes; the Python package converts them to characters). [`Entity::char_range`] gives character offsets.
#[derive(Debug, Clone, PartialEq)]
pub struct Entity {
    /// Entity extraction: the type as given; token classification: the type ("PER"), or the token's tag ("B-PER") with
    /// [`Aggregation::None`].
    pub label: String,
    /// The covered text.
    pub text: String,
    /// The first byte.
    pub start: usize,
    /// The byte after the last one.
    pub end: usize,
    /// The label's probability.
    pub score: f32,
    /// Token classification: the position of the (first) token, special tokens not counted; `None` for entity extraction.
    pub token_index: Option<usize>,
}

impl Entity {
    /// The byte range (`start..end`).
    pub fn range(&self) -> Range<usize> {
        self.start..self.end
    }

    /// The range in characters (`char`s) of `text`, the input text the entity was found in.
    pub fn char_range(&self, text: &str) -> Range<usize> {
        let start = text.get(..self.start).map_or(0, |s| s.chars().count());
        start..start + text.get(self.start..self.end).map_or(0, |s| s.chars().count())
    }
}

/// The entities of one text, in text order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextEntities {
    pub entities: Vec<Entity>,
    pub token_count: i32,
}

/// How token classification merges tokens into entities.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Aggregation {
    /// [`Aggregation::Simple`].
    #[default]
    Default,
    /// One entry per token, labelled with its tag.
    None,
    /// Adjacent tokens of one entity (B- then I- tags) merge; scores averaged.
    Simple,
    /// Words take the label of their first token, then merge.
    First,
    /// Words take the label of their tokens' averaged scores, then merge.
    Average,
    /// Words take the label of their best-scoring token, then merge.
    Max,
}

impl Aggregation {
    fn raw(self) -> u32 {
        match self {
            Aggregation::Default => sys::SHARPLIGHT_AGGREGATION_DEFAULT,
            Aggregation::None => sys::SHARPLIGHT_AGGREGATION_NONE,
            Aggregation::Simple => sys::SHARPLIGHT_AGGREGATION_SIMPLE,
            Aggregation::First => sys::SHARPLIGHT_AGGREGATION_FIRST,
            Aggregation::Average => sys::SHARPLIGHT_AGGREGATION_AVERAGE,
            Aggregation::Max => sys::SHARPLIGHT_AGGREGATION_MAX,
        }
    }
}

/// Options of [`Model::classify_tokens`].
#[derive(Debug, Clone, Default)]
pub struct TokenClassificationOptions {
    pub aggregation: Aggregation,
    /// Labels (after aggregation) left out of the result; `None` = `["O"]` (the outside tag), `Some(vec![])` = none.
    pub ignore_labels: Option<Vec<String>>,
    pub cancellation: Option<Cancellation>,
}

/// Options of [`Model::extract_entities`].
#[derive(Debug, Clone, Default)]
pub struct EntityOptions {
    /// A span may lie inside a kept one (never partly overlap it); default: no two kept spans overlap.
    pub nested: bool,
    /// The same span may be kept with several types.
    pub multi_label: bool,
    /// Spans whose probability is not above it are dropped, 0..1; 0 = 0.5.
    pub threshold: f32,
    pub cancellation: Option<Cancellation>,
}

fn read_entities(r: Owned<sys::sharplight_entity_result>) -> Vec<TextEntities> {
    let p = r.ptr as *const sys::sharplight_entity_result;
    type T = sys::sharplight_entity_result;
    type X = sys::sharplight_text_entities;
    type E = sys::sharplight_entity;
    let stride = field!(p, T, text_size);
    let count = field!(p, T, text_count);
    let texts = field!(p, T, texts, ptr::null());
    if texts.is_null() {
        return Vec::new();
    }
    // SAFETY: the strided arrays and strings of the result.
    unsafe {
        (0..count)
            .map(|i| {
                let t = sys::at(texts, stride, i);
                let entity_stride = field!(t, X, entity_size);
                let entities = field!(t, X, entities, ptr::null());
                let entity_count = if entities.is_null() { 0 } else { field!(t, X, entity_count) };
                TextEntities {
                    entities: (0..entity_count)
                        .map(|j| {
                            let e = sys::at(entities, entity_stride, j);
                            let token_index = field!(e, E, token_index, -1);
                            Entity {
                                label: util::string(field!(e, E, label, ptr::null())),
                                text: util::string(field!(e, E, text, ptr::null())),
                                start: field!(e, E, start),
                                end: field!(e, E, end),
                                score: field!(e, E, score),
                                token_index: usize::try_from(token_index).ok(),
                            }
                        })
                        .collect(),
                    token_count: field!(t, X, token_count),
                }
            })
            .collect()
    }
}

// ---- Span scoring ------------------------------------------------------------------------------------------------------------------

/// The kind of a question (span scoring and decisions).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum QuestionKind {
    /// Pick one of several options.
    #[default]
    Choice,
    /// Yes / no.
    Binary,
    /// A rating.
    Score,
}

impl QuestionKind {
    fn raw(self) -> u32 {
        match self {
            QuestionKind::Choice => sys::SHARPLIGHT_QUESTION_CHOICE,
            QuestionKind::Binary => sys::SHARPLIGHT_QUESTION_BINARY,
            QuestionKind::Score => sys::SHARPLIGHT_QUESTION_SCORE,
        }
    }

    fn from_raw(raw: u32) -> QuestionKind {
        match raw {
            x if x == sys::SHARPLIGHT_QUESTION_BINARY => QuestionKind::Binary,
            x if x == sys::SHARPLIGHT_QUESTION_SCORE => QuestionKind::Score,
            _ => QuestionKind::Choice,
        }
    }
}

/// What a prompt segment is.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SegmentRole {
    /// Context, instructions, markup.
    #[default]
    Text,
    /// A question span: its options are scored for it.
    Question,
    /// An option span.
    Option,
    /// The model's image markers (Clef): each image placeholder takes the next of the options' images.
    Media,
}

impl SegmentRole {
    fn raw(self) -> u32 {
        match self {
            SegmentRole::Text => sys::SHARPLIGHT_SEGMENT_TEXT,
            SegmentRole::Question => sys::SHARPLIGHT_SEGMENT_QUESTION,
            SegmentRole::Option => sys::SHARPLIGHT_SEGMENT_OPTION,
            SegmentRole::Media => sys::SHARPLIGHT_SEGMENT_MEDIA,
        }
    }
}

/// One piece of a span scoring prompt, in the model's prompt format; each is tokenized on its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub role: SegmentRole,
    /// Question segments only.
    pub kind: QuestionKind,
}

impl Segment {
    /// Context, instructions, markup.
    pub fn text(text: impl Into<String>) -> Segment {
        Segment { text: text.into(), role: SegmentRole::Text, kind: QuestionKind::Choice }
    }

    /// A question span of `kind`.
    pub fn question(text: impl Into<String>, kind: QuestionKind) -> Segment {
        Segment { text: text.into(), role: SegmentRole::Question, kind }
    }

    /// An option span (of the last question before it, or of the first after it).
    pub fn option(text: impl Into<String>) -> Segment {
        Segment { text: text.into(), role: SegmentRole::Option, kind: QuestionKind::Choice }
    }

    /// Image markers.
    pub fn media(text: impl Into<String>) -> Segment {
        Segment { text: text.into(), role: SegmentRole::Media, kind: QuestionKind::Choice }
    }
}

impl From<&str> for Segment {
    fn from(text: &str) -> Segment {
        Segment::text(text)
    }
}

/// Options of [`Model::score_spans`].
#[derive(Debug, Clone, Default)]
pub struct SpanScoringOptions {
    /// Special-token text in the segments stays plain text instead of becoming special tokens.
    pub no_special_tokens: bool,
    /// Images in placeholder order (media segments; models that score images: Clef with its vision tower), at most 8.
    pub images: Vec<Image>,
    pub cancellation: Option<Cancellation>,
}

/// The result of [`Model::score_spans`]: one entry per option segment, in prompt order.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanScores {
    /// Raw scores (logits).
    pub scores: Vec<f32>,
    /// Softmax of the scores over the options of each question.
    pub probabilities: Vec<f32>,
    /// The question (0-based, in prompt order) each option belongs to.
    pub option_questions: Vec<i32>,
    /// The best option of each question (an index into the option lists).
    pub best_options: Vec<i32>,
    /// Tokens of the prompt.
    pub token_count: i32,
    pub total_ms: f64,
}

// ---- Typed decisions ---------------------------------------------------------------------------------------------------------------

/// The prompt format of typed decisions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DecisionFormat {
    /// The model's own, from its span head type.
    #[default]
    Model,
    /// Clef: every question in one prompt; takes images.
    Clef,
    /// vLLM Decision 2.0: one prompt per question; text only.
    Decision2,
}

/// An option of a decision question.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionOption {
    /// Choice: the option's key (unique); yes/no: "true" or "false"; score: ignored (level i has key "i").
    pub key: String,
    /// JSON with [`DecisionOptions::json`].
    pub description: Option<String>,
}

/// A typed question about the state ([`Model::decide`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Question {
    /// Unique; names the answer.
    pub id: String,
    pub kind: QuestionKind,
    /// Required, not empty; JSON with [`DecisionOptions::json`].
    pub instructions: String,
    /// Choice: the options; score: the levels, lowest first (2 to 10); yes/no: optional descriptions of "true" / "false".
    pub options: Vec<DecisionOption>,
}

impl Question {
    /// Pick one of `options`: (key, description) pairs.
    pub fn choice<K: Into<String>, D: Into<String>>(
        id: impl Into<String>,
        instructions: impl Into<String>,
        options: impl IntoIterator<Item = (K, D)>,
    ) -> Question {
        Question {
            id: id.into(),
            kind: QuestionKind::Choice,
            instructions: instructions.into(),
            options: options.into_iter().map(|(k, d)| DecisionOption { key: k.into(), description: Some(d.into()) }).collect(),
        }
    }

    /// A rating over `levels` (their descriptions, lowest first; level i has key "i").
    pub fn score<D: Into<String>>(id: impl Into<String>, instructions: impl Into<String>, levels: impl IntoIterator<Item = D>) -> Question {
        Question {
            id: id.into(),
            kind: QuestionKind::Score,
            instructions: instructions.into(),
            options: levels
                .into_iter()
                .enumerate()
                .map(|(i, d)| DecisionOption { key: i.to_string(), description: Some(d.into()) })
                .collect(),
        }
    }

    /// Yes / no.
    pub fn binary(id: impl Into<String>, instructions: impl Into<String>) -> Question {
        Question { id: id.into(), kind: QuestionKind::Binary, instructions: instructions.into(), options: Vec::new() }
    }
}

/// Options of [`Model::decide`].
#[derive(Debug, Clone, Default)]
pub struct DecisionOptions {
    /// The state, instructions and descriptions are JSON text (an object, an array, a "string", ...) instead of plain text, as in a
    /// /v1/systemone request.
    pub json: bool,
    /// Special-token text in the values stays plain text instead of becoming special tokens.
    pub no_special_tokens: bool,
    pub format: DecisionFormat,
    /// Images of the state (Clef with its vision tower), at most 8.
    pub images: Vec<Image>,
    pub cancellation: Option<Cancellation>,
}

/// The answer to one question. Values that do not apply to the question's kind are `None`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionAnswer {
    /// The question's id.
    pub id: String,
    pub kind: QuestionKind,
    /// Choice: the most probable key.
    pub choice: Option<String>,
    /// Score: the expected level (0 = the first level).
    pub score: Option<f64>,
    /// Choice / score: 0 (no idea) to 1.
    pub confidence: Option<f64>,
    /// Yes/no: the probability of "true".
    pub probability_true: Option<f64>,
    /// (key, calibrated probability) in the model's order, summing to 1 (Clef sorts a choice by key; yes/no keys are "true" / "false";
    /// score keys "0", "1", ...).
    pub probabilities: Vec<(String, f64)>,
}

impl DecisionAnswer {
    /// The probability of option `key`.
    pub fn probability(&self, key: &str) -> Option<f64> {
        self.probabilities.iter().find(|(k, _)| k == key).map(|(_, p)| *p)
    }
}

/// The result of [`Model::decide`]: one answer per question, in question order.
#[derive(Debug, Clone, PartialEq)]
pub struct Decisions {
    pub answers: Vec<DecisionAnswer>,
    /// Tokens of all prompts (image rows included).
    pub input_tokens: i32,
    pub total_ms: f64,
}

impl Decisions {
    /// The answer to question `id`.
    pub fn get(&self, id: &str) -> Option<&DecisionAnswer> {
        self.answers.iter().find(|a| a.id == id)
    }
}

// ---- Time series -------------------------------------------------------------------------------------------------------------------

/// A covariate of a joint forecast (models that take covariates: Chronos-2, Moirai): a related series that is not forecast itself.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Covariate {
    /// `None` = `covariate_<i>`.
    pub name: Option<String>,
    /// As long as the series' histories and aligned with them; NaN = missing.
    pub history: Vec<f32>,
    /// Known-future covariates: one value per forecast step (NaN = unknown); `None` for a past-only covariate.
    pub future: Option<Vec<f32>>,
}

/// Options of [`Model::forecast`]; 0 / `None` = the model's default.
#[derive(Debug, Clone, Default)]
pub struct ForecastOptions {
    /// Steps to forecast.
    pub horizon: i32,
    /// Levels in (0, 1); empty = the model's own.
    pub quantile_levels: Vec<f32>,
    /// The series are the targets of one multivariate forecast (aligned, of one length) that see each other (Chronos-2, Moirai).
    /// Implied by covariates.
    pub joint: bool,
    /// Covariates of the joint forecast.
    pub covariates: Vec<Covariate>,
    /// Models with several patch sizes (Moirai 1.x) pick the one of the lowest validation loss.
    pub auto_patch: bool,
    /// Reproducible sampling models (Chronos T5).
    pub seed: Option<u64>,
    /// Sample paths of sampling models.
    pub samples: i32,
    /// Sampling temperature (> 0).
    pub temperature: f32,
    pub top_k: i32,
    pub patch_size: i32,
    pub cancellation: Option<Cancellation>,
}

/// The forecast of one series.
#[derive(Debug, Clone, PartialEq)]
pub struct Forecast {
    /// Forecast steps.
    pub horizon: usize,
    /// The quantile levels, ascending.
    pub quantile_levels: Vec<f32>,
    /// One forecast of `horizon` steps per level.
    pub quantiles: Vec<Vec<f32>>,
    /// The point forecast (the median for quantile models).
    pub mean: Vec<f32>,
}

impl Forecast {
    /// The forecast of the quantile level nearest to `level` (within 1e-4).
    pub fn quantile(&self, level: f32) -> Option<&[f32]> {
        self.quantile_levels.iter().position(|&l| (l - level).abs() < 1e-4).map(|i| self.quantiles[i].as_slice())
    }
}

/// The result of [`Model::forecast`]: one forecast per series, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct Forecasts {
    pub forecasts: Vec<Forecast>,
    pub total_ms: f64,
}

/// A multi-vector result without its vectors.
fn read_multi_vector(r: &Owned<sys::sharplight_multi_vector_result>) -> MultiVectorEmbeddings {
    let p = r.ptr as *const sys::sharplight_multi_vector_result;
    type T = sys::sharplight_multi_vector_result;
    let count = field!(p, T, count);
    // SAFETY: arrays of the result with their sizes (offsets first: it gives the row count).
    unsafe {
        let offsets = util::slice(field!(p, T, offsets, ptr::null()), count + 1);
        let rows = offsets.last().copied().unwrap_or(0);
        MultiVectorEmbeddings {
            dimensions: field!(p, T, dimensions) as usize,
            values: Vec::new(),
            token_ids: util::slice(field!(p, T, token_ids, ptr::null()), rows),
            token_counts: util::slice(field!(p, T, token_counts, ptr::null()), count),
            offsets: if offsets.is_empty() { vec![0] } else { offsets },
            total_tokens: field!(p, T, total_tokens),
            total_ms: field!(p, T, total_ms),
        }
    }
}

// ---- The calls ---------------------------------------------------------------------------------------------------------------------

impl Model {
    /// Embeds texts as one vector per token on a late-interaction model (ColBERT; task "multi-vector-embedding"). Score a query against
    /// a document with [`MultiVectorEmbeddings::max_sim`].
    pub fn embed_multi_vector<S: AsRef<str>>(&self, texts: &[S], options: &MultiVectorOptions) -> Result<MultiVectorEmbeddings> {
        let buffers = Buffers::default();
        let output = buffers.raw();
        let r = self.multi_vector_raw(texts, options, &output)?;
        let mut e = read_multi_vector(&r);
        // SAFETY: rows * dimensions floats.
        e.values = unsafe {
            buffers.take(
                field!(r.ptr as *const sys::sharplight_multi_vector_result, sys::sharplight_multi_vector_result, vectors, ptr::null()),
                e.rows_total() * e.dimensions,
            )
        };
        Ok(e)
    }

    /// Embeds texts as one vector per token into `out` (see [`crate::Output`]): the vectors go straight into the caller's buffer; the
    /// result's `values` stays empty (`offsets` index rows of `out`).
    pub fn embed_multi_vector_into<S: AsRef<str>>(
        &self,
        texts: &[S],
        options: &MultiVectorOptions,
        out: &mut Output<'_>,
    ) -> Result<MultiVectorEmbeddings> {
        let output = out.begin();
        let r = out.end(self.multi_vector_raw(texts, options, &output))?;
        let e = read_multi_vector(&r);
        // SAFETY: rows * dimensions floats.
        unsafe {
            out.settle(
                field!(r.ptr as *const sys::sharplight_multi_vector_result, sys::sharplight_multi_vector_result, vectors, ptr::null()),
                e.rows_total() * e.dimensions,
            )?
        };
        Ok(e)
    }

    fn multi_vector_raw<S: AsRef<str>>(
        &self,
        texts: &[S],
        options: &MultiVectorOptions,
        output: *const sys::sharplight_output_allocator,
    ) -> Result<Owned<sys::sharplight_multi_vector_result>> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let list = arena.strs(texts)?;
        let raw = sys::sharplight_multi_vector_options {
            struct_size: std::mem::size_of::<sys::sharplight_multi_vector_options>() as u32,
            flags: embed_flags(options.query, options.document, options.no_truncate),
            cancellation: cancel_ptr(&options.cancellation),
            output,
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_embed_multi_vector(self.ptr(), list, texts.len(), &raw, &mut result, e) })?;
        Owned::new(lib, result)
    }

    /// Embeds texts as sparse vocabulary-weight vectors on a learned-sparse model (SPLADE; task "sparse-embedding"). Score with
    /// [`SparseVector::dot`].
    pub fn embed_sparse<S: AsRef<str>>(&self, texts: &[S], options: &SparseEmbeddingOptions) -> Result<SparseEmbeddings> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let list = arena.strs(texts)?;
        let raw = sys::sharplight_sparse_embedding_options {
            struct_size: std::mem::size_of::<sys::sharplight_sparse_embedding_options>() as u32,
            flags: embed_flags(options.query, options.document, options.no_truncate),
            cancellation: cancel_ptr(&options.cancellation),
            max_entries: options.max_entries,
            reserved: 0,
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_embed_sparse(self.ptr(), list, texts.len(), &raw, &mut result, e) })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_sparse_embedding_result;
        type T = sys::sharplight_sparse_embedding_result;
        let count = field!(p, T, count);
        // SAFETY: arrays of the result with their sizes.
        unsafe {
            let offsets = util::slice(field!(p, T, offsets, ptr::null()), count + 1);
            let entries = offsets.last().copied().unwrap_or(0);
            let indices = util::slice(field!(p, T, indices, ptr::null()), entries);
            let weights = util::slice(field!(p, T, weights, ptr::null()), entries);
            let token_counts = util::slice(field!(p, T, token_counts, ptr::null()), count);
            Ok(SparseEmbeddings {
                vocabulary_size: field!(p, T, vocabulary_size),
                vectors: (0..count.min(offsets.len().saturating_sub(1)))
                    .map(|i| SparseVector {
                        indices: indices[offsets[i]..offsets[i + 1]].to_vec(),
                        weights: weights[offsets[i]..offsets[i + 1]].to_vec(),
                        token_count: token_counts.get(i).copied().unwrap_or(0),
                    })
                    .collect(),
                total_tokens: field!(p, T, total_tokens),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    /// Classifies texts into candidate labels of the caller's choosing on an NLI model (task "zero-shot-classification"): per text every
    /// label, best first, its [`crate::LabelScore::index`] the label's position in `labels`.
    pub fn classify_zero_shot<S: AsRef<str>, L: AsRef<str>>(
        &self,
        texts: &[S],
        labels: &[L],
        options: &ZeroShotOptions,
    ) -> Result<Vec<TextClassification>> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let list = arena.strs(texts)?;
        let label_list = arena.strs(labels)?;
        let mut flags = 0;
        if options.multi_label {
            flags |= sys::SHARPLIGHT_ZERO_SHOT_MULTI_LABEL;
        }
        if options.no_truncate {
            flags |= sys::SHARPLIGHT_ZERO_SHOT_NO_TRUNCATE;
        }
        let raw = sys::sharplight_zero_shot_options {
            struct_size: std::mem::size_of::<sys::sharplight_zero_shot_options>() as u32,
            flags,
            hypothesis_template: arena.opt(options.hypothesis_template.as_deref())?,
            cancellation: cancel_ptr(&options.cancellation),
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe {
            lib.sharplight_model_classify_zero_shot(self.ptr(), list, texts.len(), label_list, labels.len(), &raw, &mut result, e)
        })?;
        read_classifications(Owned::new(lib, result)?)
    }

    /// Tags the tokens of texts on a token classification model (NER, POS; task "token-classification"). Offsets are bytes
    /// ([`Entity`]).
    pub fn classify_tokens<S: AsRef<str>>(&self, texts: &[S], options: &TokenClassificationOptions) -> Result<Vec<TextEntities>> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let list = arena.strs(texts)?;
        let (ignore, ignore_count) = match &options.ignore_labels {
            None => (ptr::null(), 0),
            Some(labels) if labels.is_empty() => {
                // Non-NULL with count 0 = ignore nothing.
                static NONE: [usize; 1] = [0];
                (NONE.as_ptr().cast(), 0)
            }
            Some(labels) => (arena.strs(labels)?, labels.len()),
        };
        let raw = sys::sharplight_token_classification_options {
            struct_size: std::mem::size_of::<sys::sharplight_token_classification_options>() as u32,
            aggregation: options.aggregation.raw(),
            cancellation: cancel_ptr(&options.cancellation),
            ignore_labels: ignore,
            ignore_label_count: ignore_count,
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_classify_tokens(self.ptr(), list, texts.len(), &raw, &mut result, e) })?;
        Ok(read_entities(Owned::new(lib, result)?))
    }

    /// Finds entities of types of the caller's choosing (e.g. "person", "company") on an open-type entity model (GLiNER; task
    /// "entity-extraction"). Offsets are bytes ([`Entity`]).
    pub fn extract_entities<S: AsRef<str>, L: AsRef<str>>(
        &self,
        texts: &[S],
        labels: &[L],
        options: &EntityOptions,
    ) -> Result<Vec<TextEntities>> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let list = arena.strs(texts)?;
        let label_list = arena.strs(labels)?;
        let mut flags = 0;
        if options.nested {
            flags |= sys::SHARPLIGHT_ENTITIES_NESTED;
        }
        if options.multi_label {
            flags |= sys::SHARPLIGHT_ENTITIES_MULTI_LABEL;
        }
        let raw = sys::sharplight_entity_options {
            struct_size: std::mem::size_of::<sys::sharplight_entity_options>() as u32,
            flags,
            cancellation: cancel_ptr(&options.cancellation),
            threshold: options.threshold,
            reserved: 0,
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe {
            lib.sharplight_model_extract_entities(self.ptr(), list, texts.len(), label_list, labels.len(), &raw, &mut result, e)
        })?;
        Ok(read_entities(Owned::new(lib, result)?))
    }

    /// Scores the options of one prompt in one forward pass on a decision model (task "span-scoring"). An option belongs to the last
    /// question before it (or the first after it). Calls of several threads are served one after the other.
    pub fn score_spans(&self, segments: &[Segment], options: &SpanScoringOptions) -> Result<SpanScores> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let mut raw_segments = Vec::with_capacity(segments.len());
        for s in segments {
            raw_segments.push(sys::sharplight_prompt_segment { text: arena.str(&s.text)?, role: s.role.raw(), kind: s.kind.raw() });
        }
        let images = raw_images(&options.images)?;
        let raw = sys::sharplight_span_scoring_options {
            struct_size: std::mem::size_of::<sys::sharplight_span_scoring_options>() as u32,
            flags: if options.no_special_tokens { sys::SHARPLIGHT_SPANS_NO_SPECIAL_TOKENS } else { 0 },
            cancellation: cancel_ptr(&options.cancellation),
            images: images_ptr(&images),
            image_count: images.len(),
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe {
            lib.sharplight_model_score_spans(self.ptr(), raw_segments.as_ptr(), raw_segments.len(), &raw, &mut result, e)
        })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_span_scoring_result;
        type T = sys::sharplight_span_scoring_result;
        let options_count = field!(p, T, option_count);
        let questions = field!(p, T, question_count) as usize;
        // SAFETY: arrays of the result with their sizes.
        unsafe {
            Ok(SpanScores {
                scores: util::slice(field!(p, T, scores, ptr::null()), options_count),
                probabilities: util::slice(field!(p, T, probabilities, ptr::null()), options_count),
                option_questions: util::slice(field!(p, T, option_questions, ptr::null()), options_count),
                best_options: util::slice(field!(p, T, best_options, ptr::null()), questions),
                token_count: field!(p, T, token_count),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    /// Answers typed questions about `state` on a decision model (task "span-scoring"; the server's /v1/systemone): the library writes
    /// the prompts in the model's format, scores them and calibrates the probabilities. [`Status::InvalidArgument`] for an invalid
    /// request (the message names the question: `questions.<id>: ...`).
    pub fn decide(&self, state: &str, questions: &[Question], options: &DecisionOptions) -> Result<Decisions> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let mut option_lists = Vec::with_capacity(questions.len());
        for q in questions {
            let mut list = Vec::with_capacity(q.options.len());
            for o in &q.options {
                list.push(sys::sharplight_decision_option { key: arena.str(&o.key)?, description: arena.opt(o.description.as_deref())? });
            }
            option_lists.push(list);
        }
        let mut raw_questions = Vec::with_capacity(questions.len());
        for (q, list) in questions.iter().zip(&option_lists) {
            raw_questions.push(sys::sharplight_decision_question {
                id: arena.str(&q.id)?,
                kind: q.kind.raw(),
                reserved: 0,
                instructions: arena.str(&q.instructions)?,
                options: if list.is_empty() { ptr::null() } else { list.as_ptr() },
                option_count: list.len(),
            });
        }
        let images = raw_images(&options.images)?;
        let mut flags = 0;
        if options.json {
            flags |= sys::SHARPLIGHT_DECISION_JSON;
        }
        if options.no_special_tokens {
            flags |= sys::SHARPLIGHT_DECISION_NO_SPECIAL_TOKENS;
        }
        let raw = sys::sharplight_decision_options {
            struct_size: std::mem::size_of::<sys::sharplight_decision_options>() as u32,
            flags,
            format: (match options.format {
                DecisionFormat::Model => sys::SHARPLIGHT_DECISION_FORMAT_MODEL,
                DecisionFormat::Clef => sys::SHARPLIGHT_DECISION_FORMAT_CLEF,
                DecisionFormat::Decision2 => sys::SHARPLIGHT_DECISION_FORMAT_DECISION2,
            }),
            reserved: 0,
            cancellation: cancel_ptr(&options.cancellation),
            images: images_ptr(&images),
            image_count: images.len(),
        };
        let state = arena.str(state)?;
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe {
            lib.sharplight_model_decide(self.ptr(), state, raw_questions.as_ptr(), raw_questions.len(), &raw, &mut result, e)
        })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_decision_result;
        type T = sys::sharplight_decision_result;
        type A = sys::sharplight_decision_answer;
        let stride = field!(p, T, answer_size);
        let count = field!(p, T, answer_count);
        let answers = field!(p, T, answers, ptr::null());
        // SAFETY: the strided answers, their arrays and strings.
        unsafe {
            Ok(Decisions {
                answers: if answers.is_null() {
                    Vec::new()
                } else {
                    (0..count)
                        .map(|i| {
                            let a = sys::at(answers, stride, i);
                            let n = field!(a, A, option_count);
                            let keys = util::strings(field!(a, A, option_keys, ptr::null()), n);
                            let probabilities = util::slice(field!(a, A, probabilities, ptr::null()), n);
                            DecisionAnswer {
                                id: util::string(field!(a, A, id, ptr::null())),
                                kind: QuestionKind::from_raw(field!(a, A, kind)),
                                choice: util::opt_string(field!(a, A, choice, ptr::null())),
                                score: optional(field!(a, A, score, f64::NAN)),
                                confidence: optional(field!(a, A, confidence, f64::NAN)),
                                probability_true: optional(field!(a, A, probability_true, f64::NAN)),
                                probabilities: keys.into_iter().zip(probabilities).collect(),
                            }
                        })
                        .collect()
                },
                input_tokens: field!(p, T, input_tokens),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    /// Forecasts series (oldest value first, NaN = missing) on a time series model (Chronos, Chronos-Bolt, Chronos-2, TimesFM, Moirai;
    /// task "time-series"). The series are independent and need not be aligned, unless [`ForecastOptions::joint`] or covariates make
    /// them one multivariate forecast.
    pub fn forecast<S: AsRef<[f32]>>(&self, series: &[S], options: &ForecastOptions) -> Result<Forecasts> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let raw_series: Vec<_> =
            series.iter().map(|s| sys::sharplight_series { values: s.as_ref().as_ptr(), length: s.as_ref().len() }).collect();
        let mut covariates = Vec::with_capacity(options.covariates.len());
        for c in &options.covariates {
            covariates.push(sys::sharplight_covariate {
                name: arena.opt(c.name.as_deref())?,
                history: c.history.as_ptr(),
                history_length: c.history.len(),
                future: c.future.as_ref().map_or(ptr::null(), |f| f.as_ptr()),
                future_length: c.future.as_ref().map_or(0, Vec::len),
            });
        }
        if options.quantile_levels.iter().any(|&l| !(l > 0.0 && l < 1.0)) {
            return Err(Error::new(Status::InvalidArgument, "quantile levels lie in (0, 1)"));
        }
        let mut flags = 0;
        if options.seed.is_some() {
            flags |= sys::SHARPLIGHT_FORECAST_SEED;
        }
        if options.auto_patch {
            flags |= sys::SHARPLIGHT_FORECAST_AUTO_PATCH;
        }
        if options.joint {
            flags |= sys::SHARPLIGHT_FORECAST_JOINT;
        }
        let raw = sys::sharplight_forecast_options {
            struct_size: std::mem::size_of::<sys::sharplight_forecast_options>() as u32,
            flags,
            cancellation: cancel_ptr(&options.cancellation),
            quantile_levels: if options.quantile_levels.is_empty() { ptr::null() } else { options.quantile_levels.as_ptr() },
            quantile_level_count: options.quantile_levels.len(),
            covariates: if covariates.is_empty() { ptr::null() } else { covariates.as_ptr() },
            covariate_count: covariates.len(),
            seed: options.seed.unwrap_or(0),
            horizon: options.horizon,
            samples: options.samples,
            temperature: options.temperature,
            top_k: options.top_k,
            patch_size: options.patch_size,
            reserved: 0,
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_forecast(self.ptr(), raw_series.as_ptr(), raw_series.len(), &raw, &mut result, e) })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_forecast_result;
        type T = sys::sharplight_forecast_result;
        type F = sys::sharplight_forecast;
        let stride = field!(p, T, forecast_size);
        let count = field!(p, T, count);
        let forecasts = field!(p, T, forecasts, ptr::null());
        // SAFETY: the strided forecasts and their arrays.
        unsafe {
            Ok(Forecasts {
                forecasts: if forecasts.is_null() {
                    Vec::new()
                } else {
                    (0..count)
                        .map(|i| {
                            let f = sys::at(forecasts, stride, i);
                            let horizon = field!(f, F, horizon) as usize;
                            let levels = util::slice(field!(f, F, quantile_levels, ptr::null()), field!(f, F, quantile_count));
                            let quantiles = util::slice(field!(f, F, quantiles, ptr::null()), levels.len() * horizon);
                            Forecast {
                                horizon,
                                quantiles: quantiles.chunks(horizon.max(1)).take(levels.len()).map(<[f32]>::to_vec).collect(),
                                quantile_levels: levels,
                                mean: util::slice(field!(f, F, mean, ptr::null()), horizon),
                            }
                        })
                        .collect()
                },
                total_ms: field!(p, T, total_ms),
            })
        }
    }
}
