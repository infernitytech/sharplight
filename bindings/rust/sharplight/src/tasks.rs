//! Task requests: transcription, embeddings, reranking, text classification, speech synthesis (docs/c-api.md, "Transcription",
//! "Embeddings", "Reranking", "Text classification", "Speech synthesis").
use std::ffi::c_void;
use std::ptr;

use sharplight_sys as sys;

use crate::chat::{audio_trampoline_for, AudioSink};
use crate::error::{check, Error, Result, Status};
use crate::util::{self, field, Arena, Owned, Panics};
use crate::{Cancellation, Model};

/// A piece of generated audio, valid during the callback only: `frames` frames of `channels` interleaved float samples (-1..1).
#[derive(Debug, Clone, Copy)]
pub struct AudioChunk<'a> {
    pub samples: &'a [f32],
    pub channels: u32,
    pub sample_rate: u32,
    /// From the start of the speech.
    pub start_ms: f64,
}

impl AudioChunk<'_> {
    /// # Safety
    /// `p` is a valid chunk, borrowed for the callback.
    pub(crate) unsafe fn read<'a>(p: *const sys::sharplight_audio_chunk) -> AudioChunk<'a> {
        type T = sys::sharplight_audio_chunk;
        let channels = field!(p, T, channels);
        let frames = field!(p, T, frames);
        let samples = field!(p, T, samples, ptr::null());
        AudioChunk {
            samples: if samples.is_null() || frames == 0 {
                &[]
            } else {
                std::slice::from_raw_parts(samples, frames * channels.max(1) as usize)
            },
            channels,
            sample_rate: field!(p, T, sample_rate),
            start_ms: field!(p, T, start_ms),
        }
    }

    /// Frames (samples per channel).
    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1) as usize
    }
}

/// Audio: interleaved float samples (-1..1).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u32,
}

impl Audio {
    /// Frames (samples per channel).
    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1) as usize
    }

    /// Length in milliseconds.
    pub fn duration_ms(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frames() as f64 * 1000.0 / self.sample_rate as f64
        }
    }
}

fn frames_of(samples: &[f32], channels: u32) -> Result<usize> {
    if channels == 0 {
        return Err(Error::new(Status::InvalidArgument, "audio needs at least one channel"));
    }
    Ok(samples.len() / channels as usize)
}

/// Options of [`Model::transcribe`].
#[derive(Debug, Clone, Default)]
pub struct TranscriptionOptions {
    /// ISO 639-1, e.g. "en"; `None` = detected.
    pub language: Option<String>,
    /// Words or spelling to prefer (models with prompts, e.g. Whisper).
    pub prompt: Option<String>,
    /// Translate into English (models that can).
    pub translate: bool,
    pub cancellation: Option<Cancellation>,
}

/// One segment of a transcription, in time order.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionSegment {
    pub start_ms: f64,
    pub end_ms: f64,
    /// Keeps the leading space that separates it from the previous segment.
    pub text: String,
    pub language: Option<String>,
    /// A label such as "0" for models that tell speakers apart.
    pub speaker: Option<String>,
}

/// The result of [`Model::transcribe`].
#[derive(Debug, Clone, PartialEq)]
pub struct Transcription {
    /// The segment texts concatenated.
    pub text: String,
    pub language: Option<String>,
    pub segments: Vec<TranscriptionSegment>,
    /// Length of the recording.
    pub duration_ms: f64,
    /// Waiting for other transcriptions of the model.
    pub wait_ms: f64,
    pub total_ms: f64,
}

/// Options of [`Model::embed`].
#[derive(Debug, Clone, Default)]
pub struct EmbeddingOptions {
    /// Embed the texts as search queries (the model's "query" prompt).
    pub query: bool,
    /// Embed the texts as documents (the model's "document" / "passage" prompt).
    pub document: bool,
    /// A text longer than the model's sequence length is an error instead of being cut.
    pub no_truncate: bool,
    /// The name of one of the model's prompts ([`crate::TaskInfo::prompts`]).
    pub prompt: Option<String>,
    /// Keep the first n dimensions (Matryoshka models), re-normalized; 0 = all.
    pub dimensions: i32,
    pub cancellation: Option<Cancellation>,
}

/// The result of [`Model::embed`]: one embedding per text.
#[derive(Debug, Clone, PartialEq)]
pub struct Embeddings {
    /// Floats per embedding.
    pub dimensions: usize,
    /// `count * dimensions` floats, embedding i at `i * dimensions`.
    pub values: Vec<f32>,
    /// Tokens of each text (after truncation).
    pub token_counts: Vec<i32>,
    pub total_tokens: u64,
    pub total_ms: f64,
}

impl Embeddings {
    /// Embeddings.
    pub fn len(&self) -> usize {
        self.token_counts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.token_counts.is_empty()
    }

    /// Embedding `index`.
    pub fn get(&self, index: usize) -> Option<&[f32]> {
        self.values.get(index * self.dimensions..(index + 1) * self.dimensions)
    }

    /// The embeddings in order.
    pub fn iter(&self) -> impl Iterator<Item = &[f32]> {
        self.values.chunks(self.dimensions.max(1)).take(self.len())
    }
}

/// Options of [`Model::rerank`].
#[derive(Debug, Clone, Default)]
pub struct RerankOptions {
    /// The task instruction of instruction-following rerankers (Qwen3-Reranker).
    pub instruction: Option<String>,
    /// A pair longer than the model's sequence length is an error instead of being cut.
    pub no_truncate: bool,
    pub cancellation: Option<Cancellation>,
}

/// The result of [`Model::rerank`], one entry per document in the order of the documents.
#[derive(Debug, Clone, PartialEq)]
pub struct Rerank {
    /// Relevance 0..1: higher = more relevant.
    pub scores: Vec<f32>,
    /// Raw scores before the sigmoid.
    pub logits: Vec<f32>,
    pub token_counts: Vec<i32>,
    pub total_tokens: u64,
    pub total_ms: f64,
}

impl Rerank {
    /// Document indices, most relevant first.
    pub fn ranking(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.scores.len()).collect();
        order.sort_by(|&a, &b| self.scores[b].total_cmp(&self.scores[a]));
        order
    }
}

/// Options of [`Model::classify_text`].
#[derive(Debug, Clone, Default)]
pub struct ClassificationOptions {
    /// The best k labels per text; 0 = every label.
    pub top_k: i32,
    /// A text longer than the model's sequence length is an error instead of being cut.
    pub no_truncate: bool,
    pub cancellation: Option<Cancellation>,
}

/// One label of a text's classification.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelScore {
    pub label: String,
    /// The label's index in the model's label list.
    pub index: i32,
    /// Probability (softmax, or sigmoid for multi-label models).
    pub score: f32,
    pub logit: f32,
}

/// The classification of one text: its labels, best first.
#[derive(Debug, Clone, PartialEq)]
pub struct TextClassification {
    pub labels: Vec<LabelScore>,
    pub token_count: i32,
}

impl TextClassification {
    /// The best label.
    pub fn label(&self) -> Option<&str> {
        self.labels.first().map(|l| l.label.as_str())
    }
}

/// Options of [`Model::synthesize_speech`].
#[derive(Debug, Clone, Default)]
pub struct SpeechOptions {
    /// One of the model's voices ([`crate::TaskInfo::voices`]); `None` = its default.
    pub voice: Option<String>,
    /// ISO 639-1; `None` = the model's default or detected.
    pub language: Option<String>,
    /// How to speak (emotion, dialect), for models that take instructions.
    pub instructions: Option<String>,
    /// A reference recording to clone the voice of (not together with `voice`).
    pub reference: Option<Audio>,
    /// What is said in the reference recording.
    pub reference_text: Option<String>,
    /// Reproducible sampling.
    pub seed: Option<u64>,
    /// Speaking rate, 0.25..4; 0 = 1.
    pub speed: f32,
    pub cancellation: Option<Cancellation>,
}

/// The result of [`Model::synthesize_speech`].
#[derive(Debug, Clone, PartialEq)]
pub struct Speech {
    pub audio: Audio,
    /// The voice that spoke, when the model names it.
    pub voice: Option<String>,
    pub duration_ms: f64,
    pub total_ms: f64,
}

struct SpeechSink<'a> {
    on_audio: Option<&'a mut dyn FnMut(&AudioChunk<'_>)>,
    panics: Panics,
}

impl AudioSink for SpeechSink<'_> {
    fn audio(&mut self, chunk: &AudioChunk<'_>) {
        let SpeechSink { on_audio, panics } = self;
        if let Some(f) = on_audio.as_mut() {
            panics.guard(|| f(chunk));
        }
    }
}

pub(crate) fn cancel_ptr(c: &Option<Cancellation>) -> *mut sys::sharplight_cancellation {
    c.as_ref().map_or(ptr::null_mut(), |c| c.ptr)
}

impl Model {
    /// Transcribes a whole recording (`channels` interleaved float samples at `sample_rate` Hz, any rate) on a speech recognition model
    /// (task "speech-recognition"). One transcription runs on a model at a time.
    pub fn transcribe(&self, samples: &[f32], sample_rate: u32, channels: u32, options: &TranscriptionOptions) -> Result<Transcription> {
        let lib = self.lib();
        let frames = frames_of(samples, channels)?;
        let mut arena = Arena::default();
        let raw = sys::sharplight_transcription_options {
            struct_size: std::mem::size_of::<sys::sharplight_transcription_options>() as u32,
            flags: if options.translate { sys::SHARPLIGHT_TRANSCRIBE_TRANSLATE } else { 0 },
            language: arena.opt(options.language.as_deref())?,
            prompt: arena.opt(options.prompt.as_deref())?,
            cancellation: cancel_ptr(&options.cancellation),
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe {
            lib.sharplight_model_transcribe(self.ptr(), samples.as_ptr(), frames, sample_rate, channels, &raw, &mut result, e)
        })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_transcription_result;
        type T = sys::sharplight_transcription_result;
        type S = sys::sharplight_transcription_segment;
        let stride = field!(p, T, segment_size);
        let count = field!(p, T, segment_count);
        let segments = field!(p, T, segments, ptr::null());
        // SAFETY: strings and the strided segment array of the result.
        unsafe {
            Ok(Transcription {
                text: util::string(field!(p, T, text, ptr::null())),
                language: util::opt_string(field!(p, T, language, ptr::null())),
                segments: if segments.is_null() {
                    Vec::new()
                } else {
                    (0..count)
                        .map(|i| {
                            let s = sys::at(segments, stride, i);
                            TranscriptionSegment {
                                start_ms: field!(s, S, start_ms),
                                end_ms: field!(s, S, end_ms),
                                text: util::string(field!(s, S, text, ptr::null())),
                                language: util::opt_string(field!(s, S, language, ptr::null())),
                                speaker: util::opt_string(field!(s, S, speaker, ptr::null())),
                            }
                        })
                        .collect()
                },
                duration_ms: field!(p, T, duration_ms),
                wait_ms: field!(p, T, wait_ms),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    /// Embeds texts on a text embedding model (task "text-embedding"); the texts of one call are batched.
    pub fn embed<S: AsRef<str>>(&self, texts: &[S], options: &EmbeddingOptions) -> Result<Embeddings> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let list = arena.strs(texts)?;
        let mut flags = 0;
        if options.query {
            flags |= sys::SHARPLIGHT_EMBED_QUERY;
        }
        if options.document {
            flags |= sys::SHARPLIGHT_EMBED_DOCUMENT;
        }
        if options.no_truncate {
            flags |= sys::SHARPLIGHT_EMBED_NO_TRUNCATE;
        }
        let raw = sys::sharplight_embedding_options {
            struct_size: std::mem::size_of::<sys::sharplight_embedding_options>() as u32,
            flags,
            prompt: arena.opt(options.prompt.as_deref())?,
            cancellation: cancel_ptr(&options.cancellation),
            dimensions: options.dimensions,
            reserved: 0,
            output: ptr::null(),
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_embed(self.ptr(), list, texts.len(), &raw, &mut result, e) })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_embedding_result;
        type T = sys::sharplight_embedding_result;
        let count = field!(p, T, count);
        let dimensions = field!(p, T, dimensions) as usize;
        // SAFETY: arrays of the result with their sizes.
        unsafe {
            Ok(Embeddings {
                dimensions,
                values: util::slice(field!(p, T, embeddings, ptr::null()), count * dimensions),
                token_counts: util::slice(field!(p, T, token_counts, ptr::null()), count),
                total_tokens: field!(p, T, total_tokens),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    /// Scores how relevant each document is to `query` on a reranking model (task "text-reranking").
    pub fn rerank<S: AsRef<str>>(&self, query: &str, documents: &[S], options: &RerankOptions) -> Result<Rerank> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let q = arena.str(query)?;
        let list = arena.strs(documents)?;
        let raw = sys::sharplight_rerank_options {
            struct_size: std::mem::size_of::<sys::sharplight_rerank_options>() as u32,
            flags: if options.no_truncate { sys::SHARPLIGHT_RERANK_NO_TRUNCATE } else { 0 },
            instruction: arena.opt(options.instruction.as_deref())?,
            cancellation: cancel_ptr(&options.cancellation),
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_rerank(self.ptr(), q, list, documents.len(), &raw, &mut result, e) })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_rerank_result;
        type T = sys::sharplight_rerank_result;
        let count = field!(p, T, count);
        // SAFETY: arrays of the result with their sizes.
        unsafe {
            Ok(Rerank {
                scores: util::slice(field!(p, T, scores, ptr::null()), count),
                logits: util::slice(field!(p, T, logits, ptr::null()), count),
                token_counts: util::slice(field!(p, T, token_counts, ptr::null()), count),
                total_tokens: field!(p, T, total_tokens),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    /// Classifies texts on a text classification model (task "text-classification"). `pairs` (none, or one per text) makes text i and
    /// pairs\[i\] one input (NLI premise / hypothesis, paraphrase).
    pub fn classify_text<S: AsRef<str>>(
        &self,
        texts: &[S],
        pairs: Option<&[S]>,
        options: &ClassificationOptions,
    ) -> Result<Vec<TextClassification>> {
        let lib = self.lib();
        if let Some(pairs) = pairs {
            if pairs.len() != texts.len() {
                return Err(Error::new(Status::InvalidArgument, "classify_text: one pair per text"));
            }
        }
        let mut arena = Arena::default();
        let list = arena.strs(texts)?;
        let pair_list = match pairs {
            Some(pairs) => arena.strs(pairs)?,
            None => ptr::null(),
        };
        let raw = sys::sharplight_classification_options {
            struct_size: std::mem::size_of::<sys::sharplight_classification_options>() as u32,
            flags: if options.no_truncate { sys::SHARPLIGHT_CLASSIFY_NO_TRUNCATE } else { 0 },
            cancellation: cancel_ptr(&options.cancellation),
            top_k: options.top_k,
            reserved: 0,
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_classify_text(self.ptr(), list, pair_list, texts.len(), &raw, &mut result, e) })?;
        read_classifications(Owned::new(lib, result)?)
    }

    /// Speaks `text` on a speech synthesis model (task "speech-synthesis"); blocks until the audio is complete.
    pub fn synthesize_speech(&self, text: &str, options: &SpeechOptions) -> Result<Speech> {
        self.speech_raw(text, options, None)
    }

    /// Speaks `text`, passing the audio to `on_audio` as it is generated (on this thread) as well.
    pub fn synthesize_speech_with(&self, text: &str, options: &SpeechOptions, mut on_audio: impl FnMut(&AudioChunk<'_>)) -> Result<Speech> {
        self.speech_raw(text, options, Some(&mut on_audio))
    }

    fn speech_raw<'a>(
        &self,
        text: &str,
        options: &SpeechOptions,
        on_audio: Option<&'a mut (dyn FnMut(&AudioChunk<'_>) + 'a)>,
    ) -> Result<Speech> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let t = arena.str(text)?;
        let mut sink = SpeechSink { on_audio, panics: Panics::default() };
        let (voice_samples, voice_frames, voice_rate, voice_channels) = match &options.reference {
            Some(a) => (a.samples.as_ptr(), frames_of(&a.samples, a.channels)?, a.sample_rate, a.channels),
            None => (ptr::null(), 0, 0, 0),
        };
        let raw = sys::sharplight_speech_options {
            struct_size: std::mem::size_of::<sys::sharplight_speech_options>() as u32,
            flags: if options.seed.is_some() { sys::SHARPLIGHT_SPEECH_SEED } else { 0 },
            voice: arena.opt(options.voice.as_deref())?,
            language: arena.opt(options.language.as_deref())?,
            instructions: arena.opt(options.instructions.as_deref())?,
            cancellation: cancel_ptr(&options.cancellation),
            on_audio: if sink.on_audio.is_some() { Some(audio_trampoline_for::<SpeechSink>) } else { None },
            user_data: &mut sink as *mut SpeechSink as *mut c_void,
            voice_samples,
            voice_frames,
            voice_text: arena.opt(options.reference_text.as_deref())?,
            seed: options.seed.unwrap_or(0),
            voice_sample_rate: voice_rate,
            voice_channels,
            speed: options.speed,
            reserved: 0,
            output: ptr::null(),
        };
        let mut result = ptr::null_mut();
        let status = check(lib, |e| unsafe { lib.sharplight_model_synthesize_speech(self.ptr(), t, &raw, &mut result, e) });
        sink.panics.resume();
        status?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_speech_result;
        type T = sys::sharplight_speech_result;
        let channels = field!(p, T, channels);
        let frames = field!(p, T, frames);
        // SAFETY: the samples and strings of the result.
        unsafe {
            Ok(Speech {
                audio: Audio {
                    samples: util::slice(field!(p, T, samples, ptr::null()), frames * channels as usize),
                    sample_rate: field!(p, T, sample_rate),
                    channels,
                },
                voice: util::opt_string(field!(p, T, voice, ptr::null())),
                duration_ms: field!(p, T, duration_ms),
                total_ms: field!(p, T, total_ms),
            })
        }
    }
}

/// Copies a classification result (text classification, zero-shot).
pub(crate) fn read_classifications(r: Owned<sys::sharplight_classification_result>) -> Result<Vec<TextClassification>> {
    let p = r.ptr as *const sys::sharplight_classification_result;
    type T = sys::sharplight_classification_result;
    type C = sys::sharplight_text_classification;
    type L = sys::sharplight_label_score;
    let stride = field!(p, T, text_size);
    let count = field!(p, T, text_count);
    let items = field!(p, T, texts, ptr::null());
    if items.is_null() {
        return Ok(Vec::new());
    }
    // SAFETY: the strided arrays of the result.
    unsafe {
        Ok((0..count)
            .map(|i| {
                let c = sys::at(items, stride, i);
                let label_stride = field!(c, C, label_size);
                let labels = field!(c, C, labels, ptr::null());
                let label_count = if labels.is_null() { 0 } else { field!(c, C, label_count) };
                TextClassification {
                    labels: (0..label_count)
                        .map(|j| {
                            let l = sys::at(labels, label_stride, j);
                            LabelScore {
                                label: util::string(field!(l, L, label, ptr::null())),
                                index: field!(l, L, index),
                                score: field!(l, L, score),
                                logit: field!(l, L, logit),
                            }
                        })
                        .collect(),
                    token_count: field!(c, C, token_count),
                }
            })
            .collect())
    }
}
