//! Audio tasks (docs/c-api.md, "Audio tasks"): voice activity, audio embeddings and zero-shot audio classification (CLAP), source
//! separation, neural audio codecs, music and audio generation, with [`AudioProgress`] callbacks. Audio in is `channels` interleaved
//! float samples (-1..1) at any rate, as [`Model::transcribe`] takes it; the samples of the results are written straight into their
//! `Vec`s (an internal output allocator, no copy).
use std::ffi::c_void;
use std::ptr;

use sharplight_sys as sys;

use crate::chat::{audio_trampoline_for, AudioSink};
use crate::error::{check, Error, Result, Status};
use crate::output::Buffers;
use crate::tasks::{cancel_ptr, frames_of, read_embeddings};
use crate::util::{self, field, Arena, Owned, Panics};
use crate::vision::read_labels;
use crate::{Audio, AudioChunk, Cancellation, Embeddings, LabelScore, Model};

/// Progress of a long audio request (separation, generation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioProgress {
    /// Units done: denoising steps, generated code frames, separated segments (0 when the task reports only a fraction).
    pub step: u64,
    /// Units of the request; 0 = unknown.
    pub total_steps: u64,
    /// 0..1.
    pub fraction: f64,
    /// Since the call started.
    pub elapsed_ms: f64,
}

struct AudioTaskSink<'a> {
    on_progress: Option<&'a mut dyn FnMut(&AudioProgress)>,
    on_audio: Option<&'a mut dyn FnMut(&AudioChunk<'_>)>,
    panics: Panics,
}

impl<'a> AudioTaskSink<'a> {
    fn new(on_progress: Option<&'a mut dyn FnMut(&AudioProgress)>, on_audio: Option<&'a mut dyn FnMut(&AudioChunk<'_>)>) -> Self {
        AudioTaskSink { on_progress, on_audio, panics: Panics::default() }
    }

    fn progress_callback(&self) -> sys::sharplight_audio_progress_callback {
        self.on_progress.as_ref().map(|_| progress_trampoline as unsafe extern "C" fn(*mut c_void, *const sys::sharplight_audio_progress))
    }

    fn audio_callback(&self) -> sys::sharplight_audio_callback {
        if self.on_audio.is_some() {
            Some(audio_trampoline_for::<AudioTaskSink>)
        } else {
            None
        }
    }

    fn user_data(&mut self) -> *mut c_void {
        self as *mut AudioTaskSink as *mut c_void
    }
}

impl AudioSink for AudioTaskSink<'_> {
    fn audio(&mut self, chunk: &AudioChunk<'_>) {
        let AudioTaskSink { on_audio, panics, .. } = self;
        if let Some(f) = on_audio.as_mut() {
            panics.guard(|| f(chunk));
        }
    }
}

unsafe extern "C" fn progress_trampoline(user_data: *mut c_void, progress: *const sys::sharplight_audio_progress) {
    let sink = &mut *(user_data as *mut AudioTaskSink);
    let AudioTaskSink { on_progress, panics, .. } = sink;
    let Some(f) = on_progress.as_mut() else { return };
    type T = sys::sharplight_audio_progress;
    let p = progress;
    let report = AudioProgress {
        step: field!(p, T, step),
        total_steps: field!(p, T, total_steps),
        fraction: field!(p, T, fraction),
        elapsed_ms: field!(p, T, elapsed_ms),
    };
    panics.guard(|| f(&report));
}

/// Audio a task produced (decoding, music and audio generation).
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedAudio {
    pub audio: Audio,
    /// Generation: the seed the noise or sampling was drawn from (the requested one, or the one picked); else 0.
    pub seed: u64,
    pub duration_ms: f64,
    pub total_ms: f64,
}

fn read_audio(r: Owned<sys::sharplight_audio_result>, buffers: &Buffers) -> GeneratedAudio {
    let p = r.ptr as *const sys::sharplight_audio_result;
    type T = sys::sharplight_audio_result;
    let channels = field!(p, T, channels);
    let frames = field!(p, T, frames);
    GeneratedAudio {
        audio: Audio {
            // SAFETY: frames * channels samples.
            samples: unsafe { buffers.take(field!(p, T, samples, ptr::null()), frames * channels as usize) },
            sample_rate: field!(p, T, sample_rate),
            channels,
        },
        seed: field!(p, T, seed),
        duration_ms: field!(p, T, duration_ms),
        total_ms: field!(p, T, total_ms),
    }
}

// ---- Voice activity ------------------------------------------------------------------------------------------------------------------

/// Options of [`Model::detect_voice`] (0 / `None` = the default).
#[derive(Debug, Clone, Default)]
pub struct VoiceActivityOptions {
    /// A frame is speech at this probability or more, 0..1; 0 = 0.5.
    pub threshold: f32,
    /// Inside speech, a frame below this is silence; 0 = max(threshold - 0.15, 0.01).
    pub negative_threshold: f32,
    /// Shorter segments are dropped; 0 = 250.
    pub min_speech_ms: u32,
    /// Longer segments are split (at a silence when there is one); 0 = unlimited.
    pub max_speech_ms: u32,
    /// Silence this long ends a segment; 0 = 100.
    pub min_silence_ms: u32,
    /// Every segment grows by this on both sides; `None` = 30, `Some(0)` = no padding.
    pub speech_pad_ms: Option<u32>,
    /// Split an overlong segment at its last silence instead of its longest one.
    pub split_at_last: bool,
    pub cancellation: Option<Cancellation>,
}

/// One stretch of speech.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceSegment {
    pub start_ms: f64,
    pub end_ms: f64,
    /// The first frame of the segment, in frames of the input audio.
    pub start_frame: u64,
    /// The frame after its last one.
    pub end_frame: u64,
    /// The mean speech probability of the segment's frames.
    pub probability: f32,
}

/// The result of [`Model::detect_voice`].
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceActivity {
    /// In time order.
    pub segments: Vec<VoiceSegment>,
    /// The speech probability of every model frame; frame i covers `[i * frame_ms, (i + 1) * frame_ms)`.
    pub probabilities: Vec<f32>,
    pub frame_ms: f64,
    /// Length of the input audio.
    pub duration_ms: f64,
    pub total_ms: f64,
}

// ---- Voice activity stream -----------------------------------------------------------------------------------------------------------

/// The rates and frame length of a [`VoiceActivityStream`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceActivityStreamInfo {
    /// The rate of the mono audio the stream takes.
    pub sample_rate: u32,
    /// The detector's own rate; `frame_samples` counts samples at this rate.
    pub detector_sample_rate: u32,
    /// The detector's samples one probability covers.
    pub frame_samples: u32,
    /// The duration one probability covers: probability i covers `[i * frame_ms, (i + 1) * frame_ms)` from the start.
    pub frame_ms: f64,
}

/// A streaming voice activity analysis of one audio stream ([`Model::create_voice_activity_stream`]): mono audio pushed in pieces of any
/// size as it arrives, the speech probabilities of the frames each piece completed coming back. The state carries over from frame to
/// frame, so the probabilities equal those of [`Model::detect_voice`] on the same audio, whatever the piece sizes. Holds its model;
/// unloading the model invalidates it (calls fail with [`Status::InvalidState`]). Released on drop.
pub struct VoiceActivityStream {
    model: Model,
    ptr: *mut sys::sharplight_vad_stream,
}

// SAFETY: the C API serializes the calls on one stream (they wait for each other); destroy works from any thread.
unsafe impl Send for VoiceActivityStream {}
unsafe impl Sync for VoiceActivityStream {}

impl std::fmt::Debug for VoiceActivityStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceActivityStream").field("ptr", &self.ptr).finish()
    }
}

impl VoiceActivityStream {
    /// The stream's rates and frame length.
    pub fn info(&self) -> Result<VoiceActivityStreamInfo> {
        let lib = self.model.lib();
        let mut raw = sys::sharplight_vad_stream_info {
            struct_size: std::mem::size_of::<sys::sharplight_vad_stream_info>() as u32,
            sample_rate: 0,
            detector_sample_rate: 0,
            frame_samples: 0,
            frame_ms: 0.0,
        };
        check(lib, |e| unsafe { lib.sharplight_vad_stream_get_info(self.ptr, &mut raw, e) })?;
        Ok(VoiceActivityStreamInfo {
            sample_rate: raw.sample_rate,
            detector_sample_rate: raw.detector_sample_rate,
            frame_samples: raw.frame_samples,
            frame_ms: raw.frame_ms,
        })
    }

    /// How many probabilities pushing `samples` more samples returns now.
    pub fn frame_count(&self, samples: usize) -> Result<usize> {
        let lib = self.model.lib();
        let mut count = 0usize;
        check(lib, |e| unsafe { lib.sharplight_vad_stream_frame_count(self.ptr, samples, &mut count, e) })?;
        Ok(count)
    }

    /// Analyzes the next piece of audio (mono samples at the stream's rate; any number, also none): the probabilities of the frames it
    /// completed, in time order (the samples of an incomplete frame wait for the next call). After a failure call [`reset`](Self::reset).
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let lib = self.model.lib();
        let mut out = vec![0.0f32; self.frame_count(samples.len())?];
        let mut written = 0usize;
        let input = if samples.is_empty() { ptr::null() } else { samples.as_ptr() };
        let output = if out.is_empty() { ptr::null_mut() } else { out.as_mut_ptr() };
        check(lib, |e| unsafe { lib.sharplight_vad_stream_push(self.ptr, input, samples.len(), output, out.len(), &mut written, e) })?;
        out.truncate(written);
        Ok(out)
    }

    /// Ends the audio: completes the last, partial frame with zeros (as [`Model::detect_voice`] does at the end of a recording), returns
    /// its probability (none without a partial frame, up to 2 when resampling) and starts the stream over as [`reset`](Self::reset) does.
    pub fn flush(&mut self) -> Result<Vec<f32>> {
        let lib = self.model.lib();
        let mut out = vec![0.0f32; 2];
        let mut written = 0usize;
        check(lib, |e| unsafe { lib.sharplight_vad_stream_flush(self.ptr, out.as_mut_ptr(), out.len(), &mut written, e) })?;
        out.truncate(written);
        Ok(out)
    }

    /// Starts over: clears the detector's state, the context and the buffered samples (the next probability is frame 0 again).
    pub fn reset(&mut self) -> Result<()> {
        let lib = self.model.lib();
        check(lib, |e| unsafe { lib.sharplight_vad_stream_reset(self.ptr, e) })
    }

    /// The model the stream runs on.
    pub fn model(&self) -> &Model {
        &self.model
    }
}

impl Drop for VoiceActivityStream {
    fn drop(&mut self) {
        let lib = self.model.lib();
        let _ = check(lib, |e| unsafe { lib.sharplight_vad_stream_destroy(self.ptr, e) });
    }
}

// ---- Audio embeddings and classification ---------------------------------------------------------------------------------------------

/// What a model of fixed-length clips (CLAP: 10 s) does with longer audio.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum LongAudio {
    /// Only the first clip.
    #[default]
    First,
    /// Every clip, the embeddings averaged.
    Average,
    /// The whole recording through the model's feature fusion (fused CLAP models; others: the first clip).
    Fusion,
}

impl LongAudio {
    fn raw(self) -> i32 {
        (match self {
            LongAudio::First => sys::SHARPLIGHT_LONG_AUDIO_FIRST,
            LongAudio::Average => sys::SHARPLIGHT_LONG_AUDIO_AVERAGE,
            LongAudio::Fusion => sys::SHARPLIGHT_LONG_AUDIO_FUSION,
        }) as i32
    }
}

/// Options of [`Model::embed_audio`] and [`Model::embed_audio_text`].
#[derive(Debug, Clone, Default)]
pub struct AudioEmbeddingOptions {
    /// Audio only.
    pub long_audio: LongAudio,
    /// Keep the embeddings' length (they are scaled to unit length by default).
    pub no_normalize: bool,
    pub cancellation: Option<Cancellation>,
}

/// Options of [`Model::classify_audio`].
#[derive(Debug, Clone, Default)]
pub struct AudioClassificationOptions {
    /// The best k labels; 0 = every label.
    pub top_k: i32,
    pub long_audio: LongAudio,
    pub cancellation: Option<Cancellation>,
}

/// The result of [`Model::classify_audio`].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioClassification {
    /// Best first; `index` is the label's position in the call's labels, `logit` the scaled similarity, `score` the softmax over the
    /// labels.
    pub labels: Vec<LabelScore>,
    pub total_ms: f64,
}

impl AudioClassification {
    /// The best label.
    pub fn label(&self) -> Option<&str> {
        self.labels.first().map(|l| l.label.as_str())
    }
}

// ---- Spoken-language identification ---------------------------------------------------------------------------------------------------

/// Options of [`Model::identify_language`].
#[derive(Debug, Clone, Default)]
pub struct LanguageIdOptions {
    /// The languages the answer may be (ISO 639 codes, BCP-47 locales such as "en-US" or English names), reported in this spelling with
    /// the probabilities renormalized over them; unknown ones are left out. Empty = every language of the model.
    pub candidates: Vec<String>,
    /// The best k languages; 0 = every language.
    pub top_k: i32,
    pub cancellation: Option<Cancellation>,
}

/// The result of [`Model::identify_language`].
#[derive(Debug, Clone, PartialEq)]
pub struct LanguageIdentification {
    /// Best first: `label` the language (an ISO 639 code such as "en", or the candidate's spelling), `score` its probability, `index` its
    /// position in the model's languages, `logit` the model's raw output.
    pub languages: Vec<LabelScore>,
    pub total_ms: f64,
}

impl LanguageIdentification {
    /// The most likely language.
    pub fn language(&self) -> Option<&str> {
        self.languages.first().map(|l| l.label.as_str())
    }
}

// ---- Separation ----------------------------------------------------------------------------------------------------------------------

/// Options of [`Model::separate_audio`].
#[derive(Debug, Clone, Default)]
pub struct SeparationOptions {
    /// The fraction of a segment shared with the next, 0..<1 (cross-faded); `None` = 0.25.
    pub overlap: Option<f32>,
    pub cancellation: Option<Cancellation>,
}

/// One separated stem.
#[derive(Debug, Clone, PartialEq)]
pub struct Stem {
    /// "drums", "bass", "other", "vocals", ...
    pub name: String,
    /// As long as the mixture, at the model's rate and channels.
    pub audio: Audio,
}

/// The result of [`Model::separate_audio`].
#[derive(Debug, Clone, PartialEq)]
pub struct Separation {
    /// In the model's order.
    pub stems: Vec<Stem>,
    pub total_ms: f64,
}

impl Separation {
    /// The stem called `name`.
    pub fn stem(&self, name: &str) -> Option<&Stem> {
        self.stems.iter().find(|s| s.name == name)
    }
}

// ---- Codecs --------------------------------------------------------------------------------------------------------------------------

/// Options of [`Model::encode_audio`] / [`Model::decode_audio`].
#[derive(Debug, Clone, Default)]
pub struct AudioCodecOptions {
    /// Encode: how many codebooks to keep (the bit rate), clamped to the codec's; 0 = the codec's default. Decode: ignored.
    pub codebooks: i32,
    pub cancellation: Option<Cancellation>,
}

/// Discrete codes of a codec: one code per codebook per frame ([`Model::encode_audio`]); [`Model::decode_audio`] takes them back (only
/// `codebooks`, `frames`, `codes` and `scales` are read).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioCodes {
    /// Residual quantizer stages in `codes`.
    pub codebooks: u32,
    pub frames: usize,
    /// `codebooks * frames`, codebook-major: `codes[codebook * frames + frame]`.
    pub codes: Vec<i32>,
    /// Normalizing codecs (EnCodec 48 kHz): one scale per chunk of the audio; else empty.
    pub scales: Vec<f32>,
    /// Frames per second.
    pub frame_rate: f64,
    /// Of the audio the codec takes and returns.
    pub sample_rate: u32,
    pub channels: u32,
    /// Codebooks the codec has.
    pub codebook_count: u32,
    /// Entries per codebook.
    pub codebook_size: u32,
    pub total_ms: f64,
}

impl AudioCodes {
    /// The codes of `codebook`, one per frame.
    pub fn codebook(&self, codebook: usize) -> Option<&[i32]> {
        self.codes.get(codebook * self.frames..(codebook + 1) * self.frames)
    }
}

// ---- Music and audio generation ------------------------------------------------------------------------------------------------------

/// Options of [`Model::generate_music`] (0 / `None` = the model's default).
#[derive(Debug, Clone, Default)]
pub struct MusicOptions {
    /// A reference melody (melody models; the first 30 s are read).
    pub melody: Option<Audio>,
    /// Reproducible sampling.
    pub seed: Option<u64>,
    /// Greedy decoding (deterministic) instead of sampling.
    pub greedy: bool,
    /// 0 = 10 s (or the model's longest when shorter); more than the model's longest is an error.
    pub duration_ms: u32,
    /// Classifier-free guidance (1 = off).
    pub guidance_scale: f32,
    pub temperature: f32,
    /// -1 = every code.
    pub top_k: i32,
    /// 1 = every code.
    pub top_p: f32,
    pub cancellation: Option<Cancellation>,
}

/// Options of [`Model::generate_audio`] (0 / `None` = the model's default).
#[derive(Debug, Clone, Default)]
pub struct AudioGenerationOptions {
    /// What the audio should not sound like (models that take one).
    pub negative_prompt: Option<String>,
    /// Song lyrics with the model's section tags ("\[verse\]"), models that sing; `None` = instrumental.
    pub lyrics: Option<String>,
    /// Language of the lyrics ("en").
    pub language: Option<String>,
    /// Reproducible noise.
    pub seed: Option<u64>,
    /// 0 = 10 s (or the model's longest when shorter); more than the model's longest is an error.
    pub duration_ms: u32,
    /// Denoising steps.
    pub steps: i32,
    /// Classifier-free guidance (1 = off).
    pub guidance_scale: f32,
    /// Timestep schedule shift (models that take one).
    pub shift: f32,
    pub cancellation: Option<Cancellation>,
}

// ---- The calls -----------------------------------------------------------------------------------------------------------------------

impl Model {
    /// Starts a streaming voice activity analysis on a voice activity model (task "voice-activity"): mono audio at `sample_rate` Hz
    /// (1000..768000; 0 = the detector's own rate; other rates are resampled on the fly) pushed in pieces of any size
    /// ([`VoiceActivityStream::push`]). The stream holds this model.
    pub fn create_voice_activity_stream(&self, sample_rate: u32) -> Result<VoiceActivityStream> {
        let lib = self.lib();
        let mut stream = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_vad_stream_create(self.ptr(), sample_rate, &mut stream, e) })?;
        Ok(VoiceActivityStream { model: self.clone(), ptr: stream })
    }

    /// Finds the speech in a recording on a voice activity model (task "voice-activity": Silero VAD, ...).
    pub fn detect_voice(&self, samples: &[f32], sample_rate: u32, channels: u32, options: &VoiceActivityOptions) -> Result<VoiceActivity> {
        let lib = self.lib();
        let frames = frames_of(samples, channels)?;
        let mut flags = 0;
        if options.speech_pad_ms == Some(0) {
            flags |= sys::SHARPLIGHT_VAD_NO_PAD;
        }
        if options.split_at_last {
            flags |= sys::SHARPLIGHT_VAD_SPLIT_AT_LAST;
        }
        let raw = sys::sharplight_vad_options {
            struct_size: std::mem::size_of::<sys::sharplight_vad_options>() as u32,
            flags,
            cancellation: cancel_ptr(&options.cancellation),
            threshold: options.threshold,
            negative_threshold: options.negative_threshold,
            min_speech_ms: options.min_speech_ms,
            max_speech_ms: options.max_speech_ms,
            min_silence_ms: options.min_silence_ms,
            speech_pad_ms: options.speech_pad_ms.unwrap_or(0),
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe {
            lib.sharplight_model_detect_voice(self.ptr(), samples.as_ptr(), frames, sample_rate, channels, &raw, &mut result, e)
        })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_vad_result;
        type T = sys::sharplight_vad_result;
        type S = sys::sharplight_voice_segment;
        let segments = field!(p, T, segments, ptr::null());
        let stride = field!(p, T, segment_size);
        let count = if segments.is_null() { 0 } else { field!(p, T, segment_count) };
        // SAFETY: the strided segments and the probabilities of the result.
        unsafe {
            Ok(VoiceActivity {
                segments: (0..count)
                    .map(|i| {
                        let s = sys::at(segments, stride, i);
                        VoiceSegment {
                            start_ms: field!(s, S, start_ms),
                            end_ms: field!(s, S, end_ms),
                            start_frame: field!(s, S, start_frame),
                            end_frame: field!(s, S, end_frame),
                            probability: field!(s, S, probability),
                        }
                    })
                    .collect(),
                probabilities: util::slice(field!(p, T, probabilities, ptr::null()), field!(p, T, probability_count)),
                frame_ms: field!(p, T, frame_ms),
                duration_ms: field!(p, T, duration_ms),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    fn audio_embedding_options(
        options: &AudioEmbeddingOptions,
        output: *const sys::sharplight_output_allocator,
    ) -> sys::sharplight_audio_embedding_options {
        sys::sharplight_audio_embedding_options {
            struct_size: std::mem::size_of::<sys::sharplight_audio_embedding_options>() as u32,
            flags: if options.no_normalize { sys::SHARPLIGHT_AUDIO_EMBED_NO_NORMALIZE } else { 0 },
            cancellation: cancel_ptr(&options.cancellation),
            long_audio: options.long_audio.raw(),
            reserved: 0,
            output,
        }
    }

    /// Embeds a recording on an audio embedding model (task "audio-embedding": CLAP): one embedding, no tokens.
    pub fn embed_audio(&self, samples: &[f32], sample_rate: u32, channels: u32, options: &AudioEmbeddingOptions) -> Result<Embeddings> {
        let lib = self.lib();
        let frames = frames_of(samples, channels)?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let raw = Self::audio_embedding_options(options, &output);
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe {
            lib.sharplight_model_embed_audio(self.ptr(), samples.as_ptr(), frames, sample_rate, channels, &raw, &mut result, e)
        })?;
        Ok(read_embeddings(Owned::new(lib, result)?, Some(&buffers)))
    }

    /// Embeds texts (captions, "the sound of a dog barking") into the audio embedding space of an audio embedding model, so they compare
    /// with [`Model::embed_audio`]'s vectors by dot product.
    pub fn embed_audio_text<S: AsRef<str>>(&self, texts: &[S], options: &AudioEmbeddingOptions) -> Result<Embeddings> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let list = arena.strs(texts)?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let raw = Self::audio_embedding_options(options, &output);
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_embed_audio_text(self.ptr(), list, texts.len(), &raw, &mut result, e) })?;
        Ok(read_embeddings(Owned::new(lib, result)?, Some(&buffers)))
    }

    /// Scores a recording against candidate labels ("a dog barking") on an audio embedding model (zero-shot audio tagging).
    pub fn classify_audio<S: AsRef<str>>(
        &self,
        samples: &[f32],
        sample_rate: u32,
        channels: u32,
        labels: &[S],
        options: &AudioClassificationOptions,
    ) -> Result<AudioClassification> {
        let lib = self.lib();
        let frames = frames_of(samples, channels)?;
        let mut arena = Arena::default();
        let list = arena.strs(labels)?;
        let raw = sys::sharplight_audio_classification_options {
            struct_size: std::mem::size_of::<sys::sharplight_audio_classification_options>() as u32,
            flags: 0,
            cancellation: cancel_ptr(&options.cancellation),
            top_k: options.top_k,
            long_audio: options.long_audio.raw(),
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe {
            lib.sharplight_model_classify_audio(
                self.ptr(),
                samples.as_ptr(),
                frames,
                sample_rate,
                channels,
                list,
                labels.len(),
                &raw,
                &mut result,
                e,
            )
        })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_audio_classification_result;
        type T = sys::sharplight_audio_classification_result;
        Ok(AudioClassification {
            labels: read_labels(field!(p, T, labels, ptr::null()), field!(p, T, label_size), field!(p, T, label_count)),
            total_ms: field!(p, T, total_ms),
        })
    }

    /// Identifies the spoken language of a recording (any rate and channel count; up to the model's first 30 s are analyzed) on a
    /// spoken-language identification model (task "spoken-language-identification"): the languages best first with their probabilities.
    /// Fails with [`Status::InvalidArgument`](crate::Status::InvalidArgument) when no candidate is one of the model's languages.
    pub fn identify_language(
        &self,
        samples: &[f32],
        sample_rate: u32,
        channels: u32,
        options: &LanguageIdOptions,
    ) -> Result<LanguageIdentification> {
        let lib = self.lib();
        let frames = frames_of(samples, channels)?;
        let mut arena = Arena::default();
        let candidates = arena.strs(&options.candidates)?;
        let raw = sys::sharplight_language_id_options {
            struct_size: std::mem::size_of::<sys::sharplight_language_id_options>() as u32,
            flags: 0,
            cancellation: cancel_ptr(&options.cancellation),
            candidates,
            candidate_count: options.candidates.len(),
            top_k: options.top_k,
            reserved: 0,
        };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe {
            lib.sharplight_model_identify_language(self.ptr(), samples.as_ptr(), frames, sample_rate, channels, &raw, &mut result, e)
        })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_audio_classification_result;
        type T = sys::sharplight_audio_classification_result;
        Ok(LanguageIdentification {
            languages: read_labels(field!(p, T, labels, ptr::null()), field!(p, T, label_size), field!(p, T, label_count)),
            total_ms: field!(p, T, total_ms),
        })
    }

    /// Separates a mixture into its stems on a separation model (task "audio-separation": Demucs); the stems are at the model's rate and
    /// channels.
    pub fn separate_audio(&self, samples: &[f32], sample_rate: u32, channels: u32, options: &SeparationOptions) -> Result<Separation> {
        self.separate_raw(samples, sample_rate, channels, options, None)
    }

    /// [`Model::separate_audio`] with progress reports (after every segment) on this thread.
    pub fn separate_audio_with(
        &self,
        samples: &[f32],
        sample_rate: u32,
        channels: u32,
        options: &SeparationOptions,
        mut on_progress: impl FnMut(&AudioProgress),
    ) -> Result<Separation> {
        self.separate_raw(samples, sample_rate, channels, options, Some(&mut on_progress))
    }

    fn separate_raw(
        &self,
        samples: &[f32],
        sample_rate: u32,
        channels: u32,
        options: &SeparationOptions,
        on_progress: Option<&mut dyn FnMut(&AudioProgress)>,
    ) -> Result<Separation> {
        let lib = self.lib();
        let frames = frames_of(samples, channels)?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut sink = AudioTaskSink::new(on_progress, None);
        let raw = sys::sharplight_separation_options {
            struct_size: std::mem::size_of::<sys::sharplight_separation_options>() as u32,
            flags: if options.overlap.is_some() { sys::SHARPLIGHT_SEPARATION_OVERLAP } else { 0 },
            cancellation: cancel_ptr(&options.cancellation),
            on_progress: sink.progress_callback(),
            user_data: sink.user_data(),
            overlap: options.overlap.unwrap_or(0.0),
            reserved: 0,
            output: &output,
        };
        let mut result = ptr::null_mut();
        let status = check(lib, |e| unsafe {
            lib.sharplight_model_separate_audio(self.ptr(), samples.as_ptr(), frames, sample_rate, channels, &raw, &mut result, e)
        });
        sink.panics.resume();
        status?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_separation_result;
        type T = sys::sharplight_separation_result;
        type S = sys::sharplight_audio_stem;
        let stems = field!(p, T, stems, ptr::null());
        let stride = field!(p, T, stem_size);
        let count = if stems.is_null() { 0 } else { field!(p, T, stem_count) };
        // SAFETY: the strided stems, their names and samples.
        unsafe {
            Ok(Separation {
                stems: (0..count)
                    .map(|i| {
                        let s = sys::at(stems, stride, i);
                        let channels = field!(s, S, channels);
                        Stem {
                            name: util::string(field!(s, S, name, ptr::null())),
                            audio: Audio {
                                samples: buffers.take(field!(s, S, samples, ptr::null()), field!(s, S, frames) * channels as usize),
                                sample_rate: field!(s, S, sample_rate),
                                channels,
                            },
                        }
                    })
                    .collect(),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    fn codec_options(options: &AudioCodecOptions, output: *const sys::sharplight_output_allocator) -> sys::sharplight_audio_codec_options {
        sys::sharplight_audio_codec_options {
            struct_size: std::mem::size_of::<sys::sharplight_audio_codec_options>() as u32,
            flags: 0,
            cancellation: cancel_ptr(&options.cancellation),
            codebooks: options.codebooks,
            reserved: 0,
            output,
        }
    }

    /// Encodes a recording to discrete codes on a neural audio codec (task "audio-codec": EnCodec, DAC, Mimi, SNAC, ...); the audio is
    /// converted to the codec's rate and channels and padded to whole frames.
    pub fn encode_audio(&self, samples: &[f32], sample_rate: u32, channels: u32, options: &AudioCodecOptions) -> Result<AudioCodes> {
        let lib = self.lib();
        let frames = frames_of(samples, channels)?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let raw = Self::codec_options(options, &output);
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe {
            lib.sharplight_model_encode_audio(self.ptr(), samples.as_ptr(), frames, sample_rate, channels, &raw, &mut result, e)
        })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_audio_codes;
        type T = sys::sharplight_audio_codes;
        let codebooks = field!(p, T, codebooks);
        let frames = field!(p, T, frames);
        // SAFETY: the codes and scales of the result.
        unsafe {
            Ok(AudioCodes {
                codebooks,
                frames,
                codes: buffers.take(field!(p, T, codes, ptr::null()), codebooks as usize * frames),
                scales: buffers.take(field!(p, T, scales, ptr::null()), field!(p, T, scale_count)),
                frame_rate: field!(p, T, frame_rate),
                sample_rate: field!(p, T, sample_rate),
                channels: field!(p, T, channels),
                codebook_count: field!(p, T, codebook_count),
                codebook_size: field!(p, T, codebook_size),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    /// Decodes codes back to audio at the codec's rate and channels (fewer codebooks than the codec has: lower quality).
    pub fn decode_audio(&self, codes: &AudioCodes, options: &AudioCodecOptions) -> Result<GeneratedAudio> {
        let lib = self.lib();
        if codes.codes.len() < codes.codebooks as usize * codes.frames {
            return Err(Error::new(
                Status::InvalidArgument,
                format!(
                    "{} codebooks of {} frames need {} codes, got {}",
                    codes.codebooks,
                    codes.frames,
                    codes.codebooks as usize * codes.frames,
                    codes.codes.len()
                ),
            ));
        }
        let raw_codes = sys::sharplight_audio_codes {
            struct_size: std::mem::size_of::<sys::sharplight_audio_codes>() as u32,
            codebooks: codes.codebooks,
            frames: codes.frames,
            codes: codes.codes.as_ptr(),
            scale_count: codes.scales.len(),
            scales: if codes.scales.is_empty() { ptr::null() } else { codes.scales.as_ptr() },
            frame_rate: 0.0,
            total_ms: 0.0,
            sample_rate: 0,
            channels: 0,
            codebook_count: 0,
            codebook_size: 0,
        };
        let buffers = Buffers::default();
        let output = buffers.raw();
        let raw = Self::codec_options(&AudioCodecOptions { codebooks: 0, cancellation: options.cancellation.clone() }, &output);
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_decode_audio(self.ptr(), &raw_codes, &raw, &mut result, e) })?;
        Ok(read_audio(Owned::new(lib, result)?, &buffers))
    }

    /// Generates music for `prompt` (genre, instruments, mood) on a music model (task "music-generation": MusicGen); stereo models give two
    /// interleaved channels.
    pub fn generate_music(&self, prompt: &str, options: &MusicOptions) -> Result<GeneratedAudio> {
        self.music_raw(prompt, options, None, None)
    }

    /// [`Model::generate_music`] with progress reports (`step` = generated code frames) and preview pieces of audio while it is
    /// generated (they differ slightly from the result at the window borders), both on this thread.
    pub fn generate_music_with(
        &self,
        prompt: &str,
        options: &MusicOptions,
        mut on_progress: impl FnMut(&AudioProgress),
        mut on_audio: impl FnMut(&AudioChunk<'_>),
    ) -> Result<GeneratedAudio> {
        self.music_raw(prompt, options, Some(&mut on_progress), Some(&mut on_audio))
    }

    fn music_raw<'a>(
        &self,
        prompt: &str,
        options: &MusicOptions,
        on_progress: Option<&'a mut (dyn FnMut(&AudioProgress) + 'a)>,
        on_audio: Option<&'a mut (dyn FnMut(&AudioChunk<'_>) + 'a)>,
    ) -> Result<GeneratedAudio> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let text = arena.str(prompt)?;
        let (melody, melody_frames, melody_rate, melody_channels) = match &options.melody {
            Some(a) => (a.samples.as_ptr(), frames_of(&a.samples, a.channels)?, a.sample_rate, a.channels),
            None => (ptr::null(), 0, 0, 0),
        };
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut sink = AudioTaskSink::new(on_progress, on_audio);
        let mut flags = 0;
        if options.seed.is_some() {
            flags |= sys::SHARPLIGHT_MUSIC_SEED;
        }
        if options.greedy {
            flags |= sys::SHARPLIGHT_MUSIC_GREEDY;
        }
        let raw = sys::sharplight_music_options {
            struct_size: std::mem::size_of::<sys::sharplight_music_options>() as u32,
            flags,
            cancellation: cancel_ptr(&options.cancellation),
            on_progress: sink.progress_callback(),
            on_audio: sink.audio_callback(),
            user_data: sink.user_data(),
            melody_samples: melody,
            melody_frames,
            seed: options.seed.unwrap_or(0),
            melody_sample_rate: melody_rate,
            melody_channels,
            duration_ms: options.duration_ms,
            guidance_scale: options.guidance_scale,
            temperature: options.temperature,
            top_k: options.top_k,
            top_p: options.top_p,
            reserved: 0,
            output: &output,
        };
        let mut result = ptr::null_mut();
        let status = check(lib, |e| unsafe { lib.sharplight_model_generate_music(self.ptr(), text, &raw, &mut result, e) });
        sink.panics.resume();
        status?;
        Ok(read_audio(Owned::new(lib, result)?, &buffers))
    }

    /// Generates music or sound for `prompt` on an audio generation model (task "audio-generation": Stable Audio, ACE-Step, latent
    /// diffusion).
    pub fn generate_audio(&self, prompt: &str, options: &AudioGenerationOptions) -> Result<GeneratedAudio> {
        self.audio_generation_raw(prompt, options, None)
    }

    /// [`Model::generate_audio`] with progress reports (after every denoising step) on this thread.
    pub fn generate_audio_with(
        &self,
        prompt: &str,
        options: &AudioGenerationOptions,
        mut on_progress: impl FnMut(&AudioProgress),
    ) -> Result<GeneratedAudio> {
        self.audio_generation_raw(prompt, options, Some(&mut on_progress))
    }

    fn audio_generation_raw(
        &self,
        prompt: &str,
        options: &AudioGenerationOptions,
        on_progress: Option<&mut dyn FnMut(&AudioProgress)>,
    ) -> Result<GeneratedAudio> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let text = arena.str(prompt)?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut sink = AudioTaskSink::new(on_progress, None);
        let raw = sys::sharplight_audio_generation_options {
            struct_size: std::mem::size_of::<sys::sharplight_audio_generation_options>() as u32,
            flags: if options.seed.is_some() { sys::SHARPLIGHT_AUDIO_GENERATION_SEED } else { 0 },
            cancellation: cancel_ptr(&options.cancellation),
            on_progress: sink.progress_callback(),
            user_data: sink.user_data(),
            negative_prompt: arena.opt(options.negative_prompt.as_deref())?,
            lyrics: arena.opt(options.lyrics.as_deref())?,
            language: arena.opt(options.language.as_deref())?,
            seed: options.seed.unwrap_or(0),
            duration_ms: options.duration_ms,
            steps: options.steps,
            guidance_scale: options.guidance_scale,
            shift: options.shift,
            output: &output,
        };
        let mut result = ptr::null_mut();
        let status = check(lib, |e| unsafe { lib.sharplight_model_generate_audio(self.ptr(), text, &raw, &mut result, e) });
        sink.panics.resume();
        status?;
        Ok(read_audio(Owned::new(lib, result)?, &buffers))
    }
}
