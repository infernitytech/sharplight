//! Rust bindings of [Sharplight](https://github.com/infernitytech/sharplight), an inference engine for LLMs, speech recognition and
//! synthesis, embeddings, reranking, classification, entities, decisions, forecasting, vision, image / video / 3D generation, audio
//! tasks and more, on CUDA, Vulkan, Metal and the CPU.
//!
//! The crate calls Sharplight's C API, the NativeAOT library `Sharplight.Native` (no .NET runtime needed), which it loads at run time
//! (`sharplight-sys`): from [`load_library`], `SHARPLIGHT_LIBRARY` (the file or its folder), the folder of the executable or the
//! system's search path.
//!
//! ```no_run
//! use sharplight::{ChatRequest, Engine, Message, ModelOptions};
//!
//! let engine = Engine::new()?;
//! let model = engine.load_model(&ModelOptions::new("SmolLM2-135M-Instruct-Q8_0.gguf").device("cpu"))?;
//! let answer = model.chat(&ChatRequest::user("What is the capital of France?").max_tokens(64))?;
//! println!("{}", answer.text);
//!
//! let request = ChatRequest::new([Message::system("You are terse."), Message::user("Tell me a story.")]);
//! for piece in model.stream(request)? {
//!     print!("{}", piece?);
//! }
//! # Ok::<(), sharplight::Error>(())
//! ```
//!
//! Handles ([`Engine`], [`Model`], [`Cancellation`]) are `Send + Sync` and cheap to clone; results are owned Rust values (large arrays
//! such as pixels, samples and embeddings are written by the library straight into their `Vec`s; [`Output`] places them in your own
//! buffers). Callbacks never unwind into the library: a panic in one is held and continues once the call returned. The C contract
//! (threads, ownership) is docs/c-api.md; this crate's guide is docs/rust.md.

mod audio_tasks;
mod cancel;
mod chat;
mod engine;
mod error;
mod generation;
mod image;
mod model;
mod output;
mod sessions;
mod tasks;
mod text_tasks;
mod util;
mod vision;
mod wav;

pub use audio_tasks::{
    AudioClassification, AudioClassificationOptions, AudioCodecOptions, AudioCodes, AudioEmbeddingOptions, AudioGenerationOptions,
    AudioProgress, GeneratedAudio, LanguageIdOptions, LanguageIdentification, LongAudio, MusicOptions, Separation, SeparationOptions, Stem,
    VoiceActivity, VoiceActivityOptions, VoiceActivityStream, VoiceActivityStreamInfo, VoiceSegment,
};
pub use cancel::Cancellation;
pub use chat::{ChatRequest, ChatResult, ChatStream, FinishReason, ImageDetail, Message, Part, Tool, ToolCall, ToolChoice};
pub use engine::{
    default_storage_root, Device, DeviceKind, Engine, EngineOptions, Fit, FitVerdict, LogLevel, PrecompileOptions, PrecompileResult,
    RestartRequired,
};
pub use error::{Error, Result, Status};
pub use generation::{
    ColorCorrection, GeneratedImages, GenerationPhase, GenerationProgress, ImageControl, ImageGenerationInfo, ImageGenerationOptions, Mesh,
    MeshGenerationInfo, MeshGenerationOptions, MeshView, Side, Video, VideoEnhancementInfo, VideoEnhancementOptions, VideoGenerationInfo,
    VideoGenerationOptions,
};
pub use image::{Image, PixelFormat};
pub use model::{LoadOptions, LoadStatistics, Model, ModelInfo, ModelOptions, ModelState, Phase, Progress, TaskInfo};
pub use output::Output;
pub use sessions::{
    ConversationEvent, ConversationOptions, ConversationSampling, Events, LiveTranscription, LiveTranscriptionOptions, SpeechConversation,
    TranscriptKind, TranscriptUpdate,
};
pub use tasks::{
    Audio, AudioChunk, ClassificationOptions, EmbeddingOptions, Embeddings, LabelScore, Rerank, RerankOptions, Speech, SpeechOptions,
    TextClassification, Transcription, TranscriptionOptions, TranscriptionSegment,
};
pub use text_tasks::{
    max_sim, Aggregation, Covariate, DecisionAnswer, DecisionFormat, DecisionOption, DecisionOptions, Decisions, Entity, EntityOptions,
    Forecast, ForecastOptions, Forecasts, MultiVectorEmbeddings, MultiVectorOptions, Question, QuestionKind, Segment, SegmentRole,
    SpanScores, SpanScoringOptions, SparseEmbeddingOptions, SparseEmbeddings, SparseVector, TextEntities, TokenClassificationOptions,
    ZeroShotOptions,
};
pub use vision::{
    BoundingBox, DepthMap, DetectedObject, Detections, EncodedImage, ImageClassification, SegmentMask, SegmentPoint, SegmentPrompt,
    Segmentation, SemanticSegmentation, TextRecognition, TextRegion, Upscaled, VisionOptions,
};
pub use wav::{parse_wav, read_wav, write_wav};

/// The raw bindings (`sharplight-sys`), for what this crate does not wrap yet.
pub use sharplight_sys as sys;

/// Loads the library from `path` (the file or its folder) before first use; without a call, the first use loads it from
/// `SHARPLIGHT_LIBRARY`, the executable's folder or the system's search path. Another path after it was loaded is an error.
pub fn load_library(path: impl AsRef<std::path::Path>) -> Result<()> {
    sharplight_sys::load(Some(path)).map(|_| ()).map_err(Error::from)
}

/// The library's version with its commit, e.g. "0.6.0-alpha+a1b2c3d4e5".
pub fn version() -> Result<String> {
    let lib = error::lib()?;
    // SAFETY: a static string.
    Ok(unsafe { util::string(lib.sharplight_version()) })
}

/// The library's ABI ([`sys::SHARPLIGHT_ABI_VERSION`] once loaded).
pub fn abi_version() -> Result<u32> {
    let lib = error::lib()?;
    // SAFETY: no arguments.
    Ok(unsafe { lib.sharplight_abi_version() })
}
