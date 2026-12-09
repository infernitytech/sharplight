//! Models: options, load with progress and cancellation, state, task info (docs/c-api.md, "Models").
use std::ffi::c_void;
use std::fmt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use sharplight_sys as sys;

use crate::engine::{progress_trampoline, Engine, ProgressSink};
use crate::error::{check, Error, Result, Status};
use crate::util::{self, field, Arena, Owned, SyncPanics};
use crate::Cancellation;

/// What a model is loaded with (`sharplight_model_options`); also the input of [`Engine::plan_fit`] and [`Engine::precompile`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelOptions {
    path: PathBuf,
    task: Option<String>,
    device: Option<String>,
    kv_type: Option<String>,
    projector: Option<PathBuf>,
    kv_tokens: i64,
    context_length: i32,
    slots: i32,
    batch_tokens: i32,
    image_tokens: i32,
    default_image_tokens: i32,
    cpu_offload: bool,
}

impl ModelOptions {
    /// A model file (`.gguf`, `.slm`) as a chat model on device "auto".
    pub fn new(path: impl Into<PathBuf>) -> ModelOptions {
        ModelOptions { path: path.into(), ..ModelOptions::default() }
    }

    /// What the model does: "chat" (default), "speech-recognition", "text-embedding", "text-reranking", "text-classification",
    /// "speech-synthesis", ... (docs/c-api.md, "Tasks").
    pub fn task(mut self, task: impl Into<String>) -> Self {
        self.task = Some(task.into());
        self
    }

    /// A device selection: "auto" (default), "gpu", "cpu", a provider or a device id.
    pub fn device(mut self, device: impl Into<String>) -> Self {
        self.device = Some(device.into());
        self
    }

    /// The KV cache type ("f16", "bf16", "q8_0", ...); default: the model's.
    pub fn kv_type(mut self, kv_type: impl Into<String>) -> Self {
        self.kv_type = Some(kv_type.into());
        self
    }

    /// The vision projector file (mmproj); default: the one next to the model.
    pub fn projector(mut self, path: impl Into<PathBuf>) -> Self {
        self.projector = Some(path.into());
        self
    }

    /// KV budget of a batching engine (the open sequential engine ignores it); 0 = every slot's full context.
    pub fn kv_tokens(mut self, tokens: i64) -> Self {
        self.kv_tokens = tokens;
        self
    }

    /// Tokens per sequence; 0 = 4096.
    pub fn context_length(mut self, tokens: i32) -> Self {
        self.context_length = tokens;
        self
    }

    /// Concurrent requests (independent sessions, the rest queued; fixed at load); 0 = 1.
    pub fn slots(mut self, slots: i32) -> Self {
        self.slots = slots;
        self
    }

    /// Prompt tokens per step; 0 = automatic.
    pub fn batch_tokens(mut self, tokens: i32) -> Self {
        self.batch_tokens = tokens;
        self
    }

    /// Vision chat models: the most tokens one image becomes, the bound the vision encoder is compiled for (fixed at load); 0 = the model's
    /// own budget (at most 1,024).
    pub fn image_tokens(mut self, tokens: i32) -> Self {
        self.image_tokens = tokens;
        self
    }

    /// Vision chat models: the budget of image parts without a detail level or `max_tokens`, within the bound; 0 = the bound.
    pub fn default_image_tokens(mut self, tokens: i32) -> Self {
        self.default_image_tokens = tokens;
        self
    }

    /// Layers that do not fit the device run on the CPU.
    pub fn cpu_offload(mut self, on: bool) -> Self {
        self.cpu_offload = on;
        self
    }

    /// The model file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn raw(&self, arena: &mut Arena) -> Result<sys::sharplight_model_options> {
        let path = path_str(&self.path)?;
        let projector = match &self.projector {
            Some(p) => Some(path_str(p)?),
            None => None,
        };
        Ok(sys::sharplight_model_options {
            struct_size: std::mem::size_of::<sys::sharplight_model_options>() as u32,
            flags: if self.cpu_offload { sys::SHARPLIGHT_MODEL_CPU_OFFLOAD } else { 0 },
            path: arena.str(path)?,
            task: arena.opt(self.task.as_deref())?,
            device: arena.opt(self.device.as_deref())?,
            kv_type: arena.opt(self.kv_type.as_deref())?,
            projector: arena.opt(projector)?,
            kv_tokens: self.kv_tokens,
            context_length: self.context_length,
            slots: self.slots,
            batch_tokens: self.batch_tokens,
            image_tokens: self.image_tokens,
            default_image_tokens: self.default_image_tokens,
            reserved: 0,
        })
    }
}

fn path_str(path: &Path) -> Result<&str> {
    path.to_str().ok_or_else(|| Error::new(Status::InvalidArgument, format!("the path is not UTF-8: {}", path.display())))
}

impl From<&str> for ModelOptions {
    fn from(path: &str) -> ModelOptions {
        ModelOptions::new(path)
    }
}

impl From<PathBuf> for ModelOptions {
    fn from(path: PathBuf) -> ModelOptions {
        ModelOptions::new(path)
    }
}

impl From<&Path> for ModelOptions {
    fn from(path: &Path) -> ModelOptions {
        ModelOptions::new(path)
    }
}

/// Options of [`Model::load_with`].
#[derive(Default)]
pub struct LoadOptions<'a> {
    /// Receives progress on the engine's threads, one call at a time, never after the load returned.
    pub progress: Option<&'a mut (dyn FnMut(&Progress) + Send)>,
    /// Cancels the load (the model stays unloaded).
    pub cancellation: Option<&'a Cancellation>,
}

/// A load phase (`sharplight_phase`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Reading the model file's description.
    Reading,
    /// Building the compute graphs.
    Building,
    /// Planning the placement on the devices.
    Placing,
    /// Kernels: `completed` of `total`, `cached` of them stored already.
    Kernels,
    /// Device programs of the kernels.
    DeviceStage,
    /// Weights read and copied to the device, in bytes.
    Weights,
    /// The end, once.
    Ready,
    /// A phase this crate does not know.
    Other(i32),
}

/// One progress report of a load or precompilation. Phases overlap; each phase's numbers rise.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Progress {
    pub phase: Phase,
    pub completed: u64,
    pub total: u64,
    pub cached: u64,
    /// The device's name.
    pub device: Option<String>,
}

impl Progress {
    /// # Safety
    /// `p` is a valid progress report.
    pub(crate) unsafe fn read(p: *const sys::sharplight_progress) -> Progress {
        type T = sys::sharplight_progress;
        let phase = field!(p, T, phase);
        Progress {
            phase: match phase as u32 {
                sys::SHARPLIGHT_PHASE_READING => Phase::Reading,
                sys::SHARPLIGHT_PHASE_BUILDING => Phase::Building,
                sys::SHARPLIGHT_PHASE_PLACING => Phase::Placing,
                sys::SHARPLIGHT_PHASE_KERNELS => Phase::Kernels,
                sys::SHARPLIGHT_PHASE_DEVICE_STAGE => Phase::DeviceStage,
                sys::SHARPLIGHT_PHASE_WEIGHTS => Phase::Weights,
                sys::SHARPLIGHT_PHASE_READY => Phase::Ready,
                _ => Phase::Other(phase),
            },
            completed: field!(p, T, completed),
            total: field!(p, T, total),
            cached: field!(p, T, cached),
            device: util::opt_string(field!(p, T, device, ptr::null())),
        }
    }
}

pub(crate) struct ModelInner {
    pub(crate) ptr: *mut sys::sharplight_model,
    pub(crate) engine: Engine,
}

// SAFETY: every function of the C API may be called from any thread, concurrently.
unsafe impl Send for ModelInner {}
unsafe impl Sync for ModelInner {}

impl Drop for ModelInner {
    fn drop(&mut self) {
        let lib = self.engine.inner.lib;
        let _ = check(lib, |e| unsafe { lib.sharplight_model_destroy(self.ptr, e) });
    }
}

/// A model of an engine, loaded or not (`sharplight_model`). Cheap to clone (shared); unloaded and released when the last clone is
/// dropped. `Send` and `Sync`: any number of threads may send requests at once (the model runs one per slot,
/// an independent session, one slot by default, and queues the rest).
#[derive(Clone)]
pub struct Model {
    pub(crate) inner: Arc<ModelInner>,
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model").field("ptr", &self.inner.ptr).finish()
    }
}

impl Model {
    pub(crate) fn create(engine: &Engine, options: &ModelOptions) -> Result<Model> {
        let lib = engine.inner.lib;
        let mut arena = Arena::default();
        let raw = options.raw(&mut arena)?;
        let mut model = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_create(engine.inner.ptr, &raw, &mut model, e) })?;
        Ok(Model { inner: Arc::new(ModelInner { ptr: model, engine: engine.clone() }) })
    }

    pub(crate) fn lib(&self) -> &'static sys::SharplightLibrary {
        self.inner.engine.inner.lib
    }

    pub(crate) fn ptr(&self) -> *mut sys::sharplight_model {
        self.inner.ptr
    }

    /// The engine of the model.
    pub fn engine(&self) -> &Engine {
        &self.inner.engine
    }

    /// Loads the model (nothing to do when it is loaded). Blocks until it is loaded.
    pub fn load(&self) -> Result<()> {
        self.load_with(LoadOptions::default())
    }

    /// Loads the model with progress and cancellation.
    pub fn load_with(&self, options: LoadOptions<'_>) -> Result<()> {
        let lib = self.lib();
        let LoadOptions { progress, cancellation } = options;
        let mut sink = ProgressSink { callback: progress, panics: SyncPanics::default() };
        let raw = sys::sharplight_load_options {
            struct_size: std::mem::size_of::<sys::sharplight_load_options>() as u32,
            flags: 0,
            progress: if sink.callback.is_some() { Some(progress_trampoline) } else { None },
            progress_user_data: &mut sink as *mut ProgressSink as *mut c_void,
            cancellation: cancellation.map_or(ptr::null_mut(), |c| c.ptr),
        };
        let status = check(lib, |e| unsafe { lib.sharplight_model_load(self.ptr(), &raw, e) });
        sink.panics.resume();
        status
    }

    /// Unloads the model and returns its device memory; running requests get `drain_ms` milliseconds, then they are cut off.
    pub fn unload(&self, drain_ms: u32) -> Result<()> {
        let lib = self.lib();
        check(lib, |e| unsafe { lib.sharplight_model_unload(self.ptr(), drain_ms, e) })
    }

    /// The model's state and memory.
    pub fn info(&self) -> Result<ModelInfo> {
        let lib = self.lib();
        let mut info = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_get_info(self.ptr(), &mut info, e) })?;
        let r = Owned::new(lib, info)?;
        let p = r.ptr as *const sys::sharplight_model_info;
        type T = sys::sharplight_model_info;
        let state = field!(p, T, state);
        // SAFETY: strings of the result.
        unsafe {
            Ok(ModelInfo {
                state: match state as u32 {
                    sys::SHARPLIGHT_MODEL_UNLOADED => ModelState::Unloaded,
                    sys::SHARPLIGHT_MODEL_LOADING => ModelState::Loading,
                    sys::SHARPLIGHT_MODEL_LOADED => ModelState::Loaded,
                    sys::SHARPLIGHT_MODEL_UNLOADING => ModelState::Unloading,
                    sys::SHARPLIGHT_MODEL_FAILED => ModelState::Failed,
                    _ => ModelState::Other(state),
                },
                resident_bytes: field!(p, T, resident_bytes),
                estimated_bytes: field!(p, T, estimated_bytes),
                idle_ms: field!(p, T, idle_ms),
                path: PathBuf::from(util::string(field!(p, T, path, ptr::null()))),
                device_id: util::opt_string(field!(p, T, device_id, ptr::null())),
                error: util::opt_string(field!(p, T, error, ptr::null())),
                active_requests: field!(p, T, active_requests),
            })
        }
    }

    /// How the loaded model was loaded and compiled ([`Status::InvalidState`] when it is not loaded).
    pub fn load_statistics(&self) -> Result<LoadStatistics> {
        let lib = self.lib();
        let mut stats = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_get_load_statistics(self.ptr(), &mut stats, e) })?;
        let r = Owned::new(lib, stats)?;
        let p = r.ptr as *const sys::sharplight_load_statistics;
        type T = sys::sharplight_load_statistics;
        Ok(LoadStatistics {
            device_count: field!(p, T, device_count),
            reading_ms: field!(p, T, reading_ms),
            building_ms: field!(p, T, building_ms),
            placing_ms: field!(p, T, placing_ms),
            compiling_ms: field!(p, T, compiling_ms),
            device_compiling_ms: field!(p, T, device_compiling_ms),
            uploading_ms: field!(p, T, uploading_ms),
            kernels: field!(p, T, kernels),
            kernels_from_cache: field!(p, T, kernels_from_cache),
            pipelines: field!(p, T, pipelines),
            pipelines_from_device_code: field!(p, T, pipelines_from_device_code),
            rejected_device_code: field!(p, T, rejected_device_code),
            pipeline_ms: field!(p, T, pipeline_ms),
            model_artifact_entries: field!(p, T, model_artifact_entries),
        })
    }

    /// What the loaded model offers for its task: voices, languages, labels, dimensions, sample rate, ...
    pub fn task_info(&self) -> Result<TaskInfo> {
        let lib = self.lib();
        let mut info = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_get_task_info(self.ptr(), &mut info, e) })?;
        let r = Owned::new(lib, info)?;
        let p = r.ptr as *const sys::sharplight_task_info;
        type T = sys::sharplight_task_info;
        let flags = field!(p, T, flags);
        let prompt_count = field!(p, T, prompt_count);
        // SAFETY: strings and arrays of the result with their counts.
        unsafe {
            let names = util::strings(field!(p, T, prompt_names, ptr::null()), prompt_count);
            let texts = util::strings(field!(p, T, prompts, ptr::null()), prompt_count);
            Ok(TaskInfo {
                task: util::string(field!(p, T, task, ptr::null())),
                model_name: util::string(field!(p, T, model_name, ptr::null())),
                architecture: util::string(field!(p, T, architecture, ptr::null())),
                dimensions: field!(p, T, dimensions),
                sample_rate: field!(p, T, sample_rate),
                channels: field!(p, T, channels),
                max_sequence_length: field!(p, T, max_sequence_length),
                voices: util::strings(field!(p, T, voices, ptr::null()), field!(p, T, voice_count)),
                languages: util::strings(field!(p, T, languages, ptr::null()), field!(p, T, language_count)),
                labels: util::strings(field!(p, T, labels, ptr::null()), field!(p, T, label_count)),
                prompts: names.into_iter().zip(texts).collect(),
                guidance_scales: util::slice(field!(p, T, guidance_scales, ptr::null()), field!(p, T, guidance_scale_count)),
                detects_language: flags & sys::SHARPLIGHT_TASK_INFO_DETECTS_LANGUAGE != 0,
                requires_language: flags & sys::SHARPLIGHT_TASK_INFO_REQUIRES_LANGUAGE != 0,
                translates: flags & sys::SHARPLIGHT_TASK_INFO_TRANSLATES != 0,
                scores_images: flags & sys::SHARPLIGHT_TASK_INFO_SCORES_IMAGES != 0,
            })
        }
    }
}

/// The state of a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelState {
    Unloaded,
    Loading,
    Loaded,
    Unloading,
    /// The last load failed ([`ModelInfo::error`] says why); a new load may be tried.
    Failed,
    Other(i32),
}

/// The result of [`Model::info`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub state: ModelState,
    /// Device memory it holds (loaded).
    pub resident_bytes: u64,
    /// Its estimated footprint, from the last load.
    pub estimated_bytes: u64,
    /// Since it was loaded or last used (loaded), else 0.
    pub idle_ms: u64,
    /// The model file, absolute.
    pub path: PathBuf,
    /// Where it is or was last loaded.
    pub device_id: Option<String>,
    /// Why the last load failed.
    pub error: Option<String>,
    pub active_requests: i32,
}

/// The result of [`Model::load_statistics`]; phases overlap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadStatistics {
    pub device_count: u32,
    pub reading_ms: u64,
    pub building_ms: u64,
    pub placing_ms: u64,
    pub compiling_ms: u64,
    pub device_compiling_ms: u64,
    pub uploading_ms: u64,
    pub kernels: u64,
    pub kernels_from_cache: u64,
    pub pipelines: u64,
    pub pipelines_from_device_code: u64,
    pub rejected_device_code: u64,
    pub pipeline_ms: u64,
    pub model_artifact_entries: u64,
}

/// The result of [`Model::task_info`]; what does not apply to the task is empty / 0.
#[derive(Debug, Clone, PartialEq)]
pub struct TaskInfo {
    /// The task the model was created with ("chat" for a chat model).
    pub task: String,
    pub model_name: String,
    pub architecture: String,
    /// Embedding size (vocabulary size of a sparse embedder).
    pub dimensions: i32,
    /// Hz of the audio the model takes or produces.
    pub sample_rate: i32,
    pub channels: i32,
    /// Tokens per input (text tasks).
    pub max_sequence_length: i32,
    pub voices: Vec<String>,
    pub languages: Vec<String>,
    pub labels: Vec<String>,
    /// Text embedding: prompt names and the text each prepends.
    pub prompts: Vec<(String, String)>,
    /// Speech synthesis: the guidance scales the model was distilled for.
    pub guidance_scales: Vec<f32>,
    /// Speech recognition: detects the spoken language.
    pub detects_language: bool,
    /// Speech recognition: a request must name one of `languages`.
    pub requires_language: bool,
    /// Speech recognition: translates into English.
    pub translates: bool,
    /// Span scoring: prompts may have images.
    pub scores_images: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_options_carry_the_image_budgets() {
        let mut arena = Arena::default();
        let plain = ModelOptions::new("model.gguf").raw(&mut arena).unwrap();
        assert_eq!((plain.image_tokens, plain.default_image_tokens), (0, 0));
        let raw = ModelOptions::new("model.gguf").image_tokens(2048).default_image_tokens(512).raw(&mut arena).unwrap();
        assert_eq!((raw.struct_size, raw.image_tokens, raw.default_image_tokens), (80, 2048, 512));
    }
}
