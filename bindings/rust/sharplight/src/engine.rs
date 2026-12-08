//! Engines and devices (docs/c-api.md, "Engine", "Devices", "Plan-fit", "Precompile").
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};
use std::fmt;
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;

use sharplight_sys as sys;

use crate::error::{check, lib, Error, Result, Status};
use crate::model::{Model, ModelOptions, Progress};
use crate::util::{self, field, Arena, Owned, SyncPanics};
use crate::Cancellation;

/// How much the engine reports (`sharplight_log_level`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LogLevel {
    Trace = 1,
    /// Includes the engine's diagnostic lines.
    Debug = 2,
    Info = 3,
    Warning = 4,
    Error = 5,
}

impl LogLevel {
    fn from_raw(level: i32) -> LogLevel {
        match level {
            1 => LogLevel::Trace,
            2 => LogLevel::Debug,
            3 => LogLevel::Info,
            4 => LogLevel::Warning,
            _ => LogLevel::Error,
        }
    }
}

type LogFn = dyn Fn(LogLevel, &str, &str) + Send + Sync;

/// Options of [`Engine::new`] (`sharplight_engine_options`). The process-wide settings (Vulkan library and devices, memory limits,
/// feature toggles) apply to every engine of the process; a second engine with other values fails (docs/c-api.md, "Process-wide
/// settings").
#[derive(Default)]
pub struct EngineOptions {
    storage_root: Option<PathBuf>,
    providers: Vec<String>,
    log_level: Option<LogLevel>,
    on_log: Option<Box<LogFn>>,
    vulkan_library: Option<String>,
    vulkan_devices: Vec<u32>,
    device_memory_limit: u64,
    max_allocation: u64,
    feature_toggles: Vec<String>,
}

impl EngineOptions {
    /// The defaults: storage in the user's cache folder, every provider, logs at [`LogLevel::Info`] to stderr.
    pub fn new() -> EngineOptions {
        EngineOptions::default()
    }

    /// The folder for configuration and compiled kernels (created when missing). Default: `sharplight/rust` in the user's cache folder
    /// (`SHARPLIGHT_RUST_STORAGE` overrides it).
    pub fn storage_root(mut self, path: impl Into<PathBuf>) -> Self {
        self.storage_root = Some(path.into());
        self
    }

    /// The providers to register, in order ("cuda", "vulkan", "metal", "cpu"); none = all of them.
    pub fn providers<S: Into<String>>(mut self, providers: impl IntoIterator<Item = S>) -> Self {
        self.providers = providers.into_iter().map(Into::into).collect();
        self
    }

    /// The lowest level reported (default [`LogLevel::Info`]).
    pub fn log_level(mut self, level: LogLevel) -> Self {
        self.log_level = Some(level);
        self
    }

    /// Receives the engine's log messages `(level, category, message)` instead of stderr. Called on any thread, also on several at
    /// once, until the engine is dropped; return quickly. A panic in it is swallowed.
    pub fn on_log(mut self, callback: impl Fn(LogLevel, &str, &str) + Send + Sync + 'static) -> Self {
        self.on_log = Some(Box::new(callback));
        self
    }

    /// macOS and Android: the Vulkan library to load (process-wide).
    pub fn vulkan_library(mut self, path: impl Into<String>) -> Self {
        self.vulkan_library = Some(path.into());
        self
    }

    /// Vulkan enumeration indices of the devices to list (process-wide).
    pub fn vulkan_devices(mut self, devices: impl IntoIterator<Item = u32>) -> Self {
        self.vulkan_devices = devices.into_iter().collect();
        self
    }

    /// Bytes each device may hold, as if it had no more (process-wide); 0 = all.
    pub fn device_memory_limit(mut self, bytes: u64) -> Self {
        self.device_memory_limit = bytes;
        self
    }

    /// The largest single device allocation in bytes (process-wide); 0 = the driver's.
    pub fn max_allocation(mut self, bytes: u64) -> Self {
        self.max_allocation = bytes;
        self
    }

    /// Feature toggles, `"NAME=VALUE"` each (process-wide).
    pub fn feature_toggles<S: Into<String>>(mut self, toggles: impl IntoIterator<Item = S>) -> Self {
        self.feature_toggles = toggles.into_iter().map(Into::into).collect();
        self
    }
}

/// The default storage root: `sharplight/rust` in the user's cache folder, or `SHARPLIGHT_RUST_STORAGE`.
pub fn default_storage_root() -> PathBuf {
    if let Some(dir) = std::env::var_os("SHARPLIGHT_RUST_STORAGE").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    let home = || std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    let cache = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from).or_else(|| home().map(|h| h.join("AppData").join("Local")))
    } else if cfg!(target_os = "macos") {
        home().map(|h| h.join("Library").join("Caches"))
    } else {
        std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()).map(PathBuf::from).or_else(|| home().map(|h| h.join(".cache")))
    };
    cache.unwrap_or_else(std::env::temp_dir).join("sharplight").join("rust")
}

pub(crate) struct EngineInner {
    pub(crate) lib: &'static sys::SharplightLibrary,
    pub(crate) ptr: *mut sys::sharplight_engine,
    // Kept until the engine is destroyed: the library calls it until then.
    _log: Option<Box<Box<LogFn>>>,
}

// SAFETY: every function of the C API may be called from any thread, concurrently; the log callback is Send + Sync.
unsafe impl Send for EngineInner {}
unsafe impl Sync for EngineInner {}

impl Drop for EngineInner {
    fn drop(&mut self) {
        // Models hold the engine (Arc), so none is left when this runs.
        let _ = check(self.lib, |e| unsafe { self.lib.sharplight_engine_destroy(self.ptr, e) });
    }
}

unsafe extern "C" fn log_trampoline(user_data: *mut c_void, level: i32, category: *const c_char, message: *const c_char) {
    let callback = &*(user_data as *const Box<LogFn>);
    let _ = panic::catch_unwind(AssertUnwindSafe(|| {
        callback(LogLevel::from_raw(level), &util::string(category), &util::string(message));
    }));
}

/// An engine: the devices of its providers and the models loaded on them (`sharplight_engine`). Cheap to clone (shared); destroyed
/// when the last clone and the last of its models are dropped. `Send` and `Sync`.
#[derive(Clone)]
pub struct Engine {
    pub(crate) inner: Arc<EngineInner>,
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine").field("ptr", &self.inner.ptr).finish()
    }
}

impl Engine {
    /// An engine with the default options. Opens no device and loads no model.
    pub fn new() -> Result<Engine> {
        Engine::with_options(EngineOptions::default())
    }

    /// An engine with these options.
    pub fn with_options(options: EngineOptions) -> Result<Engine> {
        let lib = lib()?;
        let mut arena = Arena::default();
        let root = options.storage_root.unwrap_or_else(default_storage_root);
        let root = std::path::absolute(&root).unwrap_or(root);
        let root_str = root
            .to_str()
            .ok_or_else(|| Error::new(Status::InvalidArgument, format!("the storage root is not UTF-8: {}", root.display())))?;
        let log = options.on_log.map(Box::new);
        let raw = sys::sharplight_engine_options {
            struct_size: std::mem::size_of::<sys::sharplight_engine_options>() as u32,
            abi_version: sys::SHARPLIGHT_ABI_VERSION,
            storage_root: arena.str(root_str)?,
            providers: arena.strs(&options.providers)?,
            provider_count: options.providers.len(),
            log_callback: if log.is_some() { Some(log_trampoline) } else { None },
            log_user_data: log.as_ref().map_or(ptr::null_mut(), |b| &**b as *const Box<LogFn> as *mut c_void),
            vulkan_library: arena.opt(options.vulkan_library.as_deref())?,
            vulkan_devices: if options.vulkan_devices.is_empty() { ptr::null() } else { options.vulkan_devices.as_ptr() },
            vulkan_device_count: options.vulkan_devices.len(),
            device_memory_limit: options.device_memory_limit,
            max_allocation: options.max_allocation,
            feature_toggles: arena.strs(&options.feature_toggles)?,
            feature_toggle_count: options.feature_toggles.len(),
            log_level: options.log_level.unwrap_or(LogLevel::Info) as i32,
            reserved: 0,
        };
        let mut engine = ptr::null_mut();
        // SAFETY: the options and everything they point to live during the call (they are copied).
        check(lib, |e| unsafe { lib.sharplight_engine_create(&raw, &mut engine, e) })?;
        Ok(Engine { inner: Arc::new(EngineInner { lib, ptr: engine, _log: log }) })
    }

    /// The devices of the available providers, GPUs first. Opens no device.
    pub fn devices(&self) -> Result<Vec<Device>> {
        let lib = self.inner.lib;
        let mut list = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_engine_get_devices(self.inner.ptr, &mut list, e) })?;
        let list = Owned::new(lib, list)?;
        // SAFETY: a valid list; the devices are walked by their stride.
        unsafe {
            let count = (*list.ptr).count;
            let stride = (*list.ptr).device_size;
            Ok((0..count).map(|i| Device::read(sys::at((*list.ptr).devices, stride, i))).collect())
        }
    }

    /// Resolves a device selection: "auto", "gpu", "cpu", a provider name ("cuda", "vulkan", ...) or a device id ("cuda:1").
    pub fn select_device(&self, selection: &str) -> Result<Device> {
        let lib = self.inner.lib;
        let mut arena = Arena::default();
        let selection = arena.str(selection)?;
        let mut device = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_engine_select_device(self.inner.ptr, selection, &mut device, e) })?;
        let device = Owned::new(lib, device)?;
        // SAFETY: a valid device.
        Ok(unsafe { Device::read(device.ptr) })
    }

    /// Whether a device loss needs a process restart (docs/c-api.md, "Device loss"); `None` when no such loss happened.
    pub fn restart_required(&self) -> Result<Option<RestartRequired>> {
        let lib = self.inner.lib;
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_engine_get_restart_required(self.inner.ptr, &mut result, e) })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_restart_required;
        if field!(p, sys::sharplight_restart_required, restart_required) == 0 {
            return Ok(None);
        }
        // SAFETY: strings of the result.
        unsafe {
            Ok(Some(RestartRequired {
                device_id: util::string(field!(p, sys::sharplight_restart_required, device_id, ptr::null())),
                reason: util::string(field!(p, sys::sharplight_restart_required, reason, ptr::null())),
                device_count: field!(p, sys::sharplight_restart_required, device_count),
            }))
        }
    }

    /// Whether a model with these options fits the device it would load on. Reads only the start of the file; loads nothing.
    pub fn plan_fit(&self, options: &ModelOptions) -> Result<Fit> {
        let lib = self.inner.lib;
        let mut arena = Arena::default();
        let raw = options.raw(&mut arena)?;
        let mut fit = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_engine_plan_fit(self.inner.ptr, &raw, &mut fit, e) })?;
        let fit = Owned::new(lib, fit)?;
        Ok(Fit::read(fit.ptr))
    }

    /// Compiles a model for the device it would load on and stores the code where later loads find it. Blocks until done.
    pub fn precompile(&self, options: &ModelOptions, precompile: PrecompileOptions<'_>) -> Result<PrecompileResult> {
        let lib = self.inner.lib;
        let mut arena = Arena::default();
        let raw_model = options.raw(&mut arena)?;
        let PrecompileOptions { into_package, progress, cancellation } = precompile;
        let mut sink = ProgressSink { callback: progress, panics: SyncPanics::default() };
        let raw = sys::sharplight_precompile_options {
            struct_size: std::mem::size_of::<sys::sharplight_precompile_options>() as u32,
            flags: if into_package { sys::SHARPLIGHT_PRECOMPILE_INTO_PACKAGE } else { 0 },
            progress: if sink.callback.is_some() { Some(progress_trampoline) } else { None },
            progress_user_data: &mut sink as *mut ProgressSink as *mut c_void,
            cancellation: cancellation.map_or(ptr::null_mut(), |c| c.ptr),
        };
        let mut result = ptr::null_mut();
        let status = check(lib, |e| unsafe { lib.sharplight_engine_precompile(self.inner.ptr, &raw_model, &raw, &mut result, e) });
        sink.panics.resume();
        status?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_precompile_result;
        type T = sys::sharplight_precompile_result;
        Ok(PrecompileResult {
            device_count: field!(p, T, device_count),
            kernels: field!(p, T, kernels),
            kernels_compiled: field!(p, T, kernels_compiled),
            device_programs: field!(p, T, device_programs),
            device_programs_reused: {
                let v = field!(p, T, device_programs_reused, -1);
                if v < 0 {
                    None
                } else {
                    Some(v as u64)
                }
            },
            device_code_bytes: field!(p, T, device_code_bytes),
            duration_ms: field!(p, T, duration_ms),
            kernels_ms: field!(p, T, kernels_ms),
            device_stage_ms: field!(p, T, device_stage_ms),
            // SAFETY: a string of the result.
            device_id: unsafe { util::string(field!(p, T, device_id, ptr::null())) },
        })
    }

    /// A model of this engine from its options. Loads nothing yet: call [`Model::load`].
    pub fn create_model(&self, options: &ModelOptions) -> Result<Model> {
        Model::create(self, options)
    }

    /// Creates and loads a model (no progress, not cancellable; use [`Engine::create_model`] and [`Model::load_with`] for those).
    pub fn load_model(&self, options: &ModelOptions) -> Result<Model> {
        let model = self.create_model(options)?;
        model.load()?;
        Ok(model)
    }
}

/// Options of [`Engine::precompile`].
#[derive(Default)]
pub struct PrecompileOptions<'a> {
    /// Store into the model's `.slm` package instead of the engine's artifact store.
    pub into_package: bool,
    /// Receives progress on the engine's threads, one call at a time.
    pub progress: Option<&'a mut (dyn FnMut(&Progress) + Send)>,
    /// Cancels the compilation.
    pub cancellation: Option<&'a Cancellation>,
}

pub(crate) struct ProgressSink<'a> {
    pub(crate) callback: Option<&'a mut (dyn FnMut(&Progress) + Send)>,
    pub(crate) panics: SyncPanics,
}

pub(crate) unsafe extern "C" fn progress_trampoline(user_data: *mut c_void, progress: *const sys::sharplight_progress) {
    let sink = &mut *(user_data as *mut ProgressSink);
    let progress = Progress::read(progress);
    let ProgressSink { callback, panics } = sink;
    if let Some(callback) = callback.as_mut() {
        panics.guard(|| callback(&progress));
    }
}

/// The kind of a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    Other,
    Cpu,
    IntegratedGpu,
    DiscreteGpu,
    VirtualGpu,
}

/// A device of a provider (`sharplight_device`).
#[derive(Debug, Clone, PartialEq)]
pub struct Device {
    /// "provider:index", for device selections.
    pub id: String,
    pub provider: String,
    pub name: String,
    pub kind: DeviceKind,
    /// "" when unknown.
    pub vendor: String,
    /// "" when unknown.
    pub driver: String,
    /// Equal for the same GPU under several providers; `None` when unknown.
    pub uuid: Option<String>,
    pub total_memory: u64,
    /// What this process can still allocate.
    pub free_memory: u64,
    /// Measured (true) or an estimate.
    pub free_memory_is_exact: bool,
    /// Detected optional features, sorted.
    pub features: Vec<String>,
    /// Provider-specific details by name (#2395), e.g. the CPU device's `native_cpu_library` ("loaded" or why not); empty with a
    /// library older than the fields. Informational: names and values may change between versions.
    pub capabilities: BTreeMap<String, String>,
}

impl Device {
    /// # Safety
    /// `p` is a valid device.
    unsafe fn read(p: *const sys::sharplight_device) -> Device {
        type T = sys::sharplight_device;
        Device {
            id: util::string(field!(p, T, id, ptr::null())),
            provider: util::string(field!(p, T, provider, ptr::null())),
            name: util::string(field!(p, T, name, ptr::null())),
            kind: match field!(p, T, kind) as u32 {
                sys::SHARPLIGHT_DEVICE_CPU => DeviceKind::Cpu,
                sys::SHARPLIGHT_DEVICE_INTEGRATED_GPU => DeviceKind::IntegratedGpu,
                sys::SHARPLIGHT_DEVICE_DISCRETE_GPU => DeviceKind::DiscreteGpu,
                sys::SHARPLIGHT_DEVICE_VIRTUAL_GPU => DeviceKind::VirtualGpu,
                _ => DeviceKind::Other,
            },
            vendor: util::string(field!(p, T, vendor, ptr::null())),
            driver: util::string(field!(p, T, driver, ptr::null())),
            uuid: util::opt_string(field!(p, T, uuid, ptr::null())),
            total_memory: field!(p, T, total_memory),
            free_memory: field!(p, T, free_memory),
            free_memory_is_exact: field!(p, T, free_memory_is_exact) != 0,
            features: util::strings(field!(p, T, features, ptr::null()), field!(p, T, feature_count) as usize),
            capabilities: {
                let count = field!(p, T, capability_count) as usize;
                let names = util::strings(field!(p, T, capability_names, ptr::null()), count);
                let values = util::strings(field!(p, T, capability_values, ptr::null()), count);
                names.into_iter().zip(values).collect()
            },
        }
    }
}

/// A device loss that needs a process restart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestartRequired {
    /// The first such device.
    pub device_id: String,
    /// The driver's message.
    pub reason: String,
    /// Devices with such a loss.
    pub device_count: u32,
}

/// Whether a model fits (`sharplight_fit_verdict`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FitVerdict {
    Fits,
    FitsAfterUnloading,
    NeedsOffload,
    DoesNotFit,
}

/// The result of [`Engine::plan_fit`].
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    pub verdict: FitVerdict,
    pub required_bytes: u64,
    pub available_bytes: u64,
    pub free_bytes: u64,
    pub total_bytes: u64,
    pub reserve_bytes: u64,
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub activation_bytes: u64,
    /// Share of the model on the CPU, 0..1.
    pub cpu_share: f64,
    pub device_id: String,
    pub device_name: String,
    /// A load with these options succeeds.
    pub loads_as_configured: bool,
}

impl Fit {
    fn read(p: *const sys::sharplight_fit) -> Fit {
        type T = sys::sharplight_fit;
        Fit {
            verdict: match field!(p, T, verdict) as u32 {
                sys::SHARPLIGHT_FIT_FITS => FitVerdict::Fits,
                sys::SHARPLIGHT_FIT_FITS_AFTER_UNLOADING => FitVerdict::FitsAfterUnloading,
                sys::SHARPLIGHT_FIT_NEEDS_OFFLOAD => FitVerdict::NeedsOffload,
                _ => FitVerdict::DoesNotFit,
            },
            required_bytes: field!(p, T, required_bytes),
            available_bytes: field!(p, T, available_bytes),
            free_bytes: field!(p, T, free_bytes),
            total_bytes: field!(p, T, total_bytes),
            reserve_bytes: field!(p, T, reserve_bytes),
            weight_bytes: field!(p, T, weight_bytes),
            kv_bytes: field!(p, T, kv_bytes),
            activation_bytes: field!(p, T, activation_bytes),
            cpu_share: field!(p, T, cpu_share),
            // SAFETY: strings of the result.
            device_id: unsafe { util::string(field!(p, T, device_id, ptr::null())) },
            device_name: unsafe { util::string(field!(p, T, device_name, ptr::null())) },
            loads_as_configured: field!(p, T, loads_as_configured) != 0,
        }
    }
}

/// The result of [`Engine::precompile`], summed over the devices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecompileResult {
    pub device_count: u32,
    pub kernels: u64,
    pub kernels_compiled: u64,
    pub device_programs: u64,
    /// `None` = unknown (the driver keeps its own cache).
    pub device_programs_reused: Option<u64>,
    pub device_code_bytes: u64,
    pub duration_ms: u64,
    pub kernels_ms: u64,
    pub device_stage_ms: u64,
    pub device_id: String,
}
