// Sharplight C++ bindings: versions, cancellation, engine, devices, plan-fit, precompile, model options and model state.
#pragma once

#include "detail.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sharplight {

class Model;

/// SHARPLIGHT_ABI_VERSION of the header these bindings were compiled with.
inline constexpr uint32_t header_abi_version = SHARPLIGHT_ABI_VERSION;

/// The library's SHARPLIGHT_ABI_VERSION. An engine refuses a library whose number differs from header_abi_version
/// (Status::abi_mismatch).
inline uint32_t abi_version() noexcept {
    return sharplight_abi_version();
}

/// The Sharplight version with the commit, e.g. "0.6.12-alpha+a1b2c3d4e5".
inline std::string version() {
    return detail::str(sharplight_version());
}

namespace detail {

struct CancellationState {
    sharplight_cancellation *handle = nullptr;

    CancellationState() = default;
    CancellationState(const CancellationState &) = delete;
    CancellationState &operator=(const CancellationState &) = delete;

    ~CancellationState() {
        if (handle != nullptr && may_release()) {
            sharplight_cancellation_destroy(handle, nullptr);
        }
    }
};

} // namespace detail

/// Cancels the loads, preparations and requests it is passed to (sharplight_cancellation). Copies share one cancellation; any thread,
/// also from a callback. Once cancelled, it stays cancelled: later calls given it end at once with Status::cancelled.
class Cancellation {
public:
    Cancellation() : state_(std::make_shared<detail::CancellationState>()) {
        detail::check([&](char **e) { return sharplight_cancellation_create(&state_->handle, e); });
    }

    /// Cancels every call it was passed to. Never throws.
    void cancel() const noexcept { sharplight_cancellation_cancel(state_->handle, nullptr); }

    /// The C handle, for calls of the C API.
    sharplight_cancellation *handle() const noexcept { return state_->handle; }

private:
    std::shared_ptr<detail::CancellationState> state_;
};

namespace detail {

inline sharplight_cancellation *handle(const std::optional<Cancellation> &cancellation) {
    return cancellation ? cancellation->handle() : nullptr;
}

} // namespace detail

/// Log levels (sharplight_log_level).
enum class LogLevel : int32_t {
    trace = SHARPLIGHT_LOG_TRACE,
    debug = SHARPLIGHT_LOG_DEBUG,
    info = SHARPLIGHT_LOG_INFO,
    warning = SHARPLIGHT_LOG_WARNING,
    error = SHARPLIGHT_LOG_ERROR,
};

/// Receives the engine's log messages: level, category, message (borrowed: valid during the call). Called on any thread, also on several
/// at once, until the engine is destroyed; must return quickly. What it throws is swallowed.
using LogCallback = std::function<void(LogLevel, std::string_view, std::string_view)>;

/// Options of an engine (sharplight_engine_options). Paths are UTF-8.
struct EngineOptions {
    /// The folder for configuration, kernel caches and other files the engine writes; empty = default_storage_root().
    std::string storage_root;
    /// Providers to register ("metal", "vulkan", "cuda", "cpu"), in this order; empty = all of the library's.
    std::vector<std::string> providers;
    /// The lowest level reported.
    LogLevel log_level = LogLevel::info;
    /// Receives log messages; empty = they go to stderr.
    LogCallback on_log;
    /// Process-wide settings (docs/c-api.md, "Process-wide settings"): they apply to every engine of the process; an engine created with a
    /// value other than the one in use fails with Status::invalid_state.
    std::optional<std::string> vulkan_library;
    std::vector<uint32_t> vulkan_devices;
    uint64_t device_memory_limit = 0;
    uint64_t max_allocation = 0;
    /// "NAME=VALUE" switches (with or without the SHARPLIGHT_ prefix).
    std::vector<std::string> feature_toggles;
};

/// The default storage root: `sharplight/cpp` in the user's cache folder, or SHARPLIGHT_CPP_STORAGE when set.
inline std::string default_storage_root() {
    auto env = [](const char *name) -> std::optional<std::filesystem::path> {
        std::string value = detail::env(name);
        if (value.empty()) {
            return std::nullopt;
        }
        return std::filesystem::path(value);
    };
    if (auto dir = env("SHARPLIGHT_CPP_STORAGE")) {
        return dir->string();
    }
    std::optional<std::filesystem::path> cache;
#if defined(_WIN32)
    cache = env("LOCALAPPDATA");
    if (!cache) {
        if (auto home = env("USERPROFILE")) {
            cache = *home / "AppData" / "Local";
        }
    }
#elif defined(__APPLE__)
    if (auto home = env("HOME")) {
        cache = *home / "Library" / "Caches";
    }
#else
    cache = env("XDG_CACHE_HOME");
    if (!cache) {
        if (auto home = env("HOME")) {
            cache = *home / ".cache";
        }
    }
#endif
    std::filesystem::path root = cache ? *cache : std::filesystem::temp_directory_path();
    return (root / "sharplight" / "cpp").string();
}

/// Kinds of devices (sharplight_device_kind); the library may report other values.
enum class DeviceKind : int32_t {
    other = SHARPLIGHT_DEVICE_OTHER,
    cpu = SHARPLIGHT_DEVICE_CPU,
    integrated_gpu = SHARPLIGHT_DEVICE_INTEGRATED_GPU,
    discrete_gpu = SHARPLIGHT_DEVICE_DISCRETE_GPU,
    virtual_gpu = SHARPLIGHT_DEVICE_VIRTUAL_GPU,
};

/// A device (sharplight_device).
struct Device {
    DeviceKind kind = DeviceKind::other;
    /// "provider:index", for device selection.
    std::string id;
    std::string provider;
    std::string name;
    std::string vendor;
    std::string driver;
    /// Equal for the same GPU under several providers; nullopt when unknown.
    std::optional<std::string> uuid;
    uint64_t total_memory = 0;
    /// What this process can still allocate.
    uint64_t free_memory = 0;
    /// true = measured, false = an estimate.
    bool free_memory_is_exact = false;
    /// Detected optional features, sorted.
    std::vector<std::string> features;
    /// Provider-specific details by name (#2395), e.g. the CPU device's "native_cpu_library" ("loaded" or why not); empty with a library
    /// older than the fields. Informational: names and values may change between versions.
    std::map<std::string, std::string> capabilities;
};

/// A device loss that needs a process restart (sharplight_restart_required).
struct RestartRequired {
    std::string device_id;
    std::string reason;
    uint32_t device_count = 0;
};

/// Verdicts of plan-fit (sharplight_fit_verdict).
enum class FitVerdict : int32_t {
    fits = SHARPLIGHT_FIT_FITS,
    fits_after_unloading = SHARPLIGHT_FIT_FITS_AFTER_UNLOADING,
    needs_offload = SHARPLIGHT_FIT_NEEDS_OFFLOAD,
    does_not_fit = SHARPLIGHT_FIT_DOES_NOT_FIT,
};

/// Whether a model fits its device (sharplight_fit).
struct Fit {
    FitVerdict verdict = FitVerdict::does_not_fit;
    uint64_t required_bytes = 0;
    uint64_t available_bytes = 0;
    uint64_t free_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t reserve_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t activation_bytes = 0;
    double cpu_share = 0;
    std::string device_id;
    std::string device_name;
    /// A load with these options succeeds (it fits, or offloads as allowed).
    bool loads_as_configured = false;
};

/// Load phases (sharplight_phase).
enum class Phase : int32_t {
    reading = SHARPLIGHT_PHASE_READING,
    building = SHARPLIGHT_PHASE_BUILDING,
    placing = SHARPLIGHT_PHASE_PLACING,
    kernels = SHARPLIGHT_PHASE_KERNELS,
    device_stage = SHARPLIGHT_PHASE_DEVICE_STAGE,
    weights = SHARPLIGHT_PHASE_WEIGHTS,
    ready = SHARPLIGHT_PHASE_READY,
};

/// One progress report of a load or precompile (sharplight_progress).
struct Progress {
    Phase phase = Phase::reading;
    uint64_t completed = 0;
    uint64_t total = 0;
    /// Kernels: of `completed`, stored already.
    uint64_t cached = 0;
    /// The device's name, or nullopt.
    std::optional<std::string> device;
};

/// Receives progress on the engine's threads, one call at a time, never after the call returned. What it throws ends nothing by itself
/// (pass a Cancellation and cancel it for that); the exception is rethrown once the call returned.
using ProgressCallback = std::function<void(const Progress &)>;

/// What a model is loaded with (sharplight_model_options); also the input of Engine::plan_fit and Engine::precompile.
struct ModelOptions {
    /// The model file (.gguf, .slm), UTF-8.
    std::string path;
    /// What the model does: nullopt = "chat"; "speech-recognition", "text-embedding", "text-reranking", "text-classification",
    /// "speech-synthesis", ... (docs/c-api.md, "Tasks").
    std::optional<std::string> task;
    /// A device selection: "auto" (nullopt), "gpu", "cpu", a provider or a device id.
    std::optional<std::string> device;
    /// The KV cache type ("f16", "bf16", "q8_0", ...); nullopt = the model's default.
    std::optional<std::string> kv_type;
    /// The vision projector file (mmproj); nullopt = the one next to the model.
    std::optional<std::string> projector;
    /// KV budget of a batching engine (the open sequential engine ignores it); 0 = every slot's full context.
    int64_t kv_tokens = 0;
    /// Tokens per sequence; 0 = 4096.
    int32_t context_length = 0;
    /// Concurrent requests (independent sessions, the rest queued; fixed at load); 0 = 1.
    int32_t slots = 0;
    /// Prompt tokens per step; 0 = automatic.
    int32_t batch_tokens = 0;
    /// Vision chat models: the most tokens one image becomes, the bound the vision encoder is compiled for (fixed at load); 0 = the model's
    /// own budget (at most 1,024).
    int32_t image_tokens = 0;
    /// Vision chat models: the budget of image parts without a detail level or max_tokens, within the bound; 0 = the bound.
    int32_t default_image_tokens = 0;
    /// Layers that do not fit the device run on the CPU.
    bool cpu_offload = false;

    ModelOptions() = default;

    /// A model file as a chat model on device "auto".
    explicit ModelOptions(std::string path_) : path(std::move(path_)) {}

    /// A model file with a task.
    ModelOptions(std::string path_, std::string task_) : path(std::move(path_)), task(std::move(task_)) {}
};

/// Options of Engine::precompile (sharplight_precompile_options).
struct PrecompileOptions {
    /// Store into the model's .slm package instead of the engine's artifact store.
    bool into_package = false;
    ProgressCallback on_progress;
    std::optional<Cancellation> cancellation;
};

/// The result of Engine::precompile, summed over the devices of the placement (sharplight_precompile_result).
struct PrecompileResult {
    uint32_t device_count = 0;
    uint64_t kernels = 0;
    uint64_t kernels_compiled = 0;
    uint64_t device_programs = 0;
    /// -1 = unknown (the driver keeps its own cache).
    int64_t device_programs_reused = 0;
    uint64_t device_code_bytes = 0;
    uint64_t duration_ms = 0;
    uint64_t kernels_ms = 0;
    uint64_t device_stage_ms = 0;
    std::string device_id;
};

/// Options of Model::load (sharplight_load_options).
struct LoadOptions {
    ProgressCallback on_progress;
    std::optional<Cancellation> cancellation;
};

/// States of a model (sharplight_model_state).
enum class ModelState : int32_t {
    unloaded = SHARPLIGHT_MODEL_UNLOADED,
    loading = SHARPLIGHT_MODEL_LOADING,
    loaded = SHARPLIGHT_MODEL_LOADED,
    unloading = SHARPLIGHT_MODEL_UNLOADING,
    failed = SHARPLIGHT_MODEL_FAILED,
};

/// A model's state and memory (sharplight_model_info).
struct ModelInfo {
    ModelState state = ModelState::unloaded;
    uint64_t resident_bytes = 0;
    uint64_t estimated_bytes = 0;
    uint64_t idle_ms = 0;
    /// The model file as an absolute path.
    std::string path;
    /// Where it is or was last loaded; nullopt before the first load.
    std::optional<std::string> device_id;
    /// Why the last load failed (ModelState::failed).
    std::optional<std::string> error;
    int32_t active_requests = 0;
};

/// How the loaded model was loaded and compiled (sharplight_load_statistics).
struct LoadStatistics {
    uint32_t device_count = 0;
    uint64_t reading_ms = 0;
    uint64_t building_ms = 0;
    uint64_t placing_ms = 0;
    uint64_t compiling_ms = 0;
    uint64_t device_compiling_ms = 0;
    uint64_t uploading_ms = 0;
    uint64_t kernels = 0;
    uint64_t kernels_from_cache = 0;
    uint64_t pipelines = 0;
    uint64_t pipelines_from_device_code = 0;
    uint64_t rejected_device_code = 0;
    uint64_t pipeline_ms = 0;
    uint64_t model_artifact_entries = 0;
};

/// A named prompt of a text embedding model (TaskInfo::prompts).
struct NamedPrompt {
    std::string name;
    std::string text;
};

/// What a loaded model offers for its task (sharplight_task_info).
struct TaskInfo {
    /// The task the model was created with; "chat" for a chat model.
    std::string task;
    std::string model_name;
    std::string architecture;
    /// Speech recognition: detects the spoken language.
    bool detects_language = false;
    /// Speech recognition: a request must name one of `languages`.
    bool requires_language = false;
    /// Speech recognition: translates into English.
    bool translates = false;
    /// Span scoring: prompts may have images.
    bool scores_images = false;
    int32_t dimensions = 0;
    int32_t sample_rate = 0;
    int32_t channels = 0;
    int32_t max_sequence_length = 0;
    std::vector<std::string> voices;
    std::vector<std::string> languages;
    std::vector<std::string> labels;
    std::vector<NamedPrompt> prompts;
    std::vector<float> guidance_scales;
};

namespace detail {

struct EngineState {
    sharplight_engine *handle = nullptr;
    LogCallback on_log;

    EngineState() = default;
    EngineState(const EngineState &) = delete;
    EngineState &operator=(const EngineState &) = delete;

    ~EngineState() {
        if (handle != nullptr && may_release()) {
            sharplight_engine_destroy(handle, nullptr);
        }
    }
};

inline void SHARPLIGHT_CALL log_trampoline(void *user_data, sharplight_log_level level, const char *category, const char *message) {
    auto *state = static_cast<EngineState *>(user_data);
    try {
        state->on_log(static_cast<LogLevel>(level), category != nullptr ? category : "", message != nullptr ? message : "");
    } catch (...) {
        // A log callback must not unwind into the library; there is no call to rethrow it from.
    }
}

struct ProgressSink {
    const ProgressCallback *callback = nullptr;
    CallbackGuard guard;
};

inline void SHARPLIGHT_CALL progress_trampoline(void *user_data, const sharplight_progress *progress) {
    auto *sink = static_cast<ProgressSink *>(user_data);
    sink->guard.run([&] {
        Progress p;
        p.phase = static_cast<Phase>(progress->phase);
        p.completed = progress->completed;
        p.total = progress->total;
        p.cached = field(progress, &sharplight_progress::cached);
        p.device = opt(field(progress, &sharplight_progress::device));
        (*sink->callback)(p);
    });
}

/// The C form of ModelOptions; points into `options`, which must outlive it.
inline sharplight_model_options model_options(const ModelOptions &options) {
    sharplight_model_options raw = SHARPLIGHT_MODEL_OPTIONS_INIT;
    raw.flags = detail::flag(options.cpu_offload, SHARPLIGHT_MODEL_CPU_OFFLOAD);
    raw.path = arg(options.path, "model path");
    raw.task = arg(options.task, "task");
    raw.device = arg(options.device, "device");
    raw.kv_type = arg(options.kv_type, "KV type");
    raw.projector = arg(options.projector, "projector path");
    raw.kv_tokens = options.kv_tokens;
    raw.context_length = options.context_length;
    raw.slots = options.slots;
    raw.batch_tokens = options.batch_tokens;
    raw.image_tokens = options.image_tokens;
    raw.default_image_tokens = options.default_image_tokens;
    return raw;
}

inline Device device(const sharplight_device *d) {
    Device out;
    out.kind = static_cast<DeviceKind>(d->kind);
    out.id = str(d->id);
    out.provider = str(d->provider);
    out.name = str(d->name);
    out.vendor = str(d->vendor);
    out.driver = str(d->driver);
    out.uuid = opt(d->uuid);
    out.total_memory = d->total_memory;
    out.free_memory = d->free_memory;
    out.free_memory_is_exact = d->free_memory_is_exact != 0;
    out.features = strs(field(d, &sharplight_device::features), field(d, &sharplight_device::feature_count));
    uint32_t capabilities = field(d, &sharplight_device::capability_count);
    std::vector<std::string> names = strs(field(d, &sharplight_device::capability_names), capabilities);
    std::vector<std::string> values = strs(field(d, &sharplight_device::capability_values), capabilities);
    for (size_t i = 0; i < names.size() && i < values.size(); ++i) {
        out.capabilities.emplace(std::move(names[i]), std::move(values[i]));
    }
    return out;
}

} // namespace detail

/// An engine: the devices of its providers and the models loaded on them (sharplight_engine). Copies share one engine; it is destroyed
/// when the last copy and the last of its models are gone. Every member may be called from any thread.
class Engine {
public:
    /// Creates an engine. Opens no device and loads no model.
    explicit Engine(EngineOptions options = {}) : state_(std::make_shared<detail::EngineState>()) {
        std::filesystem::path root = options.storage_root.empty() ? std::filesystem::path(default_storage_root())
                                                                   : std::filesystem::path(options.storage_root);
        std::error_code ignored;
        std::filesystem::path absolute = std::filesystem::absolute(root, ignored);
        std::string root_text = (absolute.empty() ? root : absolute).string();
        std::vector<const char *> providers = detail::args(options.providers, "provider");
        std::vector<const char *> toggles = detail::args(options.feature_toggles, "feature toggle");
        state_->on_log = std::move(options.on_log);

        sharplight_engine_options raw = SHARPLIGHT_ENGINE_OPTIONS_INIT;
        raw.storage_root = detail::arg(root_text, "storage root");
        raw.providers = detail::data_or_null(providers);
        raw.provider_count = providers.size();
        if (state_->on_log) {
            raw.log_callback = detail::log_trampoline;
            raw.log_user_data = state_.get();
        }
        raw.vulkan_library = detail::arg(options.vulkan_library, "Vulkan library");
        raw.vulkan_devices = detail::data_or_null(options.vulkan_devices);
        raw.vulkan_device_count = options.vulkan_devices.size();
        raw.device_memory_limit = options.device_memory_limit;
        raw.max_allocation = options.max_allocation;
        raw.feature_toggles = detail::data_or_null(toggles);
        raw.feature_toggle_count = toggles.size();
        raw.log_level = static_cast<sharplight_log_level>(options.log_level);
        detail::check([&](char **e) { return sharplight_engine_create(&raw, &state_->handle, e); });
    }

    /// The devices of the available providers, GPUs first. Opens no device.
    std::vector<Device> devices() const {
        sharplight_device_list *list = nullptr;
        detail::check([&](char **e) { return sharplight_engine_get_devices(state_->handle, &list, e); });
        detail::Owned<sharplight_device_list> owned(list);
        std::vector<Device> out;
        out.reserve(list->count);
        for (size_t i = 0; i < list->count; ++i) {
            out.push_back(detail::device(sharplight_device_at(list, i)));
        }
        return out;
    }

    /// Resolves a device selection: "auto", "gpu", "cpu", a provider name or a device id. "auto" opens the GPUs it compares.
    Device select_device(const std::string &selection = "auto") const {
        sharplight_device *device = nullptr;
        const char *text = detail::arg(selection, "device selection");
        detail::check([&](char **e) { return sharplight_engine_select_device(state_->handle, text, &device, e); });
        detail::Owned<sharplight_device> owned(device);
        return detail::device(device);
    }

    /// The device loss that needs a process restart, if the engine saw one (docs/c-api.md, "Device loss").
    std::optional<RestartRequired> restart_required() const {
        sharplight_restart_required *result = nullptr;
        detail::check([&](char **e) { return sharplight_engine_get_restart_required(state_->handle, &result, e); });
        detail::Owned<sharplight_restart_required> owned(result);
        if (result->restart_required == 0) {
            return std::nullopt;
        }
        RestartRequired out;
        out.device_id = detail::str(result->device_id);
        out.reason = detail::str(result->reason);
        out.device_count = result->device_count;
        return out;
    }

    /// Whether a model with these options fits the device it would load on. Reads only the start of the file; loads nothing.
    Fit plan_fit(const ModelOptions &options) const {
        sharplight_model_options raw = detail::model_options(options);
        sharplight_fit *fit = nullptr;
        detail::check([&](char **e) { return sharplight_engine_plan_fit(state_->handle, &raw, &fit, e); });
        detail::Owned<sharplight_fit> owned(fit);
        Fit out;
        out.verdict = static_cast<FitVerdict>(fit->verdict);
        out.required_bytes = fit->required_bytes;
        out.available_bytes = fit->available_bytes;
        out.free_bytes = fit->free_bytes;
        out.total_bytes = fit->total_bytes;
        out.reserve_bytes = fit->reserve_bytes;
        out.weight_bytes = fit->weight_bytes;
        out.kv_bytes = fit->kv_bytes;
        out.activation_bytes = fit->activation_bytes;
        out.cpu_share = fit->cpu_share;
        out.device_id = detail::str(fit->device_id);
        out.device_name = detail::str(fit->device_name);
        out.loads_as_configured = detail::field(fit, &sharplight_fit::loads_as_configured) != 0;
        return out;
    }

    /// Compiles a model for the device it would load on and stores the code where a later load finds it. Blocks until done.
    PrecompileResult precompile(const ModelOptions &model, const PrecompileOptions &options = {}) const {
        sharplight_model_options raw_model = detail::model_options(model);
        detail::ProgressSink sink;
        sink.callback = &options.on_progress;
        sharplight_precompile_options raw = SHARPLIGHT_PRECOMPILE_OPTIONS_INIT;
        raw.flags = detail::flag(options.into_package, SHARPLIGHT_PRECOMPILE_INTO_PACKAGE);
        if (options.on_progress) {
            raw.progress = detail::progress_trampoline;
            raw.progress_user_data = &sink;
        }
        raw.cancellation = detail::handle(options.cancellation);
        sharplight_precompile_result *result = nullptr;
        detail::check_guarded(sink.guard,
                              [&](char **e) { return sharplight_engine_precompile(state_->handle, &raw_model, &raw, &result, e); });
        detail::Owned<sharplight_precompile_result> owned(result);
        PrecompileResult out;
        out.device_count = result->device_count;
        out.kernels = result->kernels;
        out.kernels_compiled = result->kernels_compiled;
        out.device_programs = result->device_programs;
        out.device_programs_reused = result->device_programs_reused;
        out.device_code_bytes = result->device_code_bytes;
        out.duration_ms = result->duration_ms;
        out.kernels_ms = result->kernels_ms;
        out.device_stage_ms = result->device_stage_ms;
        out.device_id = detail::str(detail::field(result, &sharplight_precompile_result::device_id));
        return out;
    }

    /// A model of this engine from its options. Loads nothing and reads no file yet (defined in model.hpp).
    Model create_model(const ModelOptions &options) const;

    /// create_model, then Model::load (defined in model.hpp).
    Model load_model(const ModelOptions &options, const LoadOptions &load = {}) const;

    /// The C handle, for calls of the C API. Valid while this engine (or a model of it) lives.
    sharplight_engine *handle() const noexcept { return state_->handle; }

private:
    friend class Model;

    explicit Engine(std::shared_ptr<detail::EngineState> state) noexcept : state_(std::move(state)) {}

    std::shared_ptr<detail::EngineState> state_;
};

} // namespace sharplight
