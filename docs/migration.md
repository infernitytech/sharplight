# Breaking changes and migration

Sharplight is on 0.x: a minor version (0.6, 0.7, ...) may break the API. Every break is listed here, per version, as old → new,
with the packages that were renamed or removed and the defaults and behavior that changed. Patch versions (0.6.1, 0.6.2, ...) of a
release branch never break the API. Until 1.0 the API is being made final (#1062, [releasing.md](releasing.md#breaking-changes-until-10)):
legacy overloads, compatibility shims and old option names are removed rather than kept, so a minor version can break more than
usual, but every break is listed here. After 1.0 there are no breaks outside major versions.

The lists come from an API diff of the packages (ApiCompat, see [How this list is kept](#how-this-list-is-kept)), not from memory:

- **0.3 → 0.4**: the published `0.3.3` packages on nuget.org against a build of `release/v0.4`.
- **0.4 → 0.5**: a build of `release/v0.4` against `release/v0.5`.
- **0.5 → 0.6**: `main` (0.6) against `release/v0.5`; ApiCompat itself compares with the published 0.3.3.

0.4 and 0.5 were cut but never published on nuget.org; the next published version after 0.3.3 is 0.6. Coming from 0.3.x, apply
"0.3 → 0.4", "0.4 → 0.5" and "0.5 → 0.6" in that order (oldest first: a later section may change a member an earlier one
introduced).

Kinds of breaks:

- **Source**: code that used the old name or shape no longer compiles; the "new" column says what to write instead.
- **Binary only** ("recompile"): a parameter was added with a default value, or a type changed in a way C# converts implicitly. Code
  compiles unchanged, but assemblies built against the old version fail at run time (`MissingMethodException`) until they are
  rebuilt. This matters for libraries that depend on Sharplight and are shipped separately.
- **Named arguments**: a parameter was renamed. Only calls that pass that argument by name (`ct: token`) break.

Report problems with an upgrade as a [GitHub issue](https://github.com/infernitytech/sharplight/issues/new?template=bug_report.yml).

## 0.5 → 0.6

New breaks of 0.6 go into `docs/migration.d/<issue>.md`, one file per issue (#1359), not into this section: `### <subsection>`
headings named like the ones below, each with the entries as they would appear here. `tools/api-compat/check.py` reads the
fragments too, and the release procedure (docs/releasing.md) merges them in with `python3 tools/changelog/assemble.py migration
--write --delete`. Correcting an existing entry in place is fine.

0.6 is the first published version since 0.3.3; 0.5 ("0.5" in the tables below) was never published.

### Packages

- **`Sharplight.Architectures.VideoEnhancement` is removed** (#1338): SeedVR2 (`SeedVrAdapter` and its `IVideoEnhancer` factory) moved
  into `Sharplight.Core` (namespace `Sharplight.Architectures`, was `Sharplight.Architectures.VideoEnhancement`) and is registered by
  `services.AddSharplightArchitectures()` like every other built-in architecture. Drop the package reference;
  `AddVideoEnhancementArchitectures()` and `SharplightOptions.VideoEnhancement` are gone (see "Registration" below). The `Sharplight`
  package needs no change.

### Changed behavior and defaults

- **Output heads of quantized Hugging Face checkpoints** (#1314): a checkpoint with block-quantized matrix weights whose `lm_head` (or tied
  token embedding) is F32 / F16 / BF16 now loads that head as Q8_0 on every provider, so its logits differ from the 16-bit head at Q8_0
  rounding level (Gemma 4 E4B W4A16: PPL 14.69 → 14.65). Set `HuggingFaceImportOptions.QuantizeOutputHead = false` (or
  `SHARPLIGHT_HF_QUANTIZED_HEAD=0`) to keep the checkpoint's head, e.g. when comparing logits against transformers.
- **Hosting reserve per device** (#1333, follows #1297): with no `reserve` configured, the host (`ModelHost` admission, `PlanFit` /
  `FitPlanner`, the `auto` placement, split weights, `DeviceStatus.AvailableBytes`) keeps each device's `DeviceInfo.PlacementReserveBytes`
  free (512 MiB on unified-memory Metal) instead of a flat 1 GiB, as the engine's own loads do; other devices keep 1 GiB. A configured
  `reserve` (and `sharplight serve --vram-reserve`, whose built-in `1G` default is gone) still applies to every device. The admin API's
  `reserve_bytes` is null when unset.
- **Fit plans on unified memory** (#1263): `FitPlanner` / `DeviceFit.AvailableBytes` count `DeviceMemory.PlanningFreeBytes`, which on Metal is
  the GPU's working set less this process's use (`DeviceMemoryInfo.StableAvailable`, reported by `MetalProvider.QueryMemory` and
  `MetalDevice.GetMemoryInfo`) rather than the host's free pages of the moment; `FitMemoryMode.Available` and `DeviceMemoryInfo.Capacity`
  count it too. Fitting the budget but not the memory free right now is `FitReport.IsTight`, not `NeedsOffload` / `DoesNotFit`. Other
  providers report no stable figure and are unchanged.
- **Chunked gated delta rule precision** (#1228): hybrid models (Qwen3.5 / 3.6 / 3.8, Qwen3-Next, ...) on bf16, f16, FP8 or quantized weights
  run the chunked delta rule with one f16 product per step instead of the two-part split, also at the default `MatrixPrecision.Strict`
  (perplexity unchanged within noise, docs/benchmarks.md section 356). `MatrixPrecision.Full` or `SHARPLIGHT_DELTA_CHUNK_PARTS=2` keeps two parts.
- **Image API request size** (#1151): `ImageApiOptions.MaxRequestBodyBytes` defaults to 32 MB (was 1 MB), since `/v1/images/generations` and
  the new `/v1/images/edits` take input images (image, mask, reference and control images); `MaxInputPixels` (4096 × 4096) bounds each image.
- **Version 1 kernel sets are no longer read** (#1094): the KSET sections of version 1 packages held only recompilable kernels. They are now
  skipped like an unknown section kind (inspection lists them as kind `4`), never used by loads, and dropped from the section table by
  the next rewrite (appending artifact sets, stripping, compacting). Weights, graphs and metadata of version 1 packages stay readable;
  precompile such a package again to store its kernels as artifact sets.
- **CPU threads on Arm64 big.LITTLE processors** (#32): on Linux / Android Arm64 hosts whose cores differ in capacity (phones, some
  Arm laptops and boards), CPU devices opened without `DeviceOptions.Threads` now use one thread per performance core instead of one
  per logical processor; homogeneous hosts (Arm servers, x86, macOS) are unchanged. Set `SHARPLIGHT_CPU_THREADS` or `DeviceOptions.Threads`
  for the old count.
- **`LoadAsync`'s token cancels the load** (#647): cancelling the token of `ModelHost.LoadAsync` / `IModelHostManager.LoadAsync`
  also cancels the load when no other caller still waits for it (before, it only ended the wait and the load ran on). This applies to
  `POST /admin/models/{name}/load` too, which passes the connection's abort token. A request's own token (`AcquireAsync`) still only ends
  its wait. A load cancelled just as it finishes is discarded instead of being published with a cancelled token.
- **`Sharplight.Cpu` no longer depends on `Sharplight.ImageCodecs`** (#933, #1089): the CPU provider runs the IR `ImageDecode` op (an ONNX
  `ImageDecoder` of runtime bytes) through an `IImageDecoder` service: `AddOnnxImporter()` registers `OnnxImageDecoder` and `AddCpuProvider()`
  hands it to the provider, so a CPU-only app no longer ships the codecs and StbImageSharp. There is no process-wide decoder any more: importing
  an ONNX graph no longer installs one, and a hand-built provider that runs such graphs gets one explicitly
  (`new CpuProvider(options, new OnnxImageDecoder())`); without one the CPU provider rejects the op. Code that used `Sharplight.ImageCodecs`
  only through `Sharplight.Cpu` references the package itself.
- **`Sharplight.Hosting` and `Sharplight.AspNetCore` no longer depend on image codecs** (#1055): Hosting dropped StbImageSharp and
  AspNetCore dropped `Sharplight.ImageCodecs`, so a text-only host (Core + Hosting / AspNetCore + an importer + a provider) ships no
  image codecs. Image inputs decode through the registered `Sharplight.Runtime.IImageDecoder`, which `services.AddImageCodecs()`
  (`Sharplight.ImageCodecs`, implementation `ImageCodecDecoder`) registers; `services.AddSharplight()` calls it (and `AddOnnxImporter()`
  registers `OnnxImageDecoder` over the same codecs). Hosts built from the individual packages that serve image inputs add
  `services.AddImageCodecs()` (with `AddSharplightServer(host)`, to the server's container too). Without a decoder, hosted chat models
  read PNG image parts only (the chat layer's built-in decoder) and refuse other formats with a 400 naming `AddImageCodecs()`, and
  visual document embeddings (`{"image": ...}` inputs of `/v1/embeddings`, `/v1/multi-vector`) are refused with the same message.
  Chat JPEGs now decode with the library's Pillow-exact JPEG decoder instead of StbImageSharp's, and WebP / TIFF / JPEG 2000 / Netpbm
  image parts are accepted. Code that used `Sharplight.ImageCodecs` or `StbImageSharp` only through these packages references them itself.
- **Importer format ids** (#1089): one kebab-case vocabulary (`ModelFormats`) for `IModelImporter.Format`, `ModelSource.Format`, the verified
  catalog and the Hub. Changed ids: `hf` → `safetensors` (the Hugging Face importer), `whisper.cpp` → `whisper-cpp`, `sharplight` → `slm`
  (packages), `esrgan` → `super-resolution`, `acestep` → `ace-step`, `f5tts` → `f5-tts`, `pockettts` → `pocket-tts`, `ultralytics-onnx` →
  `ultralytics`, `minicpmo-token2wav-gguf` → `minicpmo-token2wav`. Packages built by earlier versions record the old ids in their build record;
  they are read as the new ones (`ModelFormats.Normalize`), so rebuilds keep working. Code that compares `Format` / `ModelSource.Format` with a
  string literal or registers its own importer under one of the old ids updates the string.
- **Pickle limits reach every importer** (#1089): `TorchCheckpointOptions` configured in the container (`services.Configure<TorchCheckpointOptions>`)
  now apply to every importer that reads PyTorch pickles (Chatterbox, ACE-Step, XTTS, Kokoro, SNAC, SeedVR, CosyVoice, VoxCpm, F5-TTS / Vocos,
  Hugging Face, GLiNER, Qwen2.5-Omni token2wav, Hunyuan3D, super-resolution, TripoSR, Diffusers (#1122: single-file `.ckpt` / `.pt` / `.pth`
  checkpoints, `pytorch_model*.bin` components of diffusers folders, Stable Audio)); before, several built their own defaults, and
  `AddHuggingFaceImporter()` overwrote a user's `HuggingFaceImportOptions.PyTorch` with the container's value. XTTS's inert module prefixes are
  added to the configured ones, and so are the Diffusers importer's (Lightning, numpy). `DiffusersImporter` takes the limits as a constructor
  parameter (`new DiffusersImporter(TorchCheckpointOptions? torch = null)`; `AddDiffusersImporter()` passes the container's value), so the
  parameterless constructor is gone as a binary signature (source-compatible).
- **`AddHuggingFaceImporter()` registers only the Hugging Face importers** (#1089): it no longer adds the super-resolution and TripoSR importers
  (`AddSharplightImporters()` still registers them; alone: `AddSuperResolutionImporter()` / `AddTripoSrImporter()`).
- **Speech log-mel features on the GPU under CUDA** (#817): `TaskLoadOptions.AudioFeatureExtraction` has a new default,
  `AudioFeatureExtraction.Auto`: speech recognizers whose first device is a CUDA GPU compute their log-mel features as a graph on it
  (`GraphLogMelSpectrogram`, same parity bounds as the host extractor, 1.3-9x faster; benchmarks §301.4); other devices keep the host
  extractor. Set `AudioFeatureExtraction.Host` (or `SHARPLIGHT_AUDIO_FEATURES=host`) for the old behavior.

- **Hosting JSON and configuration keys** (#1087, docs/hosting.md): keys that moved or changed their unit, and the file route. Unknown keys
  are now errors (`FormatException` naming the key) in the JSON form and in configuration, so a removed key no longer passes silently.
  - `lazy` (top level) → `defaults.lazy`; `idleTimeoutSeconds` (top level and per model) → `idleTimeout` in `defaults` / per model
    (a number is still seconds; also `"90s"`, `"10m"`, `"1h"`, `"00:10:00"`; 0 or unset = never — a model's `idleTimeoutSeconds: 0` used to
    fall back to the host's timeout, `idleTimeout: 0` now means never);
  - `loadStartupModels` is gone: the models that are not lazy load at startup (`"defaults": { "lazy": true }` for none);
  - `restartExitDelaySeconds` → `restartExitDelay` (seconds or a span);
  - `expertCacheGiB` (GiB) → `experts.cache` (bytes or `"24G"`, as every other size; #1081 moved the expert keys into `experts`), now also in
    `defaults`; `experts.hostReserve` likewise takes bytes or `"4G"`;
  - every tuning key is now valid per model and in `defaults` (before, `maxQueue`, `prefillChunk`, `prefixCache`, `kvStateSnapshots`,
    `kvWindowSlots`, the step keys, `kvAdmission`, `stepShapeBuckets` and speculation were defaults only; `pinned`,
    the expert cache and `idleTimeout` per model only);
  - the defaults' `slots` now also apply to speech-to-speech and speech-recognition models (their concurrent conversations / live
    transcriptions; before they ignored it and took 1 unless the model set `slots`). Set `slots` on such a model to keep 1;
  - `kind` reads and writes `chat`, `embedding`, `reranker`, `task` (unchanged on input); `HostStatus` JSON writes `task` instead of `Task`
    for task models;
  - `services.AddSharplightHosting(IConfiguration)` reads these keys with their JSON meaning; a server that bound its section with the
    configuration binder (`section.Bind(options)`, property names such as `Reserve` / `IdleTimeoutSeconds`) uses the JSON keys now
    (`reserve` / `budget` stay; sizes may be `"2G"`).
- **`ModelRegistration.Lazy` replaces `LoadAtStartup`** (#1087): a registration without `Lazy` is now loaded by
  `ModelHost.LoadStartupModelsAsync` (before, a registration without `LoadAtStartup = true` was lazy). Hosts that call
  `LoadStartupModelsAsync` set `Lazy = true` on the registrations that load on demand.

- **Load options read no environment in their initializers** (#1081): `new CompileOptions().MatrixPrecision` is `Strict` and
  `new PlacementOptions { ... }.SegmentReserveBytes` null whatever `SHARPLIGHT_MATRIX_PRECISION` / `SHARPLIGHT_SEGMENT_RESERVE_MIB` say;
  `CompiledModel.Compile` applies those toggles (and `SHARPLIGHT_SPLIT_EXPERTS`) over the options instead, so loads behave as before.
  Code that compiles segments on a device directly no longer picks the toggles up.
- **Distributed options read no environment in their initializers either** (#1118): `new RemoteSegmentOptions().PeerForwarding` is `true`
  and `.BoundaryPrecision` `Float32`, `new SegmentWorkerOptions().ConcurrentSegments` `true`, whatever `SHARPLIGHT_REMOTE_FORWARDING` /
  `SHARPLIGHT_REMOTE_BOUNDARY` / `SHARPLIGHT_WORKER_CONCURRENT_SEGMENTS` say. The remote provider applies the first two over its options when it
  forwards and compiles segments, the segment worker the third when it is created, so deployments behave as before. The toggles now override in
  both directions (`SHARPLIGHT_REMOTE_FORWARDING=1` turns forwarding on over `PeerForwarding = false`), parse on / off as every other toggle
  (`1` / `true` / `on` / `yes`, `0` / `false` / `off` / `no`), and an unknown `SHARPLIGHT_REMOTE_BOUNDARY` value is ignored instead of
  failing the options' construction.
- **The load's cancellation token is the model's lifetime token** (#1081): with `TaskLoadOptions.CancellationToken` gone, the token passed
  to `TaskModel.Load` / `LlmModel.Load` also cancels every later compilation of the model (`TaskModel.CancellationToken`), as the options'
  token did. Pass a token you cancel only to abandon the model.
- **Reduced precision gives recurrent states bf16 on task models too** (#1081): `MatrixPrecision.Reduced` (the old
  `AllowReducedPrecision = true`) defaults `RecurrentStateType` to bf16 for every load, not only `LlmLoadOptions`; set
  `RecurrentStateType = DataType.F32` for the old behaviour of task models.
- **Toggles parse one way** (#1081): `SHARPLIGHT_LOAD_TIMING`, `SHARPLIGHT_WEIGHT_WARMUP`, `SHARPLIGHT_FRAGMENTATION_CHECK`,
  `SHARPLIGHT_SPLIT_EXPERTS` and `SHARPLIGHT_NO_GRAPH_OPT` accept `1` / `true` / `on` / `yes` and `0` / `false` / `off` / `no`
  (one internal parser); before, the providers took only `1` for load timing and some switches ignored `on` / `off`. Load timing
  lines of a load with a `Log` go to that log instead of standard error (the providers' own lines stay on standard error).
- **Segment protocol 5** (#1081): coordinators and segment workers must both run 0.6 (reduced precision travels as `MatrixPrecision`).


- **Sampling defaults** (#1082): `SamplingOptions` (now the only sampling type) defaults to the model's distribution: temperature 1, no
  top-k (0), top-p 1, repetition window 256, as `SamplingParams` did. The old `Sharplight.Llm.SamplingOptions` defaulted to temperature 0.7,
  top-k 40, top-p 0.95 and a window of 64, so `TextGenerationOptions` / `Generator` runs and speech models given a `SamplingOptions` with
  some values set sample differently; set those values explicitly for the old behavior. `Sampler` (the single-sequence path) now also
  applies `PresencePenalty`, `FrequencyPenalty` and `LogitBias`.
- **`SkipSpecialTokens` is true on every generation type** (#1082): `TextGenerationOptions` and `GenerationRequest` hide control tokens from
  the generated text by default, as `ChatRequest` and `CompletionRequest` (and vLLM's `skip_special_tokens`) already did; token ids and
  logprobs still report them. Set it to false to see the raw output.
- **Chat reasoning** (#1082): `ChatReasoning.WithEffort(...)` (OpenAI `reasoning_effort` other than `none`) also passes `enable_thinking = true`
  to the chat template; before, an effort alone left the template's default. `ChatRequest.Reasoning` wins over an `enable_thinking` in
  `TemplateContext` (before, the context won); the HTTP `chat_template_kwargs.enable_thinking` is mapped to `Reasoning`, and a
  `reasoning_effort` in the same request wins over it (`"medium"` with `enable_thinking: false` now thinks at medium).
- **Failures carry an exception** (#1082): every `FinishReason.Error` (and a running request's timeout) has `Failure` set, an
  `EngineException` (or `TimeoutException`) when the engine had only a message.

- **HTTP server, MEAI clients** (#1088): `AddSharplightImageGenerator(generator)`, `AddSharplightTimeSeriesForecaster(forecaster)` and
  `AddSharplightSpeechRecognizer(recognizer)` without a name serve the client under its model name (`Metadata.ModelName`) instead of
  `default`; the container's client (`null`) is still served as `default`. `SharplightChatClient` ignores
  `ChatOptions.AdditionalProperties["enable_thinking"]`: thinking comes from `ChatOptions.Reasoning` (effort `None` = off, any other = on)
  or `SharplightChatClientOptions.DefaultReasoning`, and stays off without either. On a Gemma 4 chat template the built-in tool-call parsing
  uses only the Gemma 4 parser (before, the JSON and XML parsers were also tried on Gemma 4 blocks).
- **Model store** (#1095): the store no longer looks for the models that earlier versions kept in the `data` or `models` folder next to the
  executable (`ModelStore.FindPreviousStore`, the `store migrate` default and Studio's one-time offer now find the system store and the
  portable store only). Point `store migrate --from <dir>` at such a folder, or move the models by hand.

- **Serving engine tuning keys** (#1093): the hosting JSON keys `stepFloor`, `stepRowsPerSequence` and `stepShapeBuckets` (defaults and
  per model), the CLI's serve options for the step floor and rows per sequence and Studio's *Step floor* / *Step rows* load options are
  gone. Their engine settings are measurement switches now and are set process-wide through feature toggles (hosting `featureToggles`, CLI
  `--toggle`): `SHARPLIGHT_STEP_FLOOR_WAVES` (`1` waves, `0` always, `full`), `SHARPLIGHT_STEP_ROWS_PER_SEQUENCE=n` and the new
  `SHARPLIGHT_STEP_SHAPE_BUCKETS=0|1`. The defaults are unchanged. A configuration file that still has one of the keys fails to bind
  where unknown keys are rejected; remove the key.

### C API (ABI 2)

The C API (`sharplight.h`, `Sharplight.Native`, docs/c-api.md) is not covered by ApiCompat, so its changes are listed here by hand
(#1090). `SHARPLIGHT_ABI_VERSION` / `sharplight_abi_version()` is now 2: a host built with the 0.5 header gets
`SHARPLIGHT_ERROR_ABI_MISMATCH` from `sharplight_engine_create` and must be rebuilt with the new header. Struct fields moved, so code
that initializes structs positionally (without the `*_INIT` macros) or keeps its own bindings (Rust, C#, Python) must follow the new
order; the `*_INIT` macros and designated initializers need only the renames below.

| Old (ABI 1) | New (ABI 2) | Note |
|---|---|---|
| `sharplight_engine_devices` | `sharplight_engine_get_devices` | queries returning a result are `<object>_get_<what>` |
| `sharplight_engine_restart_required` | `sharplight_engine_get_restart_required` | |
| `sharplight_engine_prepare` | `sharplight_engine_precompile` | the .NET name (`IModelHostManager.PrecompileAsync`) |
| `sharplight_prepare_options`, `SHARPLIGHT_PREPARE_OPTIONS_INIT` | `sharplight_precompile_options`, `SHARPLIGHT_PRECOMPILE_OPTIONS_INIT` | |
| `sharplight_prepare_result` | `sharplight_precompile_result` | same fields |
| `SHARPLIGHT_PREPARE_INTO_PACKAGE` | `SHARPLIGHT_PRECOMPILE_INTO_PACKAGE` | same value (1) |
| `sharplight_transcription_live_start` / `_push` / `_finish` | `sharplight_live_transcription_start` / `_push` / `_finish` | named after the type `sharplight_live_transcription` |
| `SHARPLIGHT_LIVE_TRANSLATE` (2) | `SHARPLIGHT_TRANSCRIBE_TRANSLATE` (1) | one translate flag for whole-recording and live transcriptions |
| `SHARPLIGHT_LIVE_NO_PARTIALS` = 1 | `SHARPLIGHT_LIVE_NO_PARTIALS` = 2 | value changed (1 is the translate flag) |
| `SHARPLIGHT_LOG_DEFAULT` (0) | `SHARPLIGHT_LOG_INFO` (3) | removed; `log_level` 0 is now `INVALID_ARGUMENT`, `SHARPLIGHT_ENGINE_OPTIONS_INIT` sets `SHARPLIGHT_LOG_INFO` |
| `sharplight_model_options.cpu_offload` (`int32_t`, 1 = on) | `sharplight_model_options.flags` with `SHARPLIGHT_MODEL_CPU_OFFLOAD` | |
| `sharplight_model_options` order: `context_length` second, `task` last (after `reserved`) | `struct_size, flags, path, task, device, kv_type, projector, kv_tokens, context_length, slots, batch_tokens, reserved` | `task` next to `path` |
| `sharplight_chat_request`: `reserved` between `timeout_ms` and `seed` | `..., json_schema, seed, cancellation, on_text, user_data, max_tokens, temperature, top_p, top_k, min_p, repetition_penalty, timeout_ms, reserved` | reserved space last |
| `sharplight_live_transcription_options`: `reserved` before `cancellation` | `..., prompt, cancellation, on_update, user_data, update_interval_ms, max_pending_audio_ms, agreement_passes, reserved` | |
| `sharplight_load_options.reserved` | `sharplight_load_options.flags` | no flags yet: 0 |
| `sharplight_chat_result`: token counts before the timings | `..., finish_reason, queue_ms, prefill_ms, decode_ms, total_ms, text, reasoning, prompt_tokens, cached_tokens, generated_tokens, reserved` | result struct: read fields by name |
| `sharplight_fit.loads_as_configured` third | `loads_as_configured, reserved` last | |
| `sharplight_model_info.active_requests` before `path` | `active_requests, reserved` last | |
| `sharplight_restart_required`: `device_count, reserved` before `device_id` | `restart_required, device_id, reason, device_count, reserved` | |
| `SHARPLIGHT_VULKAN_LIBRARY`, `SHARPLIGHT_VK_DEVICES`, `SHARPLIGHT_LIMIT_DEVICE_MEMORY`, `SHARPLIGHT_LIMIT_MAX_ALLOCATION`, other `SHARPLIGHT_*` switches (environment only) | also `sharplight_engine_options.vulkan_library`, `vulkan_devices` / `vulkan_device_count`, `device_memory_limit`, `max_allocation`, `feature_toggles` / `feature_toggle_count` | new fields before `log_level`; process-wide (docs/c-api.md "Process-wide settings"). `SHARPLIGHT_MALLOC_TRIM_THRESHOLD` stays an environment variable |
| header and docs: `"cuda:0"`, "CUDA sticky errors" | removed | the C API registers Metal, Vulkan and CPU only |

Unchanged on purpose: `sharplight_model_unload(model, drain_ms, error)` keeps its plain parameter (an unload has no progress and no
cancellation; docs/c-api.md "State, unload, idle"), and `sharplight_model_warm_up` keeps the name of .NET's `ModelService.WarmUpAsync`.

### API (old → new)

**Sharplight.Core: arrays → read-only buffers** (#371, finishing #364's convention; arrays convert implicitly without a copy, so
constructors and object initializers compile unchanged; read through `.Span`, copy with `.ToArray()`)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `ImageInput(int, int, byte[] rgb)`, `ImageInput.Rgb` and its `Deconstruct` | `ReadOnlyMemory<byte>` | source where `Rgb` is indexed or passed as an array; binary |
| `ProcessedImage(float[] planes, …)`, `ProcessedImage.Planes` and its `Deconstruct` | `ReadOnlyMemory<float>` | source / binary |
| `ImageData(byte[]? bytes, …)`, `ImageData.Bytes` and its `Deconstruct` | `ReadOnlyMemory<byte>`, empty when the image is a URL (test `Bytes.IsEmpty` instead of `null`) | source / binary |
| `AudioLatents(int, int, float[] values)`, `AudioLatents.Values` and its `Deconstruct` | `ReadOnlyMemory<float>` | source / binary |
| `SpanPrompt(int[] tokens, …)`, `SpanPrompt.Tokens` and its `Deconstruct` | `ReadOnlyMemory<int>` | source / binary |
| `GenerationRequest.PromptTokens`: `int[]` | `ReadOnlyMemory<int>` (a collection expression needs a target array: `PromptTokens = (int[])[1, 2]` or `new[] { 1, 2 }`) | source / binary |
| `GenerationRequest.PromptPositions` / `PromptLookahead`: `int[]?`; `PromptMediaWeights`: `bool[]?` | `ReadOnlyMemory<int>` / `ReadOnlyMemory<bool>`, empty when absent | source / binary |
| `CompletionRequest.PromptTokens`: `int[]?` | `ReadOnlyMemory<int>`; empty: `Prompt` is tokenized | source / binary |
| `VoiceTensor(string, int[] shape, byte[] data)`, `VoiceTensor.Shape` / `Data` and its `Deconstruct` | `IReadOnlyList<int>` / `ReadOnlyMemory<byte>` | source / binary |
| `HistogramSnapshot(double[] upperBounds, long[] counts, …)`, `UpperBounds` / `Counts` and its `Deconstruct` | `IReadOnlyList<double>` / `IReadOnlyList<long>` (`.Count` instead of `.Length`) | source / binary |

**Sharplight.Core: video chat input** (#964)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `ImagePrompts.WithImages(GenerationRequest, IReadOnlyList<ImageInput>)` | `WithImages(GenerationRequest, IReadOnlyList<ImageInput>, IReadOnlyList<VideoInput>? videos = null, IReadOnlyList<int>? videoAudioRows = null)` (calls with two arguments compile unchanged) | binary |

**Load options** (#1081, area 2 of the 0.6 API review: one precision knob, one home per setting, typed options for load-time toggles)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `TaskLoadOptions.AllowReducedPrecision = true` | `MatrixPrecision = MatrixPrecision.Reduced` (new enum value; `CompileOptions.AllowReducedPrecision` is internal and derived from it) | source / binary |
| `CompileOptions.AllowReducedPrecision` (init) | `CompileOptions.MatrixPrecision = MatrixPrecision.Reduced` | source / binary |
| `TaskLoadOptions.BlockScaledFp8 = false` | `DisabledFeatures.Add(DeviceFeatures.BlockScaledFp8)` (the mode stays on by default where supported) | source / binary |
| `TaskLoadOptions.HalfPrecisionMatrices` (`bool?`: false / true / null) | `WeightStorage` (`WeightStorage.Stored` / `Half` / `HalfOnGpu`) | source / binary |
| `LlmLoadOptions.KvCacheType`, `LlmLoadOptions.RecurrentStateType` | `TaskLoadOptions.KvCacheType` / `RecurrentStateType` (the base class: every model kind; `new LlmLoadOptions { KvCacheType = … }` compiles unchanged) | binary |
| `TaskLoadOptions.Adapter.ContextLength` / `.KvCacheType` / `.RecurrentStateType` set on load options | `TaskLoadOptions.ContextLength` / `KvCacheType` / `RecurrentStateType`; a load throws `ArgumentException` when `Adapter` sets them. `AdapterOptions.KvCacheType`, `ContextLength`, `RecurrentStateType`, `RequireKvCacheType` are init-only (for `ModelLoader.Build` callers) | source / binary |
| `AdapterOptions.With(DataType, int)`, `AdapterOptions.With(DataType, int, DataType)` | an object initializer, or `WithContext(int)` | source / binary |
| `TaskLoadOptions.CancellationToken` | the `cancellationToken` parameter of the load (also the model's lifetime token, `TaskModel.CancellationToken`) | source / binary |
| `TaskLoadOptions.FeatureToggles` | process-wide `FeatureToggles.Set(name, value)` or `ModelHostingOptions.FeatureToggles` (per-model toggles could not differ between models anyway) | source / binary |
| `TaskLoadOptions.ExpertsOnDisk`, `ExpertCacheBytes`, `ExpertPrefillOnDevices`, `ExpertReadDepth`, `ExpertPredictionLayers` | `TaskLoadOptions.Experts` (`ExpertOptions`): `.OnDisk`, `.CacheBytes`, `.PrefillOnDevices`, `.ReadDepth`, `.PredictionLayers`; new `.HostReserveBytes`, `.Reader` (`ExpertReaderKind`), `.CachePolicy` (`ExpertCachePolicy`, now public), `.SplitFromLayers` (was only `PlacementOptions.SplitExperts`) | source / binary |
| `SegmentWorkerOptions.ExpertsOnDisk`, `ExpertCacheBytes`, `ExpertReadDepth`, `ExpertPredictionLayers`, `ExpertPrefillOnDevices` | `SegmentWorkerOptions.Experts` (`ExpertOptions`) | source / binary |
| `TaskLoadOptions.ReservePerDevice`, `ReservePerSegment`; `PlacementOptions.ReservePerDevice`, `ReservePerSegment`, `DefaultReservePerSegment`; `SegmentWorkerOptions.ReservePerDevice` | `DeviceReserveBytes`, `SegmentReserveBytes`, `DefaultSegmentReserveBytes` (sizes in bytes end in `Bytes`) | source / binary |
| — (toggles only) | `TaskLoadOptions.LoadTiming` (`SHARPLIGHT_LOAD_TIMING`, lines to `Log`), `WeightWarmup` (`SHARPLIGHT_WEIGHT_WARMUP`), `FragmentationCheck` (`SHARPLIGHT_FRAGMENTATION_CHECK`); `CompileOptions.TimingLog`, `CompileOptions.WeightWarmup`; `FeatureToggles.ReadBool` | new |
| `ExpertReaders.CreateDefault(Action<string>?, int?)` | `CreateDefault(Action<string>?, int?, ExpertReaderKind?)` (calls compile unchanged) | binary |
| `GraphOptimizer.DisabledByEnvironment` | internal; set `AdapterOptions.OptimizeGraphs = false` (`SHARPLIGHT_NO_GRAPH_OPT` stays the process override) | source / binary |
| Hosting: `HostedModelOptions.ExpertsOnDisk`, `ExpertCacheGiB`, `ExpertReadDepth`, `ExpertPredictionLayers` (JSON `expertsOnDisk`, `expertCacheGiB`, `expertReadDepth`, `expertPredictionLayers`) | `HostedModelOptions.Experts` (`HostedExpertOptions`; JSON `"experts": { "onDisk", "cache", "readDepth", "predictionLayers", "hostReserve", "reader", "cachePolicy", "splitFromLayers", "prefillOnDevices" }`) | source / binary / JSON |
| Hosting: `HostedModelDefaults.ExpertsOnDisk`, `ExpertReadDepth`, `ExpertPredictionLayers` | `SharplightHostingOptions.Defaults.Experts` (`HostedModelTuning.Experts`; same JSON shape under `defaults`) | source / binary / JSON |
| Hosting: `HostedModelDefaults.ReducedPrecision` (JSON `reducedPrecision`) | `Defaults.MatrixPrecision = MatrixPrecision.Reduced` (JSON `"matrixPrecision": "reduced"`) | source / binary / JSON |
| Hosting: `HostedModelOptions.BlockScaledFp8`, `HostedModelDefaults.BlockScaledFp8` (JSON `blockScaledFp8`) | `HostedModelOptions.DisabledFeatures` (JSON `"disabledFeatures": ["block_scaled_fp8"]`) per model, `SharplightHostingOptions.DisabledFeatures` for all | source / binary / JSON |
| Hosting: `HostedModelSettings.ExpertsOnDisk`, `ExpertCacheBytes`, `ExpertReadDepth`, `ExpertPredictionLayers`, `ReducedPrecision`, `BlockScaledFp8` | `HostedModelSettings.Experts` (`ExpertOptions`), `MatrixPrecision`, `DisabledFeatures` | source / binary |

CLI and Studio (#1081): `sharplight --reduced-precision` → `--matrix-precision reduced` (the `serve --model` key `precision=` accepts
`reduced`); new `--expert-reader auto|io_uring|threads`, `--expert-cache-policy frequency|slru`, `--expert-host-reserve <GiB>`,
`--split-experts on|off`, `--load-timing`, `--weight-warmup on|off`, `--fragmentation-check on|off`. Studio's *Reduced precision*
switch became the *Reduced* matrix precision (old settings files are migrated).

Collections on options (#1081): options classes that bind from configuration expose settable `IList<T>` / `ISet<T>` / `IDictionary<K, V>`
(`TaskLoadOptions.Devices`, `DisabledFeatures`, `Auxiliary`); immutable records (`CompileOptions`, `PlacementOptions`) expose
`IReadOnly*`. `AdapterOptions.Dimensions` stays `IReadOnlyDictionary` because loads replace it as a whole (`WithDimensions`).

**Legacy and implementation details removed** (#1062, the 0.6 API review — docs/api-review-0.6.md)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `VideoGenerationDefaults` 13-parameter constructor (the 0.3 shape) and its 13-value `Deconstruct` | object initializer on the init properties | source / binary |
| `SharedWeightLease<T>.WaitFilled()` | `WaitFilled(CancellationToken)` (the token is optional) | binary |
| `ModelStore.ResolveRoot(string?)` / `ModelStore.Resolve(string? commandLine)` | `ModelStore.Resolve(commandLine, settings, layout)` (returns a `ModelStoreResolution`; `.Root` is the folder) | source / binary |
| `CompileOptions.MatrixPrecisionFromEnvironment()`, `CompileOptions.MatrixPrecisionOverride()`, `PlacementOptions.ReservePerSegmentOverride()` | internal; `CompiledModel.Compile` applies `SHARPLIGHT_MATRIX_PRECISION` / `SHARPLIGHT_SEGMENT_RESERVE_MIB` (#1081) | source / binary |
| `TaskClientFactory<TClient>` | internal; register task clients with the `Add…` extensions | source / binary |
| `DiffusionBatchDecoder`, `EngineMetrics`, `InferenceEngine.Metrics` | internal; use `InferenceEngine.GetMetrics()` (`EngineMetricsSnapshot`) | source / binary |
| `LlmModel.MinDecoderStepRows`, `AutomaticMaxBatchTokens`, `AutomaticMinBatchTokens`, `DefaultKvCacheTokens`, `DefaultStateSnapshots`, `EstimateAudioFootprint`, `EstimateVisionFootprint`, `RecurrentStateBytesPerSlot` | internal sizing details; set `EngineOptions` / `ChatModelOptions` explicitly | source / binary |
| `TimeSeriesGraphs`, `AudioCodecGraphs`, `MusicGenerationGraphs`, `SeparationGraphs`, `VoiceActivityGraphs`, `AudioGenerationGraphs`, `ReconstructionGraphs`, `TriplaneGraphs` | internal graph builders; use the task clients | source / binary |
| `NormalDistribution` | internal | source / binary |
| `FeedDigest`, `FeedClient.VerifyManifest` | internal; `FeedClient` verifies manifests itself | source / binary |
| `UltralyticsAdapter` | internal; `AddUltralyticsImporter()` registers it | source / binary |

**Sharplight.Core: one model type, one load path** (#1080, docs/api-review-0.6.md area 1). `TaskModel` is the only loaded-model type;
`LlmModel` is a view constructed from it (the span scorer became a task client in #1086, below). The model path is `TaskLoadOptions.ModelPath` (no separate path parameter).

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `LlmModel.Load(loader, path, options, token)` | `new LlmModel(TaskModel.Load(loader, options, token))` with `options.ModelPath = path` (the view disposes the model; `new LlmModel(model, leaveOpen: true)` leaves it to the caller) | source / binary |
| `LlmModel.Load(loader, options, token)` | `new LlmModel(TaskModel.Load(loader, options, token))` | source / binary |
| `LlmModel.Load(loader, ModelSourceSet sources, options, token)` | `new LlmModel(TaskModel.Load(loader, sources, options, token))` | source / binary |
| `LlmModel.LoadHeader(loader, path, options, token)` | `new LlmModel(TaskModel.Load(loader, loader.OpenHeader(path, options.Auxiliary), options, token))` | source / binary |
| `LlmModel.FromTaskModel(model)` | `new LlmModel(model, leaveOpen: true)` (the view shares `TaskModel.Artifacts` now, also when the options set none) | source / binary |
| — | `LlmModel.Model`: the `TaskModel` behind the view | addition |
| `LlmModel.ExportCompilation(tiers)`, `TaskModel.ExportCompilation(tiers)`, `SpanScorer.ExportCompilation(tiers)` (`SpanScorer`: see #1086 below) | `model.Artifacts.Export(tiers)` (`TaskModel.Artifacts`; `LlmModel.Artifacts` is the same object) | source / binary |
| `SpanScorer.Load(loader, path, SpanScorerLoadOptions)` | an `ISpanScorer` task client (#1086 below) | source / binary |
| `TaskModel.Compile(graph, bounds, maxTokens, contextLength)` and the overload with a `CancellationToken` | one method: `Compile(graph, symbolBounds = null, maxTokens = null, contextLength = null, cancellationToken = default)` | binary; source where the token was passed positionally after fewer arguments |
| `TaskModel.CompileComponent` (4 overloads) | one method: `CompileComponent(role, graph = null, symbolBounds = null, dimensions = null, cancellationToken = default)`; pass a token by name (`cancellationToken: token`) when `dimensions` is not given | binary; source for `CompileComponent(role, graph, bounds, token)` |
| `ModelLoader.Build(path, auxiliary, options)` | `loader.Build(loader.Open(path, auxiliary), options)` | source / binary |
| `ModelLoader.Build(sources, options, log)` | unchanged; now also releases the sources when the build fails | behavior |
| `ModelImporterCatalog.Open` / `OpenSet` / `OpenHeader` / `OpenHeaderSet` | internal; `ModelLoader.Open(path, auxiliary)` / `OpenHeader(path, auxiliary)` (`.Primary` for the one source) | source / binary |
| `ArchitectureCatalog.Build` / `Rebuild` | internal; `ModelLoader.Build(sources, options, log)` (a hand-made loader: `new ModelLoader(new ModelImporterCatalog([]), new ArchitectureCatalog([adapter]))`); `PackageRebuilder` rebuilds packages | source / binary |
| `TaskModel.Load` with empty `TaskLoadOptions.Devices` threw `ArgumentException` | loads (for inspection and sizing, as `LlmModel.Load` did); compiling throws `InvalidOperationException`. Task clients registered with `services.Add…(o => …)` still refuse a load without devices | behavior |
| `Sharplight.Extensions.AI`: `SharplightChatClient.Load(loader, path, load, options)` | `new SharplightChatClient(new LlmModel(TaskModel.Load(loader, load)), options, ownsModel: true)` with `load.ModelPath = path` | source / binary |

**Registration** (#1083, `Microsoft.Extensions.DependencyInjection`; the 0.6 API review area 4: one name per aggregate, one overload per adder)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `SharplightServiceCollectionExtensions.AddSharplightModelFormats()` (importers, the built-in architectures and the video-enhancement architectures) | `AddSharplightImporters()` (importers only) + `AddSharplightArchitectures()` (SeedVR2 included since #1338); `AddSharplight()` calls both | source / binary |
| `VideoEnhancementArchitectureServiceCollectionExtensions.AddVideoEnhancementArchitectures()` (package `Sharplight.Architectures.VideoEnhancement`) | removed with the package (#1338): `AddSharplightArchitectures()` registers SeedVR2 | source / binary |
| `SharplightServiceCollectionExtensions.AddSharplight()` | `AddSharplight(Action<SharplightOptions>? configure = null)`: `SharplightOptions` turns `Metal`, `Vulkan`, `Audio`, `Video` off (calls without arguments compile unchanged; the `VideoEnhancement` switch of 0.5 is gone, #1338: SeedVR2 is a built-in architecture). CUDA stays the `Sharplight.Cuda` package's `AddCudaProvider()` | binary |
| `ArchitectureServiceCollectionExtensions.AddBuiltinArchitectures()` | `AddSharplightArchitectures()` | source / binary |
| `AudioServiceCollectionExtensions.AddWavAudio()` | `AddWavAudioCodecs()`; `AddSharplightTasks()` now calls it | source / binary |
| `VideoServiceCollectionExtensions.AddVideoEncoders()` (it also registered the `VideoDecoderCatalog`) | `AddVideoCodecCatalogs()`; `AddSharplightTasks()` calls it | source / binary |
| `ModelServiceCollectionExtensions.AddModelLoader()` | internal: every importer / architecture registration and `AddSharplightTasks()` add the `ModelLoader` (and the `ModelConverter`) | source / binary |
| `PackageServiceCollectionExtensions.AddPackageImporter()` registering the `ModelConverter` | the `ModelConverter` comes with the loader of any registration; `AddPackageImporter()` adds only the `.slm` importer | behavior |
| `TaskServiceCollectionExtensions`: the `Add{Client}(Action<TaskLoadOptions, IServiceProvider>, object?)` overloads (`AddTextGenerator`, `AddSpeechRecognizer`, `AddSpeechSynthesizer`, `AddImageClassifier`, `AddImageEmbedder`, `AddObjectDetector`, `AddSemanticSegmenter`, `AddDepthEstimator`, `AddImageSegmenter`, `AddTextRecognizer`, `AddImageUpscaler`, `AddImageGenerator`, `AddVideoGenerator`, `AddVideoEnhancer`, `AddAudioCodec`, `AddVoiceActivityDetector`, `AddAudioEmbedder`, `AddAudioSeparator`, `AddTimeSeriesForecaster`, `AddMeshGenerator`, `AddAudioGenerator`, `AddMusicGenerator`, `AddTextEmbedder`, `AddTextReranker`, `AddMultiVectorEmbedder`, `AddSparseEmbedder`, `AddTextClassifier`, `AddZeroShotTextClassifier`, `AddTokenClassifier`, `AddEntityExtractor`) and `AddTaskClient<TClient>(Action<TaskLoadOptions, IServiceProvider>, object?)` | `Add{Client}(Action<TaskLoadOptions>? configure = null, object? serviceKey = null)`; settings that need services: `services.AddOptions<TaskLoadOptions>(TaskLoadOptions.NameFor<TClient>(serviceKey)).Configure<TDep>((o, dep) => ...)` | source / binary |
| `TaskServiceCollectionExtensions.Add{Client}(Action<TaskLoadOptions> configure, object?)` | `configure` is optional (`= null`) | binary |
| `TaskServiceCollectionExtensions.AddTaskClientFactory<TClient>(string kind, Func<TaskModel, TClient>, Func<TaskModel, bool>?)` | `AddTaskClientDelegate<TClient>(kind, create, canCreate)` (`AddTaskClientFactory<TFactory>()` stays the factory-type registration) | source / binary |
| `SharplightAIServiceCollectionExtensions.AddSharplightChatClient(Action<LlmLoadOptions, IServiceProvider>, …)`, `AddSharplightEmbeddingGenerator(Action<TaskLoadOptions, IServiceProvider>, …)` | the `Action<LlmLoadOptions>` / `Action<TaskLoadOptions>` overloads (now optional) plus the options builder: `services.AddOptions<LlmLoadOptions>(TaskLoadOptions.NameFor<IChatClient>(serviceKey))` | source / binary |
| the chat client's options name `"IChatClient"` / `"IChatClient:{key}"` | `TaskLoadOptions.NameFor<IChatClient>(key)` (`"Microsoft.Extensions.AI.IChatClient"`, `":{key}"` appended), the same scheme as the task clients | behavior |

New: `TaskLoadOptions.NameFor<TClient>(serviceKey)`, `AddModelAdapter<T>(Func<IServiceProvider, T>)` and
`AddCompositeModelAdapter<T>(Func<IServiceProvider, T>)` (the factory form importers and providers already had). Without an importer
for a file of a well-known format (`.slm`, GGUF, ONNX, safetensors / Hugging Face folders, diffusers folders, whisper.cpp, `.pth`), the
"No registered importer can open" error now names the missing registration (`services.AddPackageImporter()`, ..., #1054); without any
architecture adapters the error names `services.AddSharplightArchitectures()`.

**Hosting** (#1087, `Sharplight.Hosting` and Core `Sharplight.Llm.Serving.Hosting`; docs/api-review-0.6.md area 8, docs/hosting.md)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `ModelHostingOptions` | `SharplightHostingOptions` (matches `AddSharplightHosting` / `SharplightServerOptions`) | source / binary |
| `ModelHostingOptions.Reserve` / `Budget` | `SharplightHostingOptions.ReserveBytes` / `BudgetBytes` (JSON `reserve` / `budget` unchanged) | source / binary |
| `ModelHostingOptions.IdleTimeoutSeconds` (`double?`), `HostedModelOptions.IdleTimeoutSeconds` | `Defaults.IdleTimeout` / `HostedModelOptions.IdleTimeout` (`TimeSpan?`; zero = never) | source / binary |
| `ModelHostingOptions.RestartExitDelaySeconds` (`double`) | `SharplightHostingOptions.RestartExitDelay` (`TimeSpan`) | source / binary |
| `ModelHostingOptions.Lazy`, `ModelHostingOptions.LoadStartupModels` | `Defaults.Lazy` (and per model `Lazy`); the hosted service loads the models that are not lazy | source / binary |
| `HostedModelDefaults` (`SharplightHostingOptions.Defaults`) | `HostedModelTuning`: one shape of nullable tuning keys, the base of `HostedModelOptions`; unset keys take the built-in defaults in `HostedModelSettings.Resolve` (e.g. `Defaults.Slots` is `null` until set) | source / binary |
| `HostedModelOptions.ExpertCacheGiB` (`double?`) | `HostedExpertOptions.CacheBytes` (`long?`, JSON `experts.cache`; also `HostReserveBytes`, JSON `experts.hostReserve`) | source / binary |
| `HostedModelOptions` tuning properties | inherited from `HostedModelTuning` (same names; the defaults-only ones are new on a model, the model-only ones new on the defaults) | binary |
| `HostedModelSettings.Resolve(model, defaults, lazyByDefault)` | `Resolve(model, defaults = null)` (the lazy default is `defaults.Lazy`) | source / binary |
| `HostedModelSettings.ConversationSlots` | `HostedModelSettings.Slots` (speech-to-speech conversations and live transcriptions; default 1 for task models, 4 for chat models) | source / binary |
| `ModelHostingJson.CopyTo(source, target)` | internal (it missed `FitMemory`, so `"fitMemory"` of a file was ignored); bind configuration with `AddSharplightHosting(IConfiguration)` | source / binary |
| `AddSharplightHosting(string configurationFile, configure)` (read the file at registration) | `AddSharplightHosting(IConfiguration configuration, configure)`: `builder.Configuration.GetSection("hosting")` or `new ConfigurationBuilder().AddJsonFile("hosting.json").Build()`; read when the options are built. `ModelHostingJson.Load` stays for tools | source / binary |
| `ModelKind` (`Chat`, `Embedding`, `Reranker`, `Task`) | `HostedModelKind` (`Chat`, `Embedding`, `Reranker`, `TaskModel`; JSON still `task`) — not `Sharplight.Models.ModelKinds` | source / binary |
| `ModelHostManager` (public, also resolvable from the container) | internal; use `IModelHostManager` | source / binary |
| `IModelHostManager.RemoveAsync(name, …)` | `UnregisterAsync(name, …)` (as `ModelHost.UnregisterAsync`) | source / binary |
| `IModelHostManager.PlanFit(footprint, device, cpuOffload, expertsOnDisk, memoryMode)` | `PlanFit(footprint, FitPlacement? placement = null)` (`new FitPlacement { Device = "auto", CpuOffload = true, MemoryMode = FitMemoryMode.Available }`) | source / binary |
| `Sharplight.Hosting.Fit.FitSettings` | `FitConfiguration` (a configuration the fit planner tries; not `HostedModelSettings`) | source / binary |
| `PlacedModelLoader`, `ChatModelLoaderFactory`, `TaskModelLoaderFactory` | internal (`AddSharplightHosting()` registers the factories; `TaskModelLoader`, `TaskKindClients` and `ComputeDeviceMemoryDomain` stay public) | source / binary |
| `IPreparedModel.Load(long?)` + `Load(long?, CancellationToken)` (default method) | one method `Load(long? primaryLimit, CancellationToken cancellationToken = default)`; implementers keep only the token overload | source / binary |
| `ModelHost.RestartRequired` (`DeviceLostException?`, the first) + `RestartRequiredLosses` | `ModelHost.RestartRequired` (`IReadOnlyList<DeviceLostException>`, empty while none: `RestartRequired.Count > 0`, `RestartRequired is [var first, ..]`) | source / binary |
| `ModelHost.DrainAsync(timeout, token)`: `Task` | `Task<bool>` (true when every model drained in time), as `LoadedModel.DrainAsync` / `InferenceEngine.DrainAsync` | binary |
| `ModelHost.SweepIdle()`, `ModelHost.Describe()` | internal (the idle timer runs the sweep; list models with `ModelHost.List()`) | source / binary |
| `ModelRegistration.LoadAtStartup` | `ModelRegistration.Lazy` (opposite polarity, as the hosting option; see "Changed behavior") | source / binary |
| `ModelInfo.LoadAtStartup` | `ModelInfo.Lazy` (admin JSON `load_at_startup` unchanged) | source / binary |
| `ChatModelInstance` (public) and `ChatModelInstance.Wrap(service, residentBytes)` | internal; a chat lease is `lease.As<IChatModel>()` (`IChatModel.Model` is new: the `LlmModel`, or null), an adopted service `ModelHost.Adopt(name, service)` | source / binary |
| `ModelLease.As<T>() where T : LoadedModel` | `where T : class`, so interfaces work: `lease.As<IChatModel>()`, `lease.As<ITaskClientModel>()` | binary |
| members that took `ModelKind` or `ModelHostingOptions`: `ModelHost.DefaultName(kind)`, `ModelKindMismatchException(name, expected, actual)`, `HostedModelLoadContext(settings, options, placement, services)` (and its `Deconstruct`), `TaskClientInstance(clients, residentBytes, kind, ownsClients)`, `TaskModelInstance(model, clients, residentBytes, kind)`, `TaskKindClients.HostedKind(kind)`, `DefaultModelPlacementPolicy(devices, options, remoteDevices)`, `ModelHostingJson.Parse` / `Load` / `Serialize` | the same with `HostedModelKind` / `SharplightHostingOptions` | source / binary |
| `ChatModelOptions.AutomaticMicroBatches`, `ConcurrentStages`, `AutomaticLaneSlots` | internal (the rule of `MicroBatches = 0`) | source / binary |
| `LlmLoadOptions.Sequences` | `LlmLoadOptions.Slots` (as `ChatModelOptions.Slots` and the hosting `slots`) | source / binary |
| `SharplightHostingOptions.ReserveBytes` (`long`, default 1 GiB) | `long?`, default null: each device keeps its own reserve, `SharplightHostingOptions.ReserveFor(DeviceInfo?)` (#1333); read the effective figure through `ReserveFor` or `DeviceStatus.ReserveBytes` | source |
| `ModelHostOptions.ReserveBytes` (`long`, default 1 GiB) | `long?`, default null: each pool keeps its device's reserve, `ModelHostOptions.ReserveFor(IMemoryDomain?)` (new `IMemoryDomain.PlacementReserveBytes`, default 0) (#1333) | source / binary |
| `HostStatus.ReserveBytes` (`long`) | `long?`: the configured reserve, null when unset; per device `DeviceStatus.ReserveBytes` (new) (#1333) | source / binary / JSON |

Left for after 0.6: the positional `Fit` records (`MachineProfile`, `FitConfiguration`, `FitDevice`, `FitChange`, ...) keep their positional shape.

**Speech and audio task clients** (#1084, area 5 of the 0.6 API review)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `SpeechSynthesisOptions.Voice` (`string`), `ReferenceAudio` + `ReferenceText`, `VoiceProfile` | one `Voice` of type `SpeechVoice`: `SpeechVoice.Named(name)` (a string converts, so `Voice = "af_heart"` compiles unchanged), `SpeechVoice.FromRecording(audio, text)`, `SpeechVoice.FromProfile(profile)` (a `VoiceProfile` converts); read `Voice.Name` / `Recording` / `RecordingText` / `Profile` | source / binary |
| `SpeechSynthesisOptions.SpeakerVoices`: `IReadOnlyDictionary<string, VoiceProfile>` | `IReadOnlyDictionary<string, SpeechVoice>` (a speaker can also get a recording or a named voice; the first speaker falls back to `Voice`) | source / binary |
| `SpeechSynthesisOptions.NormalizeText` (`bool`) + `TextNormalizer` | `TextNormalizer` only: `null` = the model's default, `TextNormalizers.None` = as written (was `NormalizeText = false`), `TextNormalizers.Default` = the built-in normalizer on every model | source / binary |
| `TextNormalizers.Detect` | internal (a script-based language guess; set `SpeechSynthesisOptions.Language` instead) | source / binary |
| `ISpeechLanguageList` (`LanguageNames`, through `GetService`) | `ISpeechSynthesizer.SupportedLanguages` (empty for models without a language list) | source / binary |
| `SpeechRecognitionOptions.UseVoiceActivityDetection`, `VoiceActivityDetector`, `VoiceActivityDetectorKey` | `SpeechRecognitionOptions.VoiceActivity` (`VoiceActivityDetectionOptions?`): non-null turns pre-segmentation on; the detector is the container's `IVoiceActivityDetector`, or attach one with `recognizer.WithVoiceActivityDetector(detector)` (also for a keyed detector) | source / binary |
| `Transcription` | `SpeechRecognitionResult` (same members); `ISpeechRecognizer.TranscribeAsync` returns it | source / binary |
| `TranscriptionSegment.Tokens` | internal (model token ids; `/v1/audio/transcriptions` `verbose_json` now writes an empty `tokens` array) | source / binary |
| `ISpeechConversation.ConverseAsync` | `RespondStreamingAsync` | source / binary |
| `IVoiceActivityDetector.ComputeProbabilitiesAsync` | `GetProbabilitiesAsync` | source / binary |
| `IAudioDecoder` / `IAudioEncoder` | `IAudioFileDecoder` / `IAudioFileEncoder` (same members), resolved from the container: `services.AddWavAudioCodecs()` (WAV) or `services.AddSharplightAudio()` (FLAC, MP3, Ogg); `AddSharplightServer` registers the WAV ones | source / binary |
| `WavFile`, `WavAudioDecoder`, `WavAudioEncoder`, `NativeAudioDecoder`, `NativeAudioEncoder` | internal; use `IAudioFileDecoder.Decode(path)` / `IAudioFileEncoder.Save(audio, path)` from the container | source / binary |
| `WavSampleFormat` (`Pcm16`, `Pcm24`, `Pcm32`, `Float32`) | `AudioEncodingFormat` (`WavPcm16`, `WavPcm24`, new `WavPcm32`, `WavFloat32`; `OggOpus`); `WavFloat32` and `OggOpus` have new numeric values | source / binary |
| `AudioEncodeOptions.BitrateBitsPerSecond` (`int`, 0 = default) | `BitrateKilobitsPerSecond` (`int?`, `null` = default), as `VideoEncodeOptions` | source / binary |
| `AudioBuffer.ToModelInput(rate)` | `AudioBuffer.ConvertTo(rate, 1)` (mono conversion now averages before resampling, as `ToModelInput` did) | source / binary |
| `AudioResampler` | internal; `AudioBuffer.Resample(rate)` | source / binary |
| `SpeechRecognitionOptions.Default`, `SpeechSynthesisOptions.Default`, `SpeechConversationOptions.Default`, `LiveTranscriptionOptions.Default`, `AudioGenerationOptions.Default`, `MusicGenerationOptions.Default` | `new()` | source / binary |
| `TemperatureFallbackOptions.Default` | `TemperatureFallbackOptions.Whisper` (the original Whisper's settings; equal to `new()`) | source / binary |
| `IAudioGenerator.GenerateLatentsAsync`, `IMusicGenerator.GenerateCodesAsync`, `AudioLatents`, `AudioGenerationOptions.InitialNoise` / `StepNoise` / `DecoderNoise` | internal parity-test hooks; use `GenerateAsync` / `GenerateStreamingAsync` with `Seed` | source / binary |
| `AudioLabelScore`, `Sharplight.Vision.ImageLabelScore` | `Sharplight.Tasks.LabelScore` (same members); `AudioClassification` / `ImageClassification` (constructor, `Predictions`, `Top`) carry it | source / binary |

`SpeakableText` and `SpeakableSentences` stay public: every application that speaks an LLM's answer needs them (the ASP.NET Core package does).

**Text generation requests and results** (#1082, area 3 of docs/api-review-0.6.md: one sampling type, one name per knob, one finish enum)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `Sharplight.Llm.Serving.SamplingParams` | `Sharplight.Llm.SamplingOptions` (one record for every generation path, with `PresencePenalty`, `FrequencyPenalty`, `LogitBias`; `using Sharplight.Llm;`); also the type of `SharplightServerOptions.DefaultSampling`, `ServingChatClientOptions.DefaultSampling` and `SharplightRequestDefaults.Sampling` | source / binary |
| `SamplingParams.GreedyDefault`, `SamplingParams.Greedy = true` | `SamplingOptions.Greedy` (or `Temperature = 0`); read `IsGreedy` | source / binary |
| `TextGenerationOptions.MaxNewTokens` | `TextGenerationOptions.MaxTokens` | source / binary |
| `TextGenerationOptions.Diffusion`, `GenerationRequest.Diffusion`, `ChatRequest.Diffusion`, `CompletionRequest.Diffusion` | `TextDiffusion` (on `GenerationRequestBase` for the requests) | source / binary |
| `DiffusionGenerator`, `DiffusionOptions`, `DiffusionUnmasking`, `LlmModel.CreateDiffusionGenerator()` | `TextDiffusionGenerator`, `TextDiffusionOptions`, `TextDiffusionUnmasking`, `LlmModel.CreateTextDiffusionGenerator()` | source / binary |
| `ChatRequest.IgnoreEos`, `CompletionRequest.IgnoreEos` | `StopAtEog` (inverted: `IgnoreEos = true` → `StopAtEog = false`) | source / binary |
| `GenerationRequest`, `ChatRequest`, `CompletionRequest` members `Sampling`, `StopStrings`, `StopTokenIds`, `StopAtEog`, `MinTokens`, `SkipSpecialTokens`, `Priority`, `Tenant`, `CachePartition`, `CacheSalt`, `Timeout`, `QueueTimeout`, `Logprobs`, `TopLogprobs` | inherited from the new `GenerationRequestBase` (object initializers compile unchanged; `ChatRequest` / `CompletionRequest` gained `QueueTimeout`); `ChatRequest` and `CompletionRequest` are now records (value equality, `with`) | binary |
| `ChatRequest.ToolChoice` (`ToolChoiceMode`) + `ChatRequest.ToolChoiceFunction` | `ChatRequest.ToolChoice` (`ToolChoice.Auto` / `None` / `Required` / `Function("name")`; `ToolChoice.Mode` is the `ToolChoiceMode`) | source / binary |
| `ChatRequest.EnableThinking`, `ChatRequest.ReasoningEffort` (and `enable_thinking` in `TemplateContext`) | `ChatRequest.Reasoning` (`ChatReasoning.On` / `Off` / `WithEffort("high")`; it overrides `enable_thinking` in the template context) | source / binary |
| `ChatRequest.JsonMode` | `ResponseFormat = OutputFormat.JsonObject` | source / binary |
| `ChatRequest.ResponseFormatHint` | `ResponseFormat = format.WithPromptHint(false)` (`OutputFormat.AddsPromptHint`; null = `ModelServiceOptions.ResponseFormatHint`) | source / binary |
| `Sharplight.Llm.Serving.Chat.ChatFinishReason` (`ChatEvent.Finish`, `ChatChoice.Finish`) | `Sharplight.Llm.Serving.FinishReason` (gained `ToolCalls`) | source / binary |
| `GenerationChunk.Error`, `GenerationResult.Error`, `ChatEvent.Error`, `ChatChoice.Error` (string) | `Failure` (the exception; `Failure?.Message` is the old text; a positional parameter of `GenerationChunk` / `ChatEvent` now) | source / binary |
| `ChatEvent.Content`, `ChatChoice.Content` | `Text` (as on `GenerationChunk` / `GenerationResult`) | source / binary |
| `TokenLogprob.TokenId`, `TokenLogprob.Token`, `TokenAlternative.TokenId`, `TokenAlternative.Token` | `Id`, `Text` (as on `GeneratedToken`) | source / binary |
| `InferenceEngine.GenerateAsync(GenerationRequest, …)` (streams) | `InferenceEngine.GenerateStreamingAsync` | source / binary |
| `ModelService.StartChat(ChatRequest, …)`, `ModelService.StartCompletion(CompletionRequest, …)` | `ModelService.Submit(ChatRequest, …)` / `Submit(CompletionRequest, …)` (the verb of `InferenceEngine.Submit`) | source / binary |

**Vision, image / video / audio generation, 3D and time-series task clients** (#1085, area 6 of the 0.6 API review: `{Kind}Result` names,
`{Kind}Defaults` vs `{Kind}Capabilities`, one control-image path, one forecast method, unset options = model default)

**Area 6: Vision results named `{Kind}Result`**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `Sharplight.Vision.ImageClassification` | `ImageClassificationResult` | source / binary |
| `IImageClassifier.ClassifyAsync`, `IImageEmbedder.ClassifyZeroShotAsync` → `Task<ImageClassification>`; `ITextRecognizer.RecognizeAsync` → `Task<TextRecognition>` | → `Task<ImageClassificationResult>`; → `Task<TextRecognitionResult>` (same members) | source / binary |
| `Sharplight.Vision.ObjectDetection` | `ObjectDetectionResult` | source / binary |
| `Sharplight.Vision.TextRecognition` | `TextRecognitionResult` | source / binary |
| `Sharplight.Vision.ImageSegmentation` | `ImageSegmentationResult` | source / binary |
| `Sharplight.Vision.SemanticSegmentation` | `SemanticSegmentationResult` | source / binary |
| `Sharplight.Vision.PanopticSegmentation` | `PanopticSegmentationResult` | source / binary |
| `IImageEmbedder.EmbedImageAsync` / `EmbedTextAsync` → `Task<ReadOnlyMemory<float>>` | → `Task<ImageEmbeddingResult>` (`result.Embedding`) | source / binary |

**Area 6: Vision options: unset = default**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `ObjectDetectionOptions.ScoreThreshold` `float` (0.5) / `MaxDetections` `int` (100) | `float?` / `int?`, null = the default (0.5 / 100) | source / binary |
| `ObjectDetectionOptions.NmsIouThreshold` null = no suppression | null = the model's default: none for set-based detectors, 0.7 for dense (YOLO) detectors (the behavior was already this) | doc |
| `ImageUpscalingOptions.TileSize` `int` (192) / `TilePadding` `int` (16) | `int?` / `int?`, null = the default (192 / 16; 0 still runs the whole image) | source / binary |
| `ImageClassificationOptions.TopK` `int` (5) | `int?`, null = 5 (0 still returns every class) | source / binary |
| `PanopticSegmentationOptions.ScoreThreshold` / `MaskThreshold` / `OverlapThreshold` `float` (0.5 / 0.5 / 0.8) | `float?`, null = the default | source / binary |
| `TextRecognitionOptions.MaxTokens` `int` (128) | `int?`, null = 128 | source / binary |
| `DocumentReaderOptions.ScoreThreshold` `float` (0.5) / `MaxTokensPerRegion` `int` (1024) / `Padding` `int` (4) | `float?` (null = the layout detector's default) / `int?` (null = 1024) / `int?` (null = 4) | source / binary |

**Area 6: OCR modes**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `TextRecognitionOptions.Task` | `TextRecognitionOptions.Mode` | source / binary / named arguments |
| `ITextRecognizer.Tasks` | `ITextRecognizer.Modes` | source / binary |
| `DocumentRegion.Task` (positional parameter `Task`) | `DocumentRegion.Mode` (parameter `Mode`) | source / binary / named arguments |
| `DocumentReaderOptions.TaskByLabel` | `DocumentReaderOptions.ModeByLabel` | source / binary |

**Area 6: Segmenters**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `IImageSegmenter` (prompted, SAM 2) | `IPromptableSegmenter` | source / binary |
| `services.AddImageSegmenter(...)` | `services.AddPromptableSegmenter(...)` | source / binary |
| `IUniversalSegmenter.SegmentInstancesAsync(image, options)` | `DetectAsync(image, options)` (the same instances with masks; `IUniversalSegmenter` is an `IObjectDetector`) | source / binary |
| `SegmentMask(int, int, bool[], float)`, `SegmentMask.Pixels` `bool[]` | `SegmentMask(int, int, ReadOnlyMemory<bool>, float)`, `Pixels` `ReadOnlyMemory<bool>` (`.Span` to read) | source / binary |

**Area 6: Video input of vision-language chats**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `Sharplight.Vision.VideoInput(frames, framesPerSecond = 2)` | `Sharplight.Video.VideoClip(frames, framesPerSecond)` (the rate is required; the Qwen2-VL processors assume 2), `Audio` as before | source / binary |
| `VideoInput.DefaultFramesPerSecond` | removed (pass 2.0) | source / binary |
| `VideoData.Frames` / `VideoData.FromFrames(VideoInput)` | `VideoClip` | source / binary |
| `ModelServiceOptions.VideoDecoder` `Func<VideoData, VideoInput>` | `Func<VideoData, VideoClip>` | source / binary |
| `ImagePrompts.WithImages(request, images, IReadOnlyList<VideoInput>?, ...)` | `IReadOnlyList<VideoClip>?` | source / binary |

**Area 6: Image decoding: one API, one pixel container**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `ImageCodec.Decode(bytes, maxPixels)` → `DecodedImage` (gray or RGB as stored) | `ImageCodec.Decode(bytes, maxPixels)` → `ImageInput` (8-bit RGB, gray replicated) | source / binary |
| `ImageCodec.Decode(bytes, ImagePixelFormat, maxPixels)` → `DecodedImage` | removed from the public API (internal, the ONNX `ImageDecoder` op); use `ImageCodec.Decode(bytes)` | source / binary |
| `Sharplight.ImageCodecs.DecodedImage`, `ImagePixelFormat` | internal | source / binary |
| `PngCodec.Decode(png)` / `PngCodec.Read(path)` | `ImageCodec.Decode(bytes)` / `ImageCodec.Read(path)` (package `Sharplight.ImageCodecs`, every format) | source / binary |
| `PngCodec.Decode(png, out alpha)` | `ImageCodec.Decode(bytes, out alpha)` | source / binary |
| — | `Sharplight.ImageCodecs` now depends on `Sharplight.Core` (for `ImageInput`) | package |

**Area 6: Vision-language plumbing internal**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `IMultimodalArchitecture`, `MultimodalContext`, `MultimodalPrompt`, `VisionPreprocessor`, `PreprocessedImage`, `PreprocessedVideo`, `VisionParameters`, `SamParameters`, `Qwen35Multimodal` | internal (importers and tests reach them through `InternalsVisibleTo`) | source / binary |
| `services.AddMultimodalArchitecture<T>()`, `ArchitectureCatalog.TryFindMultimodal` | internal | source / binary |
| `new ArchitectureCatalog(adapters, multimodal, auxiliaryOnly, composites)` | `new ArchitectureCatalog(adapters, auxiliaryOnly, composites)` (multimodal handlers come from the DI registration) | source / binary / named arguments |
| `VisionEncoder.Parameters` / `Preprocessor` / `Multimodal` / `Preprocess(ImageInput)` / `Encode(PreprocessedImage)` | internal; `VisionEncoder.ImageToken` (new) gives the template's image placeholder, `Encode(ImageInput)` stays | source / binary |
| `InferenceSession.Process(MultimodalPrompt, IReadOnlyList<float[]>)` | internal | source / binary |

**Area 6: Image generation: defaults and capabilities**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `ImageGenerationDefaults(Width, Height, Steps, GuidanceScale, Sampler, ClassifierFreeGuidance, ReferenceImages, ImageGuidanceScale, AestheticScore, TinyAutoencoder, ControlNet)` | `ImageGenerationDefaults(Width, Height, Steps, GuidanceScale, Sampler, ImageGuidanceScale, AestheticScore)` (default values only) | source |
| `ImageGenerationDefaults.ClassifierFreeGuidance` | `ImageGenerationCapabilities.SupportsClassifierFreeGuidance` (`IImageGenerator.Capabilities`) | source |
| `ImageGenerationDefaults.ReferenceImages` | `ImageGenerationCapabilities.MaxReferenceImages` | source |
| `ImageGenerationDefaults.ImageGuidanceScale > 0` (as "is an InstructPix2Pix editor") | `ImageGenerationCapabilities.SupportsImageGuidance` (the default value stays `ImageGenerationDefaults.ImageGuidanceScale`) | source |
| `ImageGenerationDefaults.AestheticScore > 0` (as "is conditioned on an aesthetic score") | `ImageGenerationCapabilities.SupportsAestheticScore` (the default value stays `ImageGenerationDefaults.AestheticScore`) | source |
| `ImageGenerationDefaults.TinyAutoencoder` | `ImageGenerationCapabilities.SupportsTinyAutoencoder` | source |
| `ImageGenerationDefaults.ControlNet` | `ImageGenerationCapabilities.SupportsControl` | source |
| `ImageGenerationDefaults.ControlNets` | `ImageGenerationCapabilities.ControlNets` | source |
| `ImageGenerationDefaults.ControlModes` | `ImageGenerationCapabilities.ControlModes` | source |
| (new) | `IImageGenerator.Capabilities` (implementations of `IImageGenerator` must add it) | source |

**Area 6: Image generation: control images, sampler, refiner, strength**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `ImageGenerationRequest.ControlImage` | `ImageGenerationRequest.Controls = [new ControlCondition(image)]` | source |
| `ImageGenerationOptions.ControlScale` | `ControlCondition.Scale` (per condition; `null` = 1) | source |
| `ImageGenerationOptions.ControlStart` / `ControlEnd` | `ControlCondition.Start` / `End` (per condition; `null` = 0 / 1) | source |
| `ImageGenerationOptions.ControlMode` | `ControlCondition.Mode` (required for union ControlNets) | source |
| SD3 inpainting ControlNet: `ControlScale` / `ControlStart` / `ControlEnd` on the options | one `ControlCondition` whose `Image` is the request's `Image` instance, with `Scale` / `Start` / `End` | source |
| `ImageGenerationOptions.Scheduler` | `ImageGenerationOptions.Sampler` | source |
| `ImageGenerationOptions.Refiner = refiner` | `generator.WithRefiner(refiner)` (`ImageGeneratorExtensions`; returns an `IImageGenerator` that does not own the two; `RefinerStart` stays on the options) | source |
| `ImageGenerationRequest.Strength` (`float`, 0.75) | `ImageGenerationRequest.Strength` (`float?`, `null` = `ImageGenerationRequest.DefaultStrength`, 0.75) | source |

**Area 6: Video generation**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `VideoGenerationDefaults(Width, Height, Frames, FramesPerSecond, Steps, GuidanceScale, Sampler, SizeMultiple, FrameStep, SupportsImage, NegativePrompt, RequiresImage, SupportsLastImage, DynamicGuidance)` | `VideoGenerationDefaults(Width, Height, Frames, FramesPerSecond, Steps, GuidanceScale, Sampler, NegativePrompt, DynamicGuidance)` | source |
| `VideoGenerationDefaults.SupportsImage` / `RequiresImage` / `SupportsLastImage` | `VideoGenerationCapabilities.SupportsImage` / `RequiresImage` / `SupportsLastImage` (`IVideoGenerator.Capabilities`) | source |
| `VideoGenerationDefaults.SizeMultiple` / `FrameStep` | `VideoGenerationCapabilities.SizeMultiple` / `FrameStep` | source |
| (new) | `IVideoGenerator.Capabilities` (implementations must add it) | source |
| `VideoGenerationOptions.Scheduler` | `VideoGenerationOptions.Sampler` | source |
| `VideoGenerationResult(IReadOnlyList<ImageInput> Frames, double FramesPerSecond, long Seed)` | `VideoGenerationResult(VideoClip Video, long Seed)` | source |
| `VideoGenerationResult.Frames` / `FramesPerSecond` / `Duration` | `VideoGenerationResult.Video.Frames` / `.FramesPerSecond` / `.Duration` | source |
| `VideoGenerationResult.ToClip()` | `VideoGenerationResult.Video` | source |
| `VideoGenerationUpdate(Phase, Step, TotalSteps, Result, IReadOnlyList<ImageInput>? Preview, IReadOnlyList<ImageInput>? Frames)` | `VideoGenerationUpdate(Phase, Step, TotalSteps, Result, VideoClip? Preview)` | source |
| `VideoGenerationUpdate.Preview` (denoising preview frames) | `VideoGenerationUpdate.Preview.Frames` on `Denoising` updates (a `VideoClip` at the latent frame rate) | source |
| `VideoGenerationUpdate.Frames` (decoded frames) | `VideoGenerationUpdate.Preview.Frames` on `Decoding` updates (the final frames of the update) | source |

**Area 6: Video enhancement**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `VideoEnhancementDefaults(Scale, SizeMultiple, FrameMultiple, ColorCorrection, FramesPerBatch)` | `VideoEnhancementDefaults(Scale, ColorCorrection, FramesPerBatch)` | source |
| `VideoEnhancementDefaults.SizeMultiple` / `FrameMultiple` | `VideoEnhancementCapabilities.SizeMultiple` / `FrameMultiple` (`IVideoEnhancer.Capabilities`) | source |
| (new) | `IVideoEnhancer.Capabilities` (implementations must add it) | source |
| `VideoEnhancementResult(IReadOnlyList<ImageInput> Frames, double FramesPerSecond, long Seed)` | `VideoEnhancementResult(VideoClip Video, long Seed)` | source |
| `VideoEnhancementResult.Frames` / `FramesPerSecond` / `Width` / `Height` | `VideoEnhancementResult.Video.Frames` / `.FramesPerSecond` / `.Width` / `.Height` | source |
| `VideoEnhancementResult.ToClip()` | `VideoEnhancementResult.Video` | source |
| `VideoEnhancementUpdate(Phase, Batch, TotalBatches, Result, IReadOnlyList<ImageInput>? Frames)` | `VideoEnhancementUpdate(Phase, Step, TotalSteps, Result, VideoClip? Preview)` (#1135; `Step` is still the 0-based batch) | source |
| `VideoEnhancementUpdate.Batch` / `TotalBatches` / `Frames` | `VideoEnhancementUpdate.Step` / `TotalSteps` / `Preview.Frames` | source |

**Area 6: Audio generation and audio embeddings**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `AudioGenerationDefaults(Steps, GuidanceScale, SupportsLyrics, SupportsNegativePrompt, SupportsShift)` | `AudioGenerationDefaults(Steps, GuidanceScale)` | source |
| `AudioGenerationDefaults.SupportsLyrics` / `SupportsNegativePrompt` / `SupportsShift` | `AudioGenerationCapabilities.SupportsLyrics` / `SupportsNegativePrompt` / `SupportsShift` (`IAudioGenerator.Capabilities`) | source |
| (new) | `IAudioGenerator.Capabilities` (implementations must add it) | source |
| `IMusicGenerator.AcceptsMelody` | `IMusicGenerator.Capabilities.SupportsMelody` (`MusicGenerationCapabilities`, #1135) | source |
| (new) | `IMusicGenerator.Capabilities` (implementations must add it; `AcceptsMelody` had a default) | source |
| (new) | `AudioGenerationOptions.PreviewInterval` (`int`, 0 = none; the built-in diffusion generators make no previews) | source |
| `AudioGenerationUpdate(Step, TotalSteps, Result, AudioBuffer? Audio)` / `AudioGenerationUpdate.Audio` | `AudioGenerationUpdate(Step, TotalSteps, Result, AudioBuffer? Preview)` / `AudioGenerationUpdate.Preview` | source |
| `Task<ReadOnlyMemory<float>> IAudioEmbedder.EmbedAudioAsync(...)` | `Task<AudioEmbeddingResult> IAudioEmbedder.EmbedAudioAsync(...)` (the vector is `AudioEmbeddingResult.Embedding`) | source |
| `Task<ReadOnlyMemory<float>> IAudioEmbedder.EmbedTextAsync(...)` | `Task<AudioEmbeddingResult> IAudioEmbedder.EmbedTextAsync(...)` | source |

**Area 6: Video files (Sharplight.Core `Sharplight.Video`, Sharplight.Video)**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `VideoDecoderCatalog.TryGet(out IVideoDecoder?)` | `VideoDecoderCatalog.TryFind(out IVideoDecoder?)` | source |
| `VideoEncoderCatalog.FindForPath(path)` | `VideoEncoderCatalog.TryFindForPath(path, out IVideoEncoder? encoder)` | source |
| `VideoFrame.Data` (`byte[]`) | `VideoFrame.Data` (`ReadOnlyMemory<byte>`) | source |
| `GifVideoEncoder`, `ApngVideoEncoder` (public) | internal: resolve the encoders through `VideoEncoderCatalog` (`AddVideoEncoders()`) | source |
| `FfmpegVideoEncoder` (public, incl. `Formats`, `BundledPriority`), `FfmpegVideoDecoder` (public) | internal: `AddSharplightVideo()` registers them; resolve them through `VideoEncoderCatalog` / `VideoDecoderCatalog` | source |

**Area 6: 3D (`Sharplight.ThreeD`)**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `IMeshGenerator.GenerateAsync` returns `Task<Mesh3D>` | returns `Task<MeshGenerationResult>` (`Mesh`, `Seed`; `Seed` is 0 for models that draw no noise) | source / binary |
| `MeshGeneratorCapabilities` | `MeshGenerationCapabilities` | source / binary |
| `MeshGeneratorCapabilities.AcceptsImage` / `AcceptsPrompt` / `HasColors` / `Denoises` | `MeshGenerationCapabilities.SupportsImage` / `SupportsPrompt` / `SupportsColors` / `SupportsDenoising` (also constructor parameter names) | source / named arguments |
| `MeshGeneratorCapabilities.DefaultSteps` / `DefaultGuidanceScale` / `DefaultResolution` | new `MeshGenerationDefaults` (`Steps`, `GuidanceScale`, `Resolution`) on the new `IMeshGenerator.Defaults` | source / binary |
| `MeshGenerationRequest.Image`, `Images`, `Views` (computed), `ViewAlpha(int)` | `MeshGenerationRequest.Views` (`IReadOnlyList<MeshGenerationView>`, settable); `MeshGenerationRequest.FromImage(image, alpha)` for one image | source / binary |
| `MeshGenerationRequest.ForegroundAlpha` (`byte[]?`), `ForegroundAlphas` (`IReadOnlyList<byte[]?>`) | `MeshGenerationView.ForegroundAlpha` (`ReadOnlyMemory<byte>`, empty = none) per view | source / binary |
| `MeshGenerationRequest.Sides` | `MeshGenerationView.Side` (`ObjectSide?`) per view; set it on every view or on none | source / binary |
| `MeshGenerationOptions.Steps` / `GuidanceScale` / `Seed` | `MeshGenerationOptions.Diffusion` (`MeshDiffusionOptions.Steps` / `GuidanceScale` / `Seed`) | source / binary |
| `MeshGenerationOptions.ConfidencePercentile` / `PointSource` / `ViewFit` | `MeshGenerationOptions.Reconstruction` (`SceneReconstructionOptions.ConfidencePercentile` / `PointSource` / `ViewFit`) | source / binary |
| `ISceneReconstructor.ReconstructAsync(request, MeshGenerationOptions? ...)` returning `SceneReconstruction` | `ReconstructAsync(request, SceneReconstructionOptions? ...)` returning `SceneReconstructionResult` | source / binary |
| `SceneReconstruction` | `SceneReconstructionResult` | source / binary |
| `CameraParameters(float[] Extrinsic, ..., float[] PoseEncoding)` | `CameraParameters(ReadOnlyMemory<float> Extrinsic, ..., ReadOnlyMemory<float> PoseEncoding)` (arrays still convert implicitly on construction; reading needs `.Span` / `.ToArray()`) | source / binary |
| `ReconstructedView(..., byte[] Rgb, float[] Depth, float[] DepthConfidence, float[] WorldPoints, float[] PointConfidence, ...)` | the same members as `ReadOnlyMemory<byte>` / `ReadOnlyMemory<float>` | source / binary |

**Area 6: `MeshFiles`**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `MeshFiles.ToPly(mesh)` / `ToGlb(mesh)` (bytes), `ToObj(mesh)` (string) | removed: `WritePly(mesh, stream)` / `WriteGlb(mesh, stream)` / `WriteObj(mesh, stream)` into a `MemoryStream` | source / binary |
| `MeshFiles.WriteObj(Mesh3D, TextWriter)` | `MeshFiles.WriteObj(Mesh3D, Stream)` (UTF-8 without byte-order mark; the stream stays open) | source / binary |

**Area 6: Time series (`Sharplight.TimeSeries`)**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `ITimeSeriesForecaster.ForecastAsync(ReadOnlyMemory<float> history, options, ct)` returning `TimeSeriesForecast` | removed from the interface; extension `forecaster.ForecastSeriesAsync(history, options, ct)` (`TimeSeriesForecasterExtensions`) | source / binary |
| `ITimeSeriesForecaster.ForecastBatchAsync(histories, options, ct)` | removed from the interface; extension `forecaster.ForecastSeriesBatchAsync(histories, options, ct)` (models without joint forecasting get one batched request; joint models one request per history) | source / binary |
| `ITimeSeriesForecaster.ForecastAsync(TimeSeriesForecastRequest, options, ct)` (default interface method) returning `TimeSeriesMultivariateForecast` | the one abstract interface method, returning `TimeSeriesForecastResult`; implementers must provide it. Models without covariates (`SupportsCovariates` false) now forecast the targets independently and accept targets of different lengths | source / binary |
| `TimeSeriesMultivariateForecast` | `TimeSeriesForecastResult` (same `Targets` property) | source / binary |
| `ITimeSeriesForecaster.PredictionLength` | `ITimeSeriesForecaster.DefaultHorizon` (the name the option `TimeSeriesForecastOptions.Horizon` falls back to) | source / binary |
| `TimeSeriesForecastOptions.Seed` (`int?`) | `long?` | source / binary |
| HTTP `POST /v1/timeseries/forecast`: `seed` had to fit 32 bits | any 64-bit integer | behavior |

**Embeddings, reranking, classification, span scoring** (#1086, the 0.6 API review area 7). The task kinds that are not text generation
leave `Sharplight.Llm`: `Sharplight.Llm.Embeddings` → `Sharplight.Embeddings` (text embedding, reranking, multi-vector and sparse
embedding), `Sharplight.Llm.Classification` → `Sharplight.Classification`, `Sharplight.Llm.Scoring` → `Sharplight.Scoring` (type names
unchanged unless listed). Results are `{Kind}Result`; a result's item list is named after its items (`Embeddings`, `Predictions`,
`Entities`, `Scores`); a result for one input has `TokenCount`, a batch result `TokenCounts` (per input) and `TotalTokens`. Queries vs
documents is one option on every embedder: `InputType` (`EmbeddingInputType.Query` / `Document`). Signatures that take the moved types
change with them (source compatible with the new `using`, binary breaks): `PromptSegment`, `PromptSegmentRole` (now `Sharplight.Scoring`),
AspNetCore's `AddSharplightEmbeddings(ITextEmbedder, ...)`, `AddSharplightReranker(ITextReranker, ...)`, `RetrievalModels.Embedders` /
`Rerankers`, the classification registrations and `ClassificationModels`, and Extensions.AI's `SharplightEmbeddingGenerator(ITextEmbedder, ...)`.

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `using Sharplight.Llm.Embeddings;` / `.Classification;` / `.Scoring;` | `using Sharplight.Embeddings;` / `Sharplight.Classification;` / `Sharplight.Scoring;` | source / binary |
| `TextClassification`, `TokenClassification`, `EntityExtraction` (the per-text results of `ITextClassifier`, `IZeroShotTextClassifier`, `ITokenClassifier`, `IEntityExtractor`) | `TextClassificationResult`, `TokenClassificationResult`, `EntityExtractionResult` | source / binary |
| `TokenEntity` (token classification) and `ExtractedEntity` (entity extraction) | one record `TextEntity(Label, Score, Text, Start, End, int? TokenIndex = null)`; `TokenIndex` is null for extracted entities | source / binary |
| `TextEmbeddingResult.Vectors`, `SparseEmbeddingResult.Vectors` | `.Embeddings` (as `MultiVectorEmbeddingResult.Embeddings`) | source / binary |
| `TextEmbeddingOptions.Prefix` (literal text instead of a named prompt) | removed: put literal text in the input (`"query: " + text`); `Prompt` names one of the model's prompts | source / binary |
| `TextEmbeddingOptions { Prompt = "query" }` for queries | `TextEmbeddingOptions { InputType = EmbeddingInputType.Query }` (the model's "query" prompt; `Document` picks "document", else "passage"); `Prompt` still names any prompt and takes precedence | addition |
| `SparseEmbeddingOptions.Query` (bool) | `SparseEmbeddingOptions.InputType` (`EmbeddingInputType?`, null = documents) | source / binary |
| `IMultiVectorEmbedder.EmbedQueriesAsync(queries, options, token)` / `EmbedDocumentsAsync(documents, options, token)` | `EmbedAsync(texts, new MultiVectorEmbeddingOptions { InputType = EmbeddingInputType.Query }, token)` (null / `Document` = documents) | source / binary |
| `ITextEmbedder.Tokenize(text, options)`, `ISparseEmbedder.Tokenize(text, options)` / `TokenText(index)`, `IMultiVectorEmbedder.Tokenize(text, query, options)` (synchronous, on async clients) | `Tokenizer` (`ITokenizer`) on the three interfaces: `embedder.Tokenizer.Encode(text)` (without the client's prompt / marker), `TokenText(i)` → `Tokenizer.TokenString(i)` | source / binary |
| `SparseVector(int[] indices, float[] values)` kept the caller's arrays | `SparseVector(ReadOnlySpan<int>, ReadOnlySpan<float>)` copies them (arrays and collection expressions convert) | binary; behavior |
| `TextEmbeddingLoadDefaults.Apply(options)` / `TextEmbeddingLoadDefaults.MaxBatchTokens` | the registrations (`AddTextEmbedder`, ...) and the hosting loader apply the encoder defaults themselves; for a load by hand `var options = TaskLoadOptions.ForKind(ModelKinds.TextEmbedding)` (8192 tokens per batch, F16 matrices on GPUs) | source / binary |
| `PackedModelLoadOptions` | removed (no users; its batch settings are the encoder defaults of `TaskLoadOptions.ForKind`) | source / binary |
| `SpanScorer` (a synchronous class: `new SpanScorer(model)`, `Score(segments)`, `Score(SpanPrompt)`, `Encode`, `Tokenizer`, `HeadType`, `Model`, `Definition`) | the task client `ISpanScorer` (kind `ModelKinds.SpanScoring`, `"span-scoring"`): `services.AddSpanScorer(o => ...)`, or `TaskClientProvider.Create<ISpanScorer>(model)`; `await scorer.ScoreAsync(segments, options, token)`; the model through `GetService(typeof(TaskModel))`. Hosted as a `TaskModel` model with `"task": "span-scoring"` (detected from its graphs when no task is named) | source / binary |
| `SpanScorerLoadOptions` (`MaxQuestions` 64, `MaxOptions` 512) | removed: `TaskLoadOptions` (`TaskLoadOptions.ForKind(ModelKinds.SpanScoring)`); the graph is compiled for 64 questions and 512 options (`ISpanScorer.MaxQuestions` / `MaxOptions`) | source / binary |
| `SpanScoreResult` | `SpanScoringResult` | source / binary |
| `SpanQuestionKind` | `QuestionKind` | source / binary |
| `SpanPrompt`, `SpanQuestion`, `SpanOption` (the tokenized prompt) | internal: pass `PromptSegment`s to `ScoreAsync`; `SpanScoringOptions.ParseSpecialTokens` replaces `Encode(segments, parseSpecial)` | source / binary |
| `TaskKindClients.UsesEncoderDefaults(kind)` (Sharplight.Hosting) | `TaskLoadOptions.ForKind(kind)` | source / binary |

New: `EmbeddingInputType`, `TextEmbeddingOptions.InputType`, `MultiVectorEmbeddingOptions.InputType`, `ITextEmbedder.Tokenizer`,
`ISparseEmbedder.Tokenizer`, `IMultiVectorEmbedder.Tokenizer` / `EmbedAsync`, `TaskLoadOptions.ForKind`, `ModelKinds.SpanScoring`,
`ISpanScorer`, `SpanScoringOptions`, `AddSpanScorer`. Behavior: `input_type` on `/v1/embeddings` and the Extensions.AI embedding
generator now sets `InputType` (a "passage" prompt counts as the document prompt; another `input_type` that names one of the model's
prompts still selects it).

Since 0.5 (not in a published version before): `TimeSeriesColumn.Values` (`ReadOnlyMemory<float>`), `SparseVector.Indices` / `Values`
(`ReadOnlyMemory<int>` / `ReadOnlyMemory<float>`; the constructor takes spans and copies them since #1086), `EncodedMedia.Embeddings` (`ReadOnlyMemory<float>`)
and `Sharplight.ImageCodecs.DecodedImage.Pixels` (`ReadOnlyMemory<byte>`) changed the same way.

**HTTP server, Microsoft.Extensions.AI, Distributed** (#1088, area 9 of docs/api-review-0.6.md: one way to serve a model, registrations
named after the client, one chat-client options shape)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `AddSharplightServer(ModelService model, configure)` | `var host = new ModelHost(); host.Adopt(service.ModelName, ChatModelInstance.Wrap(service)); services.AddSharplightServer(host, o => o.UnknownModelFallsBackToDefault = true)` | source / binary |
| `SharplightServerOptions.OpenAi`, `Anthropic`, `Admin`, `Metrics` | `SharplightEndpointOptions.OpenAi`, `Anthropic`, `Admin`, `Metrics` (`app.MapSharplightServer(o => ...)`; every switch is a plain `bool`, on by default) | source / binary |
| `SharplightEndpointOptions.OpenAi` / `Anthropic` (`bool?`, null = the server options), `Audio` / `Images` (`bool?`, null = `Media`) | `bool`, default true | source / binary |
| `SharplightEndpointOptions.Media` | `Audio` and `Images` (set both) | source / binary |
| `SharplightEndpointOptions.Operations` mapping `/metrics` too | `Operations` maps `/health*`, `Metrics` maps `/metrics` | behavior |
| `AddSharplightEmbeddings`, `AddSharplightSparseEmbeddings`, `AddSharplightMultiVectorEmbeddings`, `AddSharplightReranker`, `AddSharplightImageGeneration` | `AddSharplightTextEmbedder`, `AddSharplightSparseEmbedder`, `AddSharplightMultiVectorEmbedder`, `AddSharplightTextReranker`, `AddSharplightImageGenerator` (named after the client interface, like the other per-kind registrations) | source / binary |
| `AddSharplightSpeechRecognizer(string name, object? serviceKey, configure)` | `AddSharplightSpeechRecognizer(recognizer: null, name, configure)` serves the container's unkeyed `ISpeechRecognizer`; a keyed one: resolve it and pass the instance | source / binary |
| `AddSharplightSpeechRecognizer(ISpeechRecognizer, ...)` | `AddSharplightSpeechRecognizer(ISpeechRecognizer? recognizer = null, ...)` | binary |
| `AddSharplightImageGeneration(..., string name = "default", ...)`, `AddSharplightTimeSeriesForecaster(..., string name = "default", ...)` | `string? name = null` (see "Changed behavior") | binary |
| `AudioModels`, `ImageModels`, `RetrievalModels`, `ClassificationModels`, `TimeSeriesModels` | `AudioApiOptions`, `ImageApiOptions`, `RetrievalApiOptions`, `ClassificationApiOptions`, `TimeSeriesApiOptions` (same limits and defaults) | source / binary |
| their registries `AudioModels.Recognizers` / `Synthesizers` / `Conversations`, `ImageModels.Generators`, `RetrievalModels.Embedders` / `SparseEmbedders` / `MultiVectorEmbedders` / `Rerankers`, `ClassificationModels.TextClassifiers` / `ZeroShotClassifiers` / `TokenClassifiers` / `EntityExtractors`, `TimeSeriesModels.Forecasters` | internal: register models with the `AddSharplight{Client}` methods, or serve the host's (`SharplightServerOptions.ServeHostModels`) | source / binary |
| `AudioApi.MapSharplightAudio()`, `ImageApi.MapSharplightImages()`, `RetrievalApi.MapSharplightRetrieval()`, `ClassificationApi.MapSharplightClassification()`, `TimeSeriesApi.MapSharplightTimeSeries()` (and the classes) | internal: `MapSharplightServer(o => ...)` with the endpoint switches | source / binary |
| `StaticApiKeyValidator`, `DefaultModelEndpointResolver` | internal (the defaults when no `IApiKeyValidator` / `IModelEndpointResolver` is set) | source / binary |
| `ISharplightUsageObserver` | `IUsageObserver` (as `IApiKeyValidator`, `IRequestAdmission`, `IModelEndpointResolver`); also the type of `SharplightEndpointOptions.UsageObserver` | source / binary |
| `ServingChatClientOptions` (`sealed record`, `init`) | `sealed class` with settable properties (`ModelId`, `Tenant`, `CachePartition`, `CacheSalt`, `Priority`, `DefaultSampling`, `DefaultSystemPrompt`, `ResponseFormatHint`, `Timeout`: `init` → `set`; no `with`, no value equality) | source / binary |
| `ServingChatClientOptions.DefaultMaxTokens` | `DefaultMaxOutputTokens` | source / binary |
| `SharplightChatClientOptions.ModelName`, `Sampling` | `ModelId`, `DefaultSampling` (the names of `ServingChatClientOptions`) | source / binary |
| `SharplightChatClientOptions.EnableThinking` (and per call `ChatOptions.AdditionalProperties["enable_thinking"]`) | `DefaultReasoning` (`ChatReasoning.On` / `Off` / `WithEffort(...)`; per call `ChatOptions.Reasoning`); also new on `ServingChatClientOptions` | source / binary |
| `SharplightChatClientOptions.ResponseFormatHint` (`bool`, default true) | `bool?`, null = true | source / binary |
| `SharplightChatClientOptions.ToolCallStart`, `ToolCallEnd` | `IToolCallParser.StartMarker`, `EndMarker` (new interface members) | source / binary |
| `SharplightChatClientOptions.ToolCallParsers` (default `[JsonToolCallParser, XmlToolCallParser]`) | `IList<IToolCallParser>?`, null = the built-in parsers chosen by chat template | source / binary |
| `JsonToolCallParser`, `XmlToolCallParser`, `Gemma4ToolCallParser` | internal (the built-in choice; implement `IToolCallParser` for other formats) | source / binary |
| `new SharplightChatClient(backend, options, ownsBackend: true)` | `new SharplightChatClient(backend, options, ownsModel: true)` | named arguments |
| `Sharplight.Extensions.AI.TextGenerationRequest`, `Sharplight.Extensions.AI.TextGenerationResult` | `TextGenerationBackendRequest`, `TextGenerationBackendResult` (no longer collide with `Sharplight.Llm.TextGenerationResult`) | source / binary |
| `SessionGenerationBackend`, `DiffusionGenerationBackend` | internal: `new SharplightChatClient(llmModel, options, ownsModel)` picks one; implement `ITextGenerationBackend` for another engine | source / binary |
| `DistributedServiceCollectionExtensions.AddRemoteSegments` | `AddSharplightRemoteSegments` | source / binary |
| `SegmentWorkerOptions.Listen` (`string`), `Advertise` (`string?`) | `SegmentEndpoint` / `SegmentEndpoint?` (`SegmentEndpoint.Parse("host:port")`; default `0.0.0.0:7070`) | source / binary |
| `RemoteSegmentOptions.ParseBoundaryPrecision` | internal (set `BoundaryPrecision`, or `SHARPLIGHT_REMOTE_BOUNDARY`) | source / binary |
| `Frame`, `FrameKind`, `ISegmentConnection`, `ISegmentListener`, `ISegmentTransport.ConnectAsync` / `Listen`, `TcpSegmentTransport.ConnectAsync` / `Listen`, `RdmaSegmentTransport.ConnectAsync` / `Listen` | internal: the segment protocol is the package's own; choose a transport with `TcpSegmentTransport` / `RdmaSegmentTransport` (`ISegmentTransport` is implemented only by them) | source / binary |

**Importers** (#1089, area 10 of docs/api-review-0.6.md: one entry style, importer classes internal, an importer-owned inspection API, one
format-id vocabulary, pickle limits from the container)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `AceStepImporter`, `ChatterboxImporter`, `CosyVoiceImporter`, `F5TtsImporter`, `VocosImporter`, `SileroVadImporter`, `SnacImporter`, `StableAudioImporter`, `VoxCpmImporter`, `XttsImporter`, `SuperResolutionImporter`, `MiniCpmoToken2WavImporter` (and their public constants and statics, e.g. `F5TtsImporter.HtkMelFilters`) | internal; register with their `Add…Importer()` and open through `ModelLoader` | source / binary |
| `SeedVrImporter`, `Hunyuan3DImporter`, `GlinerImporter`, `PocketTtsImporter`, `MoshiImporter`, `DemucsImporter`, `TripoSrImporter` | internal; register with their `Add…Importer()`; ask what a path is with `ModelImporterCatalog.Inspect(path)` (`ModelInspection.Kind`) instead of `new XImporter().CanOpen(path)` | source / binary |
| static `KokoroImporter.Open(path)`, `WhisperCppImporter.Open(path)`, `UltralyticsImporter.Open(path)`, `SeedVrImporter.Open(path)`, `GlinerImporter.Open(path, options)`, `DemucsImporter.Open(path, options)`, `Qwen25OmniToken2WavImporter.Open(path, options)` | the instance `IModelImporter.Open(path)` (`new KokoroImporter().Open(path)`, options in the constructor); only `GgufImporter`, `HuggingFaceImporter` and `OnnxImporter` keep a static `Open` | source / binary |
| — | `IModelImporter.Inspect(ModelInspectionSource)` → `ModelInspection` (architecture, kind, recognition tasks, support level and note, quantization, problems, stored weight types, dimensions, companion role, drafter flag), `ModelImporterCatalog.Inspect(source)` / `Inspect(path)`; sources: `ModelInspectionSource.FromPath`, `FromFiles` (the first bytes of files read before a download), `FromArchitecture(format, architecture, quantization)` | new |
| `GgufHeaderProbe`, `GgufSupport`, `GgufImportCheck`, `GgufRecognitionTasks`, `GgufModelShape`, `GgufTensorEntry` | internal; `GgufImporter.Inspect(…)` / `ModelImporterCatalog.Inspect(…)` (`ModelInspection.Dimensions`, `.WeightTypes`, `.Problems`, `.Tasks`, `.CompanionRole`, `.IsDraftModel`, `.Unreadable` for a big-endian file) | source / binary |
| `HfSupport`, `HfQuantizationSupport`, `HfRecognitionTasks` | internal; `HuggingFaceImporter.Inspect(…)` (`ModelInspection.Support`, `.SupportNote`, `.Quantization`, `.QuantizationSupport`, `.Problems`, `.Tasks`) | source / binary |
| `GgufFile`, `GgufModelFiles`, `GgufTensorInfo` | internal (the GGUF readers); open GGUF models with `GgufImporter.Open` / `ModelLoader`, inspect them with `Inspect` | source / binary |
| `Sharplight.Hub.Catalog.CatalogFormats` (`Gguf`, `Safetensors`, `PyTorch`, `Diffusers`, `SingleFile`, `WhisperCpp`, `Onnx`, `Slm`, `All`, `ToModelFormat(string)`) | `Sharplight.Models.ModelFormats` (same constants and `All`; `Normalize(id)` maps the ids of earlier versions) and `ModelFormat.FromId(id)` / `format.Id` (`Sharplight.Hub.ModelFormatExtensions`) | source / binary |
| `HuggingFaceImportOptions.PyTorch` | removed: pickle limits come from the container only, `services.Configure<TorchCheckpointOptions>(o => …)` | source / binary |
| `TorchCheckpointOptions.Default` (one shared mutable instance) | `new TorchCheckpointOptions()` | source / binary |
| `PyTorchServiceCollectionExtensions.AddPyTorchImporter(Action<TorchCheckpointOptions>? configure = null)` (registered the super-resolution and TripoSR importers) | `AddSuperResolutionImporter()` and `AddTripoSrImporter()`; limits with `services.Configure<TorchCheckpointOptions>(…)` | source / binary |
| `new HuggingFaceImporter(options)`, `HuggingFaceImporter.Open(path, options)` | `new HuggingFaceImporter(options, torch)`, `Open(path, options, torch)` (`TorchCheckpointOptions? torch = null`); likewise the constructors of `KokoroImporter` and the internal importers | binary |
| `HuggingFaceImportOptions.IncludeMtp` | `IncludeMultiTokenPredictionLayers` | source / binary |
| `TorchCheckpointFile` (with `BasePointer`), `TorchTensorEntry`, `TorchPermutation`, `TorchWeightNorm`, `TorchTensorWeightSource`, `TorchDType`, `TorchDTypeExtensions` | internal (importers reach them through `InternalsVisibleTo`); `TorchCheckpointOptions` and `UnsafePickleException` stay public | source / binary |
| `ImportanceMatrixFile.ToCanonical(values, out unmapped, sourceArchitecture)` and `ToCanonical(values, weightNames, sourceArchitecture, fusedTensors, out unmapped)` | `ToCanonical(values, sourceArchitecture)` / `ToCanonical(values, weightNames, sourceArchitecture, fusedTensors)` → `ImportanceMatrixMapping(Canonical, Unmapped)` | source / binary |
| `ImageDecodeKernel` (`Decoder { get; set; }`, `MissingDecoderReason`, `Decode`), `ImageDecodeFunction`, `OnnxImageDecoding.Register()` (a process-wide decoder) | `IImageDecoder` (Core, `Sharplight.Runtime`), `OnnxImageDecoder` (registered by `AddOnnxImporter()`), passed to the CPU provider: `AddCpuProvider()` takes it from the container, by hand `new CpuProvider(options, new OnnxImageDecoder())` | source / binary |
| `new CpuProvider(CpuProviderOptions)` | `new CpuProvider(CpuProviderOptions, IImageDecoder? imageDecoder = null)` | binary |
| `OnnxImporter.NodeParameters(source)`, `OnnxNodeParameters`, `new OnnxImporter()`, `new OnnxImporter(OnnxImportOptions)` | internal (`AddOnnxImporter(o => …)` configures the importer; `OnnxImporter.Open` stays) | source / binary |
| `OnnxGraphAdapter.Build(ModelSourceSet, AdapterOptions)` (instance) | the static `OnnxGraphAdapter.Build(source, optimizeGraphs)`; the adapter's `IModelAdapter.Build` is an explicit implementation used by `AddOnnxImporter()` | source / binary |
| `OnnxImportOptions.InputShapes` / `ConstantInputs` / `SequenceInputLengths` / `InputValueBounds` / `ImageSizes` (`Dictionary<…>`), `AbsentInputs` (`HashSet<string>`) | `IDictionary<…>` / `ISet<string>` | source / binary |
| `OnnxOutputLayout(int, int[] Permutation)` | `OnnxOutputLayout(int, IReadOnlyList<int> Permutation)` | source / binary |

**Device and provider options, native library locations, toggle API** (#1091)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `DeviceOptions.Settings` (string dictionary: `threads`, `subgroup_size`, `max_shared_memory`, `submission_budget_ms`, `concurrent_workgroups`) | typed properties: `Threads`, `SubgroupSize`, `MaxSharedMemoryBytes`, `SubmissionBudget` (`TimeSpan?`), `ConcurrentWorkgroups` | source / binary |
| `DeviceOptions.FeatureToggles` | removed: set toggles process-wide with `FeatureToggles.Set` / `Apply` or `SharplightHostingOptions.FeatureToggles` before devices open | source / binary |
| `DeviceOptions.ResolveSubmissionBudgetMs`, `ResolveConcurrentWorkgroups` | internal (providers resolve them; set `SubmissionBudget` / `ConcurrentWorkgroups`) | source / binary |
| `DeviceOptions.DisabledFeatures`, `KnownDeviceOptions.DisabledFeatures` (`ISet<string>`, get-only) | `{ get; set; }` (one rule: settable options classes `ISet<string> { get; set; }`, records `IReadOnlySet<string> { get; init; }`) | none (setter added) |
| `TaskLoadOptions.DisabledFeatures` (ordinal comparer) | case-insensitive like every other feature set | behavior |
| `PrecompileOptions.DisabledFeatures`: `IReadOnlyCollection<string>` | `IReadOnlySet<string>` (`new HashSet<string>(list, StringComparer.OrdinalIgnoreCase)`) | source / binary |
| `DeviceFeatures.DisabledByEnvironment` | internal; `DeviceFeatures.Effective(set)` applies `SHARPLIGHT_DISABLE_FEATURES` | source / binary |
| `FeatureToggles.Read`, `ReadBool`, `Peek`, `Normalize`, `Prefix` | internal (engine code reads toggles; `ParseAssignment(name + "=").Key` gives the canonical name) | source / binary |
| `FileCompilationCache.EnvironmentVariable`, `FileCompilationCache.ResolveDirectory` | internal: place the kernel store with `StorageLayout` + `DeviceOptions.UseCompilationCache` (or `KernelCacheDirectory`); `SHARPLIGHT_COMPILATION_CACHE` stays the documented process override (now read as a feature toggle) | source / binary |
| `new CpuProvider()` and `new CpuProvider(CpuProviderOptions)` | one `CpuProvider(CpuProviderOptions? options = null, IImageDecoder? imageDecoder = null)` (the decoder parameter is from #1089) | binary |
| `CpuProvider.SupportsWeightType(type)` (static) | capability query `IExecutionProvider.SupportsWeightType(type)` (default true; the CPU provider answers from its kernels): `((IExecutionProvider)new CpuProvider()).SupportsWeightType(type)` | source / binary |
| `MetalProvider.CompletePortableCodeAsync`, `CudaProvider.CompileWithDeviceCodeAsync` / `CanCompileDeviceCodeFor` (public on the class) | through `IExecutionProvider` / `IOfflineDeviceCodeCompiler` only | source / binary |
| `VulkanProvider.ProviderName` (internal) | public const, as on the other providers | none |
| `MetalProviderOptions.UnifiedMemoryOnly` (default true) | `IncludeDiscrete` (default false; the inverse) | source / binary |
| — | `VulkanProviderOptions.IncludeIntegrated` (default true), `VisibleDevices` (`SHARPLIGHT_VK_DEVICES` is the fallback) | new |
| `VulkanProviderOptions.EnableValidation` default read from `SHARPLIGHT_VK_VALIDATION` | default false; the variable is applied by the provider as a process override | behavior |
| `SHARPLIGHT_VULKAN_LIBRARY` | `VulkanProviderOptions.LibraryPath` (variable = fallback) | new option |
| `SHARPLIGHT_CUDA_RUNTIME_DIR`, `SHARPLIGHT_CUDA_BLAS_DIR` | `CudaProviderOptions.RuntimeDirectory`, `BlasDirectory` (variables = fallback) | new option |
| `SHARPLIGHT_FFMPEG_DIR` | `SharplightVideoOptions.FfmpegDirectory` (variable = fallback); `new FfmpegVideoDecoder()` → `FfmpegVideoDecoder(IOptions<SharplightVideoOptions>? options = null)` | new option; binary for the constructor |
| `SHARPLIGHT_AUDIO_LIBRARY` | `NativeAudioDeviceOptions.LibraryPath` (variable = fallback) | new option |

The native loaders are process-wide and load once: a library option takes effect when its provider / codec is created before the
first load; a different value afterwards throws `InvalidOperationException`. Toggles parse alike (#1091): `SHARPLIGHT_FP8_BLOCK_SCALED`
takes `on` / `off` (an empty value is unset everywhere), `SHARPLIGHT_SSD_SEGMENTS=off` turns the segments off instead of failing,
`SHARPLIGHT_COMPILE_THREADS` and `SHARPLIGHT_EXPERT_PREDICT_RANKS` / `_MASS` ignore malformed values.

**Package API** (#1094, area 15 of the 0.6 API review: one name for artifact sets, the package operations as one service with progress and
cancellation, `ModelPackage.Inspect`, version 1 kernel sets retired)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `ModelConverter` | `PackageTools`: the one service of every package operation (singleton of `AddPackageImporter()` and every importer / architecture registration); `Convert(...)` gains `IProgress<PackageProgress>? progress` and a `CancellationToken` | source / binary |
| `PackageOptimizer.Optimize(path, dst, options)` | `packages.Optimize(path, dst, options, progress, ct)` (`PackageOptimizer` is internal) | source / binary |
| `PackageQuantizer.Quantize(path, dst, options)`, `PackageQuantizer.Plan(definition, options)` | `packages.Quantize(path, dst, options, progress, ct)`; the plan: `PackageQuantizeOptions.DryRun` (`PackageQuantizer` is internal) | source / binary |
| `PackageRebuilder.Rebuild(loader, path, dst, PackageRebuildOptions)`, `PackageRebuildOptions` | `packages.Rebuild(path, dst, PackageBuildOptions, progress, ct)` (the loader is the service's) | source / binary |
| `PackagePrecompiler.PrecompileAsync` (four overloads: providers / providers + `DeviceProfileTarget`s / provider + device / provider + profile), `DeviceProfileTarget` | `packages.PrecompileAsync(path, targets, options, progress, ct)` with `PrecompileTarget.AllDevices(provider)`, `PrecompileTarget.Device(provider, device)`, `PrecompileTarget.Profile(provider, profile)` (`PackagePrecompiler` is internal) | source / binary |
| `PackagePrecompileException` (a single device or profile that failed) | removed: every failed target is in `PackagePrecompileResult.Skipped` with `Failed = true`, its error a progress message; a profile its provider does not compile for is skipped instead of throwing `NotSupportedException` | source / binary |
| `PackagePrecompileReport`, `PackagePrecompileReport.Failures` | `PackagePrecompileResult`; `Skipped.Where(s => s.Failed)` | source / binary |
| `CodeSetSummary` (also the type of `DevicePrecompileResult.Portable` / `DeviceCode` and its constructor) | `ArtifactSetSummary` | source / binary |
| `ModelPackage.AddArtifacts`, `Strip`, `RemoveArtifactSets`, `Compact` | `packages.AddArtifacts`, `Strip`, `RemoveArtifactSets`, `Compact` (each with `progress` and a `CancellationToken`) | source / binary |
| `ModelPackage.Save(path, definition, artifacts, Action<string>? log)` | `Save(path, definition, artifacts, IProgress<PackageProgress>? progress, CancellationToken)` | source / binary |
| `ModelPackageReader.Open(path)`, `ModelPackageReader.SectionKinds` | `ModelPackage.Inspect(path)`; the section kinds are internal (see the next row) | source / binary |
| `PackageInfo.Sections` (`PackageSectionInfo`), `PackageInfo.HeaderLength`, `SectionTableOffset`, `SectionTableLength`, `ModelPackage.SectionKinds` | internal (#1131): `PackageInfo` describes the model, not the file layout. Read the header and section table yourself (format in docs/model-format.md "Container"); attachments are in `PackageInfo.Attachments`, artifact sets in `ArtifactSets`, by id | source / binary |
| `ArtifactSetInfo.Offset` / `Length`, `ArtifactEntryInfo.Offset`, `UnreadableArtifactSetInfo.Offset` / `Length` | internal (#1131); the set's size: `TotalBytes` (entry bytes), its section extent from the section table (the ARTS entry named by `Id`) | source / binary |
| `PackageAttachmentInfo(Name, Offset, Length)`, `PackageWeightInfo(Name, Type, Shape, Offset, ByteSize)` | `PackageAttachmentInfo(Name, Length)`, `PackageWeightInfo(Name, Type, Shape, ByteSize)`: the file offsets are internal (#1131) | source / binary |
| `ConversionOptions.Log`, `PackageOptimizeOptions.Log`, `PackageQuantizeOptions.Log`, `PrecompileOptions.Log`, `PrecompileOptions.Progress` | the operation's `IProgress<PackageProgress>`; precompilation reports `PrecompileProgress` (now a `PackageProgress`, with the kernel counts in `Kernels`) and plain messages | source / binary |
| `ConversionOptions.KvCacheType` (`DataType`, default f16) | `DataType?` on the new base `PackageBuildOptions` (null = f16, or the package source's own); `ConversionOptions : PackageBuildOptions : PackageWriteOptions` (`KeepArtifacts`); `PackageOptimizeOptions` and `PackageQuantizeOptions` derive from `PackageWriteOptions` | source / binary |
| `CompilationCache` | `ArtifactSet` (`ModelPackage.ReadArtifactSets`, `CompilationArtifacts.Recorded` / `Export`, `CodeSet.ToArtifactSet()` return it); `ICompilationCache` / `FileCompilationCache` keep their names (the driver-level key/value cache) | source / binary |
| `ICompilationCacheStore` | `IArtifactSetStore` (`ArtifactStore`, `CompilationArtifacts.Stored`, `PortableCompilationRequest.Stored`, `IExecutionProvider.CompletePortableCodeAsync` / `StoreDeviceCodeAsync`, `ArtifactCompatibility.Check`) | source / binary |
| `ModelSource.CompilationCaches` | `ModelSource.Artifacts` | source / binary |
| `PortableCodeSet.FromArtifactSet(CompilationCache)`, `new ModelPuller(hub, downloader, store, ModelConverter)` | the same with `ArtifactSet` / `PackageTools` | source / binary |
| `CompilationArtifacts.Matching(store, device, target)` | `Matching(store, target)` | source / binary |
| `ArtifactCompatibility.IdOf(descriptor)` | `ArtifactDescriptor.Id(descriptor)` | source / binary |
| `ArtifactTiers.Mixed`, `ArtifactDescriptorKeys.LegacyKernelSetKind`, `ArtifactSetInfo.IsLegacy`, `IComputeDevice.CompilationTarget` | removed with the version 1 kernel sets (see "Changed behavior") | source / binary |
| `Sharplight.Hub.PrecompileTarget(providers, options, progress)`, `PullOptions.Precompile` | `PullPrecompile(targets, options, progress)` (`IReadOnlyList<PrecompileTarget>`, `IProgress<PackageProgress>`) | source / binary |

**Serving engine surface** (#1093, area 14 of docs/api-review-0.6.md: one way to build an engine, the decoders, speculators and prompt
assembly internal). The engine comes from `LlmModel.CreateEngine(ChatModelOptions)` (slots, KV cache, `EngineOptions`, speculation,
micro-batches, image / audio input), the same engine a hosted chat model serves. Custom speculators and the token-level media path are no
longer public.

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `new InferenceEngine(model.CreateBatchDecoder(slots, ...), model.Tokenizer, options)`, `new InferenceEngine(IReadOnlyList<IBatchDecoder>, ...)` | `model.CreateEngine(new ChatModelOptions { Slots = slots, KvCacheTokens = ..., MicroBatches = ..., Engine = options })` | source / binary |
| `LlmModel.CreateBatchDecoder(...)`, `IBatchDecoder`, `MultiSequenceDecoder`, `SessionBatchDecoder`, `SequenceInput`, `EmbeddingRun` | internal (`LlmModel.CreateEngine`) | source / binary |
| `new ModelService(engine, chatTemplate, options, images[, audio])` | `new ModelService(engine, options)`: the model's chat template and the image / audio prompts come with an engine from `CreateEngine` (`ModelServiceOptions.ChatTemplate` still overrides the template) | source / binary |
| `LlmModel.CreateSession`, `InferenceSession`, `Generator` (single-sequence generation over raw logits) | `LlmModel.CreateTextGenerator()` (`ITextGenerator.GenerateAsync` / `GenerateStreamingAsync`), or `CreateEngine` | source / binary |
| `ChatModelOptions.Speculator` (`Func<LlmModel, ISpeculator?>`), `EngineOptions.Speculator` | `ChatModelOptions.NgramDraftTokens` (n-gram drafts; `MtpDraftTokens` keeps precedence for models with a draft head). A `SpeculationMode` enum as the review suggested would have needed a second draft count for the fallback that hosting, the CLI and Studio all use, so the two counts stay | source / binary |
| `NgramSpeculator`, `MtpSpeculator`, `BlockDraftSpeculator`, `ISpeculator`, `SpeculationRequest`, `LlmModel.CreateMtpSpeculator` | internal (`ChatModelOptions.NgramDraftTokens`, `MtpDraftTokens`, `DraftMinConfidence`) | source / binary |
| `EngineOptions.StepFloor`, `BatchTokensPerSequence`, `BatchTokensGranule`, `TileAwarePrompts`, `PricedPromptChunks`, `SmallChunkRowsPerSequence`, `StepShapeBuckets`, `PricedStepShapes`, `PrepareDecodeSteps`, `FairShareHalfLife`; `StepFloorPolicy` | internal (defaults unchanged; process-wide toggles, see "Changed behavior") | source / binary |
| `GenerationRequest.PromptContent`, `PromptMedia`, `PromptPositions`, `NextPosition`, `PromptMediaWeights`, `PromptLookahead`, `BypassPrefixCache`; `PromptLayout`, `PromptMedia`, `PromptContentKey`, `MediaContent`, `EncodedMedia`, `IMediaEncoder`, `ImagePrompts`, `AudioPrompts`, `LlmModel.CreateAudioPrompts` | internal: image and audio input go through `ModelService` (chat parts) over an engine created with `ChatModelOptions.ImageInput` / `AudioInput` | source / binary |
| `HostedModelTuning.StepFloor`, `StepRowsPerSequence`, `StepShapeBuckets` (`Sharplight.Hosting`) | removed (toggles, see "Changed behavior") | source / binary |
| `ChatOutputParser`, `ChatOutputParserOptions`, `Gemma4Values`, `JsonClr` | internal (used by `ModelService`, `Sharplight.Extensions.AI` and `Sharplight.AspNetCore`) | source / binary |

**Sharplight.Hub** (#1095)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `FileDownloader.DownloadAsync(request, progress, Action<string>? log, cancellationToken)` | `DownloadAsync(request, progress, ILogger? logger, cancellationToken)` (`Microsoft.Extensions.Logging`; retry notices are warnings) | source / binary |
| `PullOptions.Log` (`Action<string>?`) | `PullOptions.Logger` (`ILogger?`; stage messages at `Information`, precompile problems at `Warning`) | source / binary |
| `ModelStoreTransfer.Transfer(source, destination, move, Action<string>? log, cancellationToken)` | `Transfer(source, destination, move, ILogger? logger, cancellationToken)` | source / binary |
| `ModelPuller.InstallAsync(CatalogInstallPlan, PullOptions?, CancellationToken)` | `ModelPuller.PullAsync(CatalogInstallPlan, PullOptions?, CancellationToken)` (an overload of `PullAsync(ModelReference, ...)`) | source / binary |
| `ModelManifest.Directory { get; set; }` | `{ get; init; }` (the store sets it when it reads a manifest) | source / binary |
| `new HubModelSummary(id, downloads, likes, gated, library, pipeline, parameters, formats, variants, ...)` (positional record) | init properties: `new HubModelSummary { Id = ..., Downloads = ..., ... }` (`Id` is `required`; the rest default to 0, `false`, `null`, empty); the constructor and `Deconstruct` are gone | source / binary |
| `new HubRepository(id, revision, commit, gated, files, architecture, license, baseModel)` (positional record) | init properties: `new HubRepository { Id = ..., Revision = ..., Commit = ..., Files = ... }` (`Id`, `Revision`, `Commit`, `Files` are `required`); the constructor and `Deconstruct` are gone | source / binary |
| `CatalogQualityTiers` | internal (the tiers are the feed's `Sharplight.ModelFeed.PackageQualityTiers`) | source / binary |
| `CatalogDocSection`, `CatalogDocRow`, `CatalogDocColumn` | internal types of the catalog tool (`tools/catalog`): the documentation tables are tooling | source / binary |
| `VerifiedCatalog.DocSections` (`IReadOnlyList<CatalogDocSection>`), `CatalogEntry.Doc` (`IReadOnlyList<CatalogDocRow>`) | `JsonArray?`: kept as written in the file and ignored by the library; only the catalog tool reads them | source / binary |
| (new) | `services.AddSharplightHub(Action<HubClientOptions>? configure = null)` (`HubServiceCollectionExtensions`): registers `HubClientOptions`, `HubClient`, `FileDownloader`, `ModelStore` and `ModelPuller` on one container-owned `HttpClient` | new |

**Sharplight.ModelFeed: publishing in its own package, client registration** (#1095; applications that only read feeds keep
`Sharplight.ModelFeed`, feed operators and tools add `Sharplight.ModelFeed.Publishing`)

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `FeedPublisher`, `FeedPublishOptions`, `FeedPublishResult`, `FeedMirror`, `FeedVerifier`, `PackageFileHasher` (namespace `Sharplight.ModelFeed.Publishing`) in package `Sharplight.ModelFeed` | same names and namespace in the new package `Sharplight.ModelFeed.Publishing` | source (add the package) / binary |
| `FeedSigningKey` (namespace `Sharplight.ModelFeed.Signing`) in package `Sharplight.ModelFeed` | same name and namespace in package `Sharplight.ModelFeed.Publishing` | source (add the package) / binary |
| `services.AddModelFeed()` registered `FeedPublisher` | not registered (`new FeedPublisher(time)` where a feed is written) | source where the publisher was resolved |
| `FeedMirror.CopyAsync(client, folder, filter, Action<string>? log, ct)`, `FeedVerifier.VerifyAsync(client, packageFiles, Action<string>? log, ct)` | `ILogger? logger` (Microsoft.Extensions.Logging) | source / binary |
| `FeedJsonContext` (public, a `JsonTypeInfo` per document type) | internal; read and write documents with `FeedJson.Read<T>(bytes, what)` / `FeedJson.Write<T>(value)` | source |
| `FeedJson.Read<T>(bytes, JsonTypeInfo<T> type, what)`, `FeedJson.Write<T>(value, JsonTypeInfo<T> type)` | `FeedJson.Read<T>(bytes, what)`, `FeedJson.Write<T>(value)` (`NotSupportedException` for a type that is no feed document) | source / binary |
| `HttpFeedTransport`, `FolderFeedTransport` | internal; `FeedTransports.Create(location, http)` | source |
| `FeedTransports.Create(string location, HttpClient http)` | `Create(string location, HttpClient? http = null)` (folders need no client; an HTTP(S) location without one throws `ArgumentException`) | binary |
| `FeedClient.Transport` | internal; keep the `IFeedTransport` you passed to the constructor (e.g. for `PackageDownloader`) | source |
| `FeedClient.StateKey` | internal (the key passed to `IFeedStateStore`: the location, plus `#channel`) | source |
| `DetachedSignature`, `FeedTrust`, `FeedKeyFile`, `JwsHeader` (Sharplight.ModelFeed.Signing) | internal: signing is `FeedSigningKey.SignDocument`, verification happens in `FeedClient` | source |
| (none) | new: `services.AddModelFeedClient(o => { o.Location = ...; o.Channel = ...; o.TrustedRoots = [...]; })` registers one `FeedClient`; `FeedClientOptions.Location` | addition |

**Core internals sweep** (#1096, API review area 17): types only the engine's own packages use became internal (with
`InternalsVisibleTo` for the providers, importers and tests that need them). Third-party execution providers and architectures are not
a 0.x goal; the extension interfaces (`IExecutionProvider`, `IComputeDevice`, `ICompiledSegment`, `IModelAdapter`, `ICompositeModelAdapter`,
`IMultimodalArchitecture`) stay public.

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| Architectures: `AceStepAdapter`, `BiRefNetAdapter`, `ChromaAdapter`, `ChromaCompanionAdapter`, `ClapAdapter`, `CompanionSlot`, `ConformerAsrAdapter`, `ConvNextClassifierAdapter`, `Da3DepthAdapter`, `DacAdapter`, `DecoderAdapter`, `DemucsAdapter`, `DepthEstimationAdapter`, `DepthMemoryAdapter`, `DetrAdapter`, `DiffusionCompanionAdapter`, `Eagle3DraftHead`, `EncodecAdapter`, `EncoderAdapter`, `EncoderDecoderAdapter`, `Flux2Adapter`, `Flux2CompanionAdapter`, `FluxAdapter`, `FluxCompanionAdapter`, `HiggsAudioCodecAdapter`, `HunyuanVideoAdapter`, `HunyuanVideoCompanionAdapter`, `HybridAdapter`, `ImageEncoderAdapter`, `ImageTextAdapter`, `Krea2Adapter`, `Krea2CompanionAdapter`, `LatentDecoderAdapter`, `LatentDiffusionAdapter`, `LtxAdapter`, `LtxCompanionAdapter`, `MbConvClassifierAdapter`, `MimiAdapter`, `MusicGenAdapter`, `NemotronHAdapter`, `PpDocLayoutAdapter`, `Qwen35Adapter`, `Qwen35Multimodal`, `Qwen3TtsCodecAdapter`, `QwenImage21Adapter`, `QwenImage21CompanionAdapter`, `QwenImageAdapter`, `QwenImageCompanionAdapter`, `ResNetClassifierAdapter`, `RfDetrAdapter`, `RrdbNetAdapter`, `RtDetrAdapter`, `Rwkv6Adapter`, `Rwkv7Adapter`, `Sam2Adapter`, `Sd3Adapter`, `Sd3CompanionAdapter`, `SegformerAdapter`, `SharedKvDraftHead`, `SileroVadAdapter`, `StableAudio3Adapter`, `StableAudioAdapter`, `SwinIrAdapter`, `WanAdapter`, `WanCompanionAdapter`, `Wav2Vec2CtcAdapter`, `YolosAdapter`, `ZImageAdapter`, `ZImageCompanionAdapter` | internal; `services.AddBuiltinArchitectures()` registers them, models load through the importers | source / binary |
| Graph passes: `ConstantFolding`, `CommonSubexpressionElimination`, `DeadNodeElimination`, `IdentityElimination`, `ViewChainSimplification`, `IGraphPass`; `GraphOptimizer` constructor, `Passes`, `CreateDefaultPasses`, `PipelineId`, `OptimizedProperty`, `DisableEnvironmentVariable`, `MaxRounds` | internal; `GraphOptimizer.Default`, `Optimize`, `IsOptimized`, `PrepareForLoad` stay (`SHARPLIGHT_NO_GRAPH_OPT` still disables the phase) | source / binary |
| `MultiSequence`, `SamplingHead`, `RecurrentRollback`, `RecurrentSnapshots` | internal (graph helpers of the batch decoders) | source / binary |
| Jinja: `JinjaEnvironment`, `JinjaTemplate`, `JinjaDict`, `JinjaJson`, `JinjaValue`, `CallArgs`, `FilterFunction`, `TestFunction`; `ChatTemplate(source, bos, eos, JinjaEnvironment? environment)`, `ChatTemplate.Environment`, `ChatTemplate.CreateDefaultEnvironment()` | internal; `new ChatTemplate(source, bosToken, eosToken)` (custom filters and tests are no longer registrable) | source / binary |
| Provider helpers: `SharedArena<T>`, `SharedArenaBuffer<T>`, `SharedWeights`, `SharedWeightLease<T>`, `WeightBufferKey`, `LoadProgressCounter`, `SegmentIoPlan`, `ExpertReadTuning`, `ExpertAdmission`, `ActivationRangeProbe`; `CompileOptions.SharedWeights` / `SegmentIo`, `LlmModel.SharedWeights`, `TaskModel.SharedWeights` | internal (the models share weights between their compilations themselves) | source / binary |
| `VulkanSegment`, `MetalSegment`, `CudaSegment` (public for profiling) | internal; profile through `IProfiledSegment` (`compiled.Segments.OfType<IProfiledSegment>()`: `Profile`, `LastGpuMs`, `ProfileData`, `ResetProfile()`, `ProfileReport(top)`, `Stats(tokens)`, `Schedule(tokens)`) | source / binary |
| `CudaException` (raw `CUresult`) | internal; failed work of a CUDA segment throws `DeviceExecutionException` (device losses stay `DeviceLostException`), the driver's code is in the inner exception | source / behavior |
| Sharplight.Shaders: `SlangCompiler`, `KernelCompiler`, `Bindings`, `BufferDecl`, `BufferKind`, `BufferRange`, `CompileStatistics`, `CompiledKernel`, `FloatArg`, `Grid`, `KernelArg`, `KernelCompilationException`, `KernelLaunch`, `KernelProgram`, `KernelVariant`, `LibraryKernel`, `LoweringOptions`, `PointerArg`, `ShaderTarget`, `ShaderTypes`, `SymbolArg`, `TensorRef`, `UIntArg`, `WeightRepack`, `WeightRepacker` and the rest of `Sharplight.Shaders.Lowering` | internal (used by the GPU providers only); `KernelCompilerUnavailableException` stays public | source / binary |
| Importer helpers: `LatentAttentionWeights`, `AdapterTokenTable`, `CodebookWeight` (and `WeightInfo.Codebook`), `RopeScaling`, `IStoredBlockEncoding` (and `IWeightSource.TryGetEncodedFileRange`), `OcrRecognitionTasks`, `WeightPatches` | internal | source / binary |
| DSP and graph builders: `OverlapAdd`, `Window`, `HtkMelFilterBank`, `SlaneyMelFilterBank`, `PositionGridResampling`, `DiffusionGraphs`, `VideoDiffusionGraphs` | internal (the graph contracts are documented in api-overview.md / model-support.md by their names and values) | source / binary |
| Storage seams: `StorageSelection`, `StoragePointer`, `StorageWriteProbe`; `StorageEnvironment.GetVariable` / `CanWrite` setters | internal (the getters stay public; tests set them through `InternalsVisibleTo`) | source / binary |
| `WellKnown.ClassifierLabels` (`"classifier_labels"`, the label count) | `WellKnown.ClassifierLabelCount` (same key; `CanonicalKeys.ClassifierLabels` is the label names) | source |

**`ImageInput` → `RgbImage`** (#1092, area 13 of docs/api-review-0.6.md). The 8-bit RGB image type is also the type of results (upscaled
images, generated images, video frames), so it is no longer named an input. Same namespace (`Sharplight.Vision`), same members; the planar
converters moved onto it. `ImageData` (chat image parts) is unchanged.

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `Sharplight.Vision.ImageInput` (every member and every API that takes or returns it) | `Sharplight.Vision.RgbImage` | source / binary |
| Members whose signature only changed by the rename: `IImageUpscaler.UpscaleAsync`, `IDepthEstimator.EstimateAsync`, `DocumentReader.ReadAsync`, `VideoEnhancerExtensions.EnhanceImageAsync`, `VideoFrame.ToImage`, `PngCodec.EncodeRgba`, `ImageGenerationRequest.Mask`, `VideoGenerationRequest.LastImage`, the `ImageGenerationResult` / `ImageGenerationUpdate` constructors | the same members with `RgbImage` | binary (source where the type is named) |
| `Sharplight.Imaging.PlanarImage.FromPlanar(planes, width, height, low, high)` | `RgbImage.FromPlanar(planes, width, height, low, high)` | source / binary |
| `Sharplight.Imaging.PlanarImage.ToPlanar(image, planes, low, high)` | `image.ToPlanar(planes, low, high)` | source / binary |

## 0.4 → 0.5

**0.5 (never published).** `release/v0.5` was cut (2026-12-02) but never published on nuget.org; its changes ship in 0.6.
Apply this section when coming from 0.3.x or 0.4, before "0.5 → 0.6".

### Packages

No package was renamed or removed; every 0.4 package ships in 0.5 under the same id.

- **`Sharplight.Vulkan` no longer brings `Sharplight.Vulkan.MoltenVK` along** (#661): Mac apps that use the Vulkan provider add the
  `Sharplight.Vulkan.MoltenVK` package themselves. Without it the provider reports itself unavailable on macOS (Metal and CPU are
  unaffected).
- `Sharplight.AspNetCore` now depends on `Sharplight.ImageCodecs` (page images on `/v1/embeddings`, #528).
- `Sharplight.Native` (the C API, docs/c-api.md) is new and is not a NuGet package of its own.

### Changed behavior and defaults

- **`/health/ready` means resident** (#643): it answers 200 only while a model is loaded. A lazy model that has not been loaded yet, or
  was unloaded after being idle, answers 503 `not_loaded` (`loading` during a load). Requests still load lazy models. To keep the old
  rule (ready when a model can be loaded), set `SharplightServerOptions.ReadyWhenModelsLoadable`; to make an instance ready, load the
  model (`/admin/models/{name}/load`, or not lazy).
- **Default devices** (#407): without an explicit choice, discrete GPUs come before integrated ones (the CLI and samples without
  `--device`, hosting's `auto`, Studio's default device, `DevicePool.Open` without an index). Explicit indices and `provider:index`
  ids keep the provider's order.
- **Failed generations are errors** (#660): logits without a finite value end the request with `InvalidLogitsException` instead of a
  token (an empty or short answer with finish reason "stop" and HTTP 200 before). An OpenAI stream or `ServingChatClient` call cut by a
  shutdown reports an error instead of "stop".
- **Control tokens are left out of generated text** (#677): `ChatRequest` / `CompletionRequest.SkipSpecialTokens` default to true
  (`skip_special_tokens` on `/v1/chat/completions` and `/v1/completions`), as in llama-server and vLLM; the Microsoft.Extensions.AI chat
  clients and Studio do the same. Control tokens the chat template writes, the output parser's markers and those named in a stop string
  stay visible; token ids and logprobs are unchanged. To get every token's text back, send `skip_special_tokens: false` (or set the
  property to false).
- **Lost devices** throw `DeviceLostException`: on Vulkan (was `VkException`; #649), on CUDA for the results that leave the context
  unusable (was `CudaException`) and on Metal (#668). The serving engine ends running and waiting requests with it and rejects new ones;
  the HTTP API answers 503 `device_lost` (`ModelService.WarmUpAsync` throws it too, was `EngineException`, #691); `ModelHost` unloads
  such a model and loads it again on the next request.
- **Unload during a load** (#638): unloading or disposing a model that is still loading cancels the load
  (`ModelLoadCanceledException`, HTTP `model_load_canceled`) instead of waiting for it.
- **Package KV cache type** (#654): `LlmLoadOptions.KvCacheType` is honoured for `.slm` packages (it was ignored): a type other than the
  package's (f16 excepted) rebuilds the graphs at load, and the load fails with the reason when the package cannot be rebuilt.
  Packages written by an older builder revision are rebuilt at load (0.05-0.2 s); `AdapterOptions.PackageGraphs = Stored` keeps the
  stored graphs.
- **JSON response format hint** (#650): `SharplightChatClient` (Sharplight.Extensions.AI) appends the same instruction as `ModelService`
  (`OutputFormat.PromptHint`, "Respond only with valid JSON that matches this JSON schema, and no other text: …") instead of its own
  wording, so prompts with a response format differ from 0.4. The hint can be switched off per request and per server
  (`ChatRequest.ResponseFormatHint`, HTTP `response_format_hint`).
- **Invalid JSON schemas** (#664): a schema with a value of the wrong kind (`"type": 17`) is a 400 `invalid_request`, not an internal
  error.
- **Token ids outside the vocabulary** (#611): `InferenceSession.Process`, `IBatchDecoder.Step` and the embed / classify runners throw
  `ArgumentOutOfRangeException`; the HTTP API answers 400 `invalid_request` (such ids used to read past the embedding table).
- **Per-token text** (#524): serving logprobs and `--logits` / `--trace` give a token's own text with its leading space
  (`" Paris"`), not `Decode([id])`.
- **Storage** (#644): devices opened by `DeviceInventory` keep their caches in the layout registered with `AddSharplightStorage`
  (was the process-wide layout from the environment). A layout made with `StorageLayout.Create` is not moved by
  `SHARPLIGHT_COMPILATION_CACHE`.
- **Multi-node**: the segment protocol is version 4 (#494); coordinator and segment workers must run the same release.

### API (old → new)

**Sharplight.Core**

| Old (0.4) | New (0.5) | Kind |
|---|---|---|
| `LlmModel.Load(loader, options)`, `LlmModel.Load(loader, path, options)` | same, plus `CancellationToken cancellationToken = default` (#638) | binary only |
| `DevicePool.Open(catalog, providerName, int index, options)` | `int? index`; null opens the provider's preferred device (#407) | binary only |
| `MeshGeneratorCapabilities(…5 values)` and its `Deconstruct` | four more parameters with defaults: `MaxImages` (1), `DefaultSteps`, `DefaultGuidanceScale`, `DefaultResolution` (null) (#229, #458) | binary only (positional `Deconstruct` needs 9 values) |
| `DflashDraftHead.Build(source, weights, int, int, states)` | one more optional `string?` parameter | binary only |
| `ExpertReaders.CreateDefault(log)` | `CreateDefault(log, int? depth = null)` | binary only |
| `ExpertReaders.TryCreateIoUring(depth, out reason, double)` | one more optional `double` parameter | binary only |
| `LoadStage` values `Uploading` = 4, `Ready` = 5 | `DeviceCompiling` = 4 is new (#663), so `Uploading` = 5 and `Ready` = 6 | binary only; stored or transmitted numbers change (compare names, not numbers) |
| `IComputeDevice.CopiesFromExpertCache`, `PlacementPlan.StreamsPrefill`, `ExpertStore.SplitsDecode` | removed with the split decode of experts on disk (#473); disk layers decode on the CPU, prompt passes stream through `IComputeDevice.StreamsFromExpertCache` | source |

**Sharplight.Hosting**

| Old (0.4) | New (0.5) | Kind |
|---|---|---|
| `DeviceInventory(catalog, options)` | `DeviceInventory(catalog, options, StorageLayout? storage = null)` (#644; DI passes the registered layout) | binary only |
| `IModelHostManager.PlanFit(footprint, device, bool, bool)` / `ModelHostManager.PlanFit(...)` | one more parameter `FitMemoryMode? memoryMode = null` (#642) | binary only |
| `IModelHostManager` implementations | must also implement `CancelLoad(string)` (#638), `PlanFit(HostedModelOptions, CancellationToken)` and `PlanFit(HostedModelOptions, ModelSourceSet, CancellationToken)` (#641) | source, for classes that implement the interface |

**Sharplight.Import.Gguf**

| Old (0.4) | New (0.5) | Kind |
|---|---|---|
| `ImportanceMatrixFile.Save(...)`, `ToGgufName(name)`, `ToCanonical(values, out unmatched)` | one or two more optional parameters (the source architecture; `Save` also the names of fused tensors), and a new `ToCanonical(values, weightNames, ...)` overload | binary only |

**Sharplight.Shaders**

| Old (0.4) | New (0.5) | Kind |
|---|---|---|
| `SlangCompiler(KernelTranslator?)` | `SlangCompiler(KernelTranslator?, StorageLayout? storage = null)` (#644) | binary only |

## 0.3 → 0.4

0.4 finished an API consistency pass over the whole public surface (#360-#364); `CHANGELOG.md` has the reasons per change.

### Packages

No package was renamed or removed. New: `Sharplight.ImageCodecs` (image decoders; brought in by `Sharplight.Cpu` and
`Sharplight.Import.Onnx`) and the optional `Sharplight.Cuda.Blas.<rid>` (cuBLASLt for the CUDA provider, docs/cuda.md).

### Changed behavior and defaults

- **Registrations are idempotent**: a second `AddSharplightServer` adds its `configure` to the first registration instead of
  registering a second server context; the Extensions.AI adapters and `AddSharplightAudio` use `TryAdd*`.
- **Optional buffers are empty, not `null`**: `SemanticSegmentation.Logits` / `Alpha` and the explicit noise of
  `ImageGenerationOptions.InitialNoise`, `VideoGenerationOptions.InitialNoise`, `VideoEnhancementOptions.InitialNoise` /
  `EncoderNoise` and `AudioGenerationOptions.InitialNoise`. Test `.IsEmpty` instead of `!= null`.
- **Image generation**: requests to one generator are serialized per `ImageModels` registration instead of one process-wide table.
- **Multi-node**: the segment protocol is version 3; coordinator and segment workers must run the same release.

### API (old → new)

**Renamed types**

| Old (0.3) | New (0.4) |
|---|---|
| `Sharplight.Cpu.CpuExecutionProvider` | `Sharplight.Cpu.CpuProvider` |
| `Sharplight.Distributed.RemoteExecutionProvider` | `Sharplight.Distributed.RemoteProvider` |
| `Sharplight.Llm.GenerationOptions` | `Sharplight.Llm.TextGenerationOptions` (`ITextGenerator.GenerateAsync` / `GenerateStreamingAsync`, `Generator.Generate`, `DiffusionGenerator.Generate`, Extensions.AI `TextGenerationRequest.Options`) |
| `Sharplight.Llm.Embeddings.EmbeddingResult` | `TextEmbeddingResult` (`ITextEmbedder.EmbedAsync` / `EmbedTokensAsync`) |
| `Sharplight.Llm.Embeddings.RerankOptions` / `RerankResult` | `TextRerankingOptions` / `TextRerankingResult` (`ITextReranker.RerankAsync`) |
| `Sharplight.Vision.SegmentationOptions` | `ImageSegmentationOptions` (`IImageSegmenter.SegmentAsync`) |
| `Sharplight.Audio.VoiceActivityOptions` | `VoiceActivityDetectionOptions` (`IVoiceActivityDetector.DetectAsync`, `SpeechSegmentation.FromProbabilities`, `SpeechRecognitionOptions.VoiceActivity`) |
| `SeedVrImporterServiceCollectionExtensions` | `SeedVrServiceCollectionExtensions` (same `AddSeedVrImporter()`) |

**Arrays → `ReadOnlyMemory<T>`** (arrays convert implicitly without a copy, so most calls compile; read through `.Span`)

| Old (0.3) | New (0.4) |
|---|---|
| `AudioBuffer(float[] samples, …)`, `AudioBuffer.Samples` | `ReadOnlyMemory<float>` |
| `CodecCodes(…, int[] values)`, `CodecCodes.Values` | `ReadOnlyMemory<int>` |
| `DepthMap(…, float[] values)`, `DepthMap.Values` and its `Deconstruct` | `ReadOnlyMemory<float>` |
| `SemanticSegmentation(…, int[] labels, …)`, `Labels`, `Logits`, `Alpha` (`float[]?`) and its `Deconstruct` | `ReadOnlyMemory<int>` / `ReadOnlyMemory<float>` (empty when absent) |
| `IImageEmbedder.EmbedImageAsync` / `EmbedTextAsync`, `IAudioEmbedder.EmbedAudioAsync` / `EmbedTextAsync`, `IVoiceActivityDetector.ComputeProbabilitiesAsync`: `Task<float[]>` | `Task<ReadOnlyMemory<float>>` (implementations change their return type) |
| `ImageGenerationOptions.InitialNoise`, `VideoGenerationOptions.InitialNoise`, `VideoEnhancementOptions.InitialNoise` / `EncoderNoise`: `float[]?`; `AudioGenerationOptions.InitialNoise`: `ReadOnlyMemory<float>?` | `ReadOnlyMemory<float>`, empty when absent |
| `StandardOps.UnaryNames`, `BinaryNames`, `IntegerPreservingUnaryNames`, `IntegerPreservingBinaryNames`, `BitwiseBinaryNames`: `string[]` | `IReadOnlyList<string>` |

**Options shapes**

| Old (0.3) | New (0.4) |
|---|---|
| `AudioStreamOptions.SampleRate` / `Channels` / `BufferDuration` / `DeviceName`, `AudioEncodeOptions.Format` / `BitrateBitsPerSecond` settable | `init` only: set them in the object initializer or copy with `with` |
| `DocumentReaderOptions.ScoreThreshold` / `MaxTokensPerRegion` / `Padding` settable; `SkippedLabels` / `TaskByLabel` as `ISet<string>` / `IDictionary<string, string>` | `init` only; `IReadOnlySet<string>` / `IReadOnlyDictionary<string, string>` |
| `EngineOptions`, `ModelHostOptions`, `ModelServiceOptions`, `ChatModelOptions` were records (`with`, value equality) | classes with settable properties: set the properties instead of `with`; `==` compares references |
| `AdapterOptions.Dimensions` with `init` | settable |
| `GraphLowerer.MmqFormats`, `MmqLargeOnlyFormats`, `PreferWorkgroupMatrixGemm` (process-wide static setters) | per compilation: `CompileOptions.MatMulKernels` (`MatMulKernelOptions.Int8GemmFormats`, `Int8GemmLargeOnlyFormats`, `PreferWorkgroupMatrixGemm`) |
| `ImageGenerationDefaults(…9 values)` and its `Deconstruct` | two more `bool` parameters at the end |

**Registrations** (`Microsoft.Extensions.DependencyInjection`)

| Old (0.3) | New (0.4) |
|---|---|
| `AddCpuProvider()` | `AddCpuProvider(Action<CpuProviderOptions>? configure = null)` (binary only) |
| `AddOnnxImporter()` | `AddOnnxImporter(Action<OnnxImportOptions>? configure = null)` (binary only) |
| Sharplight.AspNetCore `AddSharplightImageGenerator(generator, name, …)` (serves `/v1/images/generations`) | `AddSharplightImageGeneration(...)`, on `SharplightServerServiceCollectionExtensions` (the old name clashed with the Extensions.AI `AddSharplightImageGenerator`; the extension block on `ImageApi` is gone) |
| Sharplight.AspNetCore `AddSharplightSpeechRecognizer(recognizer)`, `AddSharplightSpeechRecognizer(path, options)`, `AddSharplightSpeechSynthesizer(synthesizer)` | `string? name = null` and `Action<AudioModels>? configure = null` added (binary only) |

**Other members**

| Old (0.3) | New (0.4) | Kind |
|---|---|---|
| `LlmModel.CreateBatchDecoder(...)`, `LlmModel.EstimateFootprint(...)` | one more optional `int?` parameter | binary only |
| `MtpDraftHead.Build(...)` | two more optional `float` parameters | binary only |
| `DeviceCodeSet(…4 values)` | one more optional `int` parameter | binary only |
| `ExpertCacheStatistics(…9 values)` and its `Deconstruct` | four more `long` values | binary only (positional `Deconstruct` needs 13 values) |
| `ExpertReaders.TryCreateIoUring(depth, out reason)` | one more optional `double` parameter | binary only |
| `TaskModelLoader(path, options, domains, services, cancellationToken)` | two more optional parameters (`ModelKind?`, `bool`) | binary only |
| `FeedFormatException`, `FeedVerificationException` (Sharplight.ModelFeed) | `sealed` | source, for subclasses |

**Parameter renames** (named arguments only): the cancellation token of the public Serving / Hosting members is `cancellationToken`
(was `ct`): `InferenceEngine.Submit` / `GenerateAsync`, `GenerationHandle.ReadAllAsync` / `CompleteAsync`, `ChatRun.ReadAllAsync` /
`CompleteAsync`, `ModelService.StartChat` / `StartCompletion`, `ModelHost.AcquireAsync` / `LoadAsync` / `LoadStartupModelsAsync`,
`SharedWeightLease<T>.WaitFilled` and `IHostedModelLoader.Prepare` (with `LlmChatModelLoader`, `PlacedModelLoader`, `TaskModelLoader`).

## Before 0.2: renamed packages

These packages were renamed before 0.2 (the first stable release); there are no forwarding packages, so replace the package
reference:

| Old package (last version) | Now |
|---|---|
| `Sharplight.Defaults` | `Sharplight` |
| `Sharplight.Architectures`, `Sharplight.Package`, `Sharplight.Llm`, `Sharplight.Tokenizers`, `Sharplight.Templating` (0.1.22-alpha) | part of `Sharplight.Core` (same namespaces) |
| `Sharplight.Gguf`, `Sharplight.HuggingFace`, `Sharplight.Onnx` (0.1.22-alpha) | `Sharplight.Import.Gguf`, `Sharplight.Import.HuggingFace`, `Sharplight.Import.Onnx` (namespaces `Sharplight.Import.*`) |
| `Sharplight.Package.Import` (0.1.22-alpha) | part of `Sharplight.Core` (namespace `Sharplight.Package`) |

## How this list is kept

`dotnet pack` checks every package against the last version published on nuget.org (SDK package validation with ApiCompat;
version and package list in `api/ApiCompat.props`). A break that `api/suppressions/<PackageId>.xml` does not list fails the pack, and
with it the `Packages` workflow of every pull request. `tools/api-compat/check.py` (CI step "API breaks are documented") then fails
until each listed type or member is named on this page. Parameter renames count as breaks. The procedure for an intended break
and for a release is in [releasing.md](releasing.md#api-compatibility).
