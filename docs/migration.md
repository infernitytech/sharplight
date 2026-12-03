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

0.6 is the first published version since 0.3.3; 0.5 ("0.5" in the tables below) was never published.

### Changed behavior and defaults

- **CPU threads on Arm64 big.LITTLE processors** (#32): on Linux / Android Arm64 hosts whose cores differ in capacity (phones, some
  Arm laptops and boards), CPU devices opened without `DeviceOptions.Threads` now use one thread per performance core instead of one
  per logical processor; homogeneous hosts (Arm servers, x86, macOS) are unchanged. Set `SHARPLIGHT_CPU_THREADS` or `DeviceOptions.Threads`
  for the old count.
- **`LoadAsync`'s token cancels the load** (#647): cancelling the token of `ModelHost.LoadAsync` / `IModelHostManager.LoadAsync`
  also cancels the load when no other caller still waits for it (before, it only ended the wait and the load ran on). This applies to
  `POST /admin/models/{name}/load` too, which passes the connection's abort token. A request's own token (`AcquireAsync`) still only ends
  its wait. A load cancelled just as it finishes is discarded instead of being published with a cancelled token.
- **`Sharplight.Cpu` no longer depends on `Sharplight.ImageCodecs`** (#933): the CPU provider runs the IR `ImageDecode` op (an ONNX
  `ImageDecoder` of runtime bytes) through `Sharplight.Runtime.ImageDecodeKernel`, and `Sharplight.Import.Onnx` plugs the codecs in
  (when it emits the op and in `AddOnnxImporter()`), so a CPU-only app no longer ships the codecs and StbImageSharp. Code that used
  `Sharplight.ImageCodecs` only through `Sharplight.Cpu` references the package itself; a graph with `ImageDecode` run without the ONNX
  importer (hand-built, or saved and reloaded in a process that never imported ONNX) calls `OnnxImageDecoding.Register()` or sets
  `ImageDecodeKernel.Decoder` first, else the CPU provider rejects the op.
- **Speech log-mel features on the GPU under CUDA** (#817): `TaskLoadOptions.AudioFeatureExtraction` has a new default,
  `AudioFeatureExtraction.Auto`: speech recognizers whose first device is a CUDA GPU compute their log-mel features as a graph on it
  (`GraphLogMelSpectrogram`, same parity bounds as the host extractor, 1.3-9x faster; benchmarks §301.4); other devices keep the host
  extractor. Set `AudioFeatureExtraction.Host` (or `SHARPLIGHT_AUDIO_FEATURES=host`) for the old behavior.

- **Load options read no environment in their initializers** (#1081): `new CompileOptions().MatrixPrecision` is `Strict` and
  `new PlacementOptions { ... }.SegmentReserveBytes` null whatever `SHARPLIGHT_MATRIX_PRECISION` / `SHARPLIGHT_SEGMENT_RESERVE_MIB` say;
  `CompiledModel.Compile` applies those toggles (and `SHARPLIGHT_SPLIT_EXPERTS`) over the options instead, so loads behave as before.
  Code that compiles segments on a device directly no longer picks the toggles up.
- **The load's cancellation token is the model's lifetime token** (#1081): with `TaskLoadOptions.CancellationToken` gone, the token passed
  to `TaskModel.Load` / `LlmModel.Load` also cancels every later compilation of the model (`TaskModel.CancellationToken`), as the options'
  token did. Pass a token you cancel only to abandon the model.
- **Reduced precision gives recurrent states bf16 on task models too** (#1081): `MatrixPrecision.Reduced` (the old
  `AllowReducedPrecision = true`) defaults `RecurrentStateType` to bf16 for every load, not only `LlmLoadOptions`; set
  `RecurrentStateType = DataType.F32` for the old behaviour of task models.
- **Toggles parse one way** (#1081): `SHARPLIGHT_LOAD_TIMING`, `SHARPLIGHT_WEIGHT_WARMUP`, `SHARPLIGHT_FRAGMENTATION_CHECK`,
  `SHARPLIGHT_SPLIT_EXPERTS` and `SHARPLIGHT_NO_GRAPH_OPT` accept `1` / `true` / `on` / `yes` and `0` / `false` / `off` / `no`
  (`FeatureToggles.ReadBool`); before, the providers took only `1` for load timing and some switches ignored `on` / `off`. Load timing
  lines of a load with a `Log` go to that log instead of standard error (the providers' own lines stay on standard error).
- **Segment protocol 5** (#1081): coordinators and segment workers must both run 0.6 (reduced precision travels as `MatrixPrecision`).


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
| Hosting: `HostedModelOptions.ExpertsOnDisk`, `ExpertCacheGiB`, `ExpertReadDepth`, `ExpertPredictionLayers` (JSON `expertsOnDisk`, `expertCacheGiB`, `expertReadDepth`, `expertPredictionLayers`) | `HostedModelOptions.Experts` (`HostedExpertOptions`; JSON `"experts": { "onDisk", "cacheGiB", "readDepth", "predictionLayers", "hostReserveGiB", "reader", "cachePolicy", "splitFromLayers", "prefillOnDevices" }`) | source / binary / JSON |
| Hosting: `HostedModelDefaults.ExpertsOnDisk`, `ExpertReadDepth`, `ExpertPredictionLayers` | `HostedModelDefaults.Experts` (same JSON shape under `defaults`) | source / binary / JSON |
| Hosting: `HostedModelDefaults.ReducedPrecision` (JSON `reducedPrecision`) | `HostedModelDefaults.MatrixPrecision = MatrixPrecision.Reduced` (JSON `"matrixPrecision": "reduced"`) | source / binary / JSON |
| Hosting: `HostedModelOptions.BlockScaledFp8`, `HostedModelDefaults.BlockScaledFp8` (JSON `blockScaledFp8`) | `HostedModelOptions.DisabledFeatures` (JSON `"disabledFeatures": ["block_scaled_fp8"]`) per model, `ModelHostingOptions.DisabledFeatures` for all | source / binary / JSON |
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
`LlmModel` and `SpanScorer` are views constructed from it. The model path is `TaskLoadOptions.ModelPath` (no separate path parameter).

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `LlmModel.Load(loader, path, options, token)` | `new LlmModel(TaskModel.Load(loader, options, token))` with `options.ModelPath = path` (the view disposes the model; `new LlmModel(model, leaveOpen: true)` leaves it to the caller) | source / binary |
| `LlmModel.Load(loader, options, token)` | `new LlmModel(TaskModel.Load(loader, options, token))` | source / binary |
| `LlmModel.Load(loader, ModelSourceSet sources, options, token)` | `new LlmModel(TaskModel.Load(loader, sources, options, token))` | source / binary |
| `LlmModel.LoadHeader(loader, path, options, token)` | `new LlmModel(TaskModel.Load(loader, loader.OpenHeader(path, options.Auxiliary), options, token))` | source / binary |
| `LlmModel.FromTaskModel(model)` | `new LlmModel(model, leaveOpen: true)` (the view shares `TaskModel.Artifacts` now, also when the options set none) | source / binary |
| — | `LlmModel.Model`, `SpanScorer.Model`: the `TaskModel` behind the view | addition |
| `LlmModel.ExportCompilation(tiers)`, `TaskModel.ExportCompilation(tiers)`, `SpanScorer.ExportCompilation(tiers)` | `model.Artifacts.Export(tiers)` (`TaskModel.Artifacts`; `LlmModel.Artifacts` is the same object) | source / binary |
| `SpanScorer.Load(loader, path, SpanScorerLoadOptions)` | `new SpanScorer(TaskModel.Load(loader, options))` with `options.ModelPath = path` | source / binary |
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
| `SharplightServiceCollectionExtensions.AddSharplightModelFormats()` (importers, the built-in architectures and the video-enhancement architectures) | `AddSharplightImporters()` (importers only) + `AddSharplightArchitectures()` + `AddVideoEnhancementArchitectures()`; `AddSharplight()` calls all three | source / binary |
| `SharplightServiceCollectionExtensions.AddSharplight()` | `AddSharplight(Action<SharplightOptions>? configure = null)`: `SharplightOptions` turns `Metal`, `Vulkan`, `Audio`, `Video`, `VideoEnhancement` off (calls without arguments compile unchanged). CUDA stays the `Sharplight.Cuda` package's `AddCudaProvider()` | binary |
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

**Area 6: Audio generation and audio embeddings**

| Old (0.5) | New (0.6) | Kind |
|---|---|---|
| `AudioGenerationDefaults(Steps, GuidanceScale, SupportsLyrics, SupportsNegativePrompt, SupportsShift)` | `AudioGenerationDefaults(Steps, GuidanceScale)` | source |
| `AudioGenerationDefaults.SupportsLyrics` / `SupportsNegativePrompt` / `SupportsShift` | `AudioGenerationCapabilities.SupportsLyrics` / `SupportsNegativePrompt` / `SupportsShift` (`IAudioGenerator.Capabilities`) | source |
| (new) | `IAudioGenerator.Capabilities` (implementations must add it) | source |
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

Since 0.5 (not in a published version before): `TimeSeriesColumn.Values` (`ReadOnlyMemory<float>`), `SparseVector.Indices` / `Values`
(`ReadOnlyMemory<int>` / `ReadOnlyMemory<float>`; the constructor still takes arrays), `EncodedMedia.Embeddings` (`ReadOnlyMemory<float>`)
and `Sharplight.ImageCodecs.DecodedImage.Pixels` (`ReadOnlyMemory<byte>`) changed the same way.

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
