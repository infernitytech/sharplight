# API review for 0.6

Inventory of the public API before 0.6 (#1062), after the decision of 2026-12-02: until 1.0 the right API wins over compatibility
([releasing.md](releasing.md#breaking-changes-until-10)). Every break below still goes through `tools/api-compat/suppress.sh` and an
old → new entry in [migration.md](migration.md).

How it was made: every package under `src/` was built in Release and its public surface listed by reflection (types, members,
visibility, mutability), the same for the published 0.3.3 packages (the ApiCompat baseline), and each area was read against
[api-overview.md](api-overview.md), the call sites in `tests/`, `apps/`, `samples/`, `bench/`, `tools/` and sharplight-server. Numbers
of users ("0 users outside Core") come from greps at commit time; each follow-up re-checks them before it changes anything.

Summary of the surface (0.6 main, 2026-12-03): 40 assemblies; `Sharplight.Core` exports 762 types, Hosting ~110, ModelFeed ~120, Hub ~70,
AspNetCore 48. No `[Obsolete]` member exists (the only hits are the compiler's constructors of types with `required` members), no
mutable public field, every `...Async` method has a `CancellationToken`. The problems are elsewhere: duplicate entry points, overlapping
options, inconsistent names between task kinds, and a lot of implementation detail that is public only because a test or Studio uses it.

## Conventions the follow-ups apply

These are the target rules; a follow-up that deviates says why in its migration entry.

1. **One way in.** One public entry point per job (load a model, register a format, serve a model). Thin convenience overloads only
   where they save real code; no overloads that differ by a `CancellationToken` or by optional parameters.
2. **Options vs data.** Load / host / provider options are classes with settable properties (bindable from configuration); no
   `CancellationToken`, callback or live object (devices, clients) inside an options object that is meant to bind. Per-request options
   are immutable records whose unset (null) values take the model's defaults.
3. **Names per task kind:** `{Kind}Options`, `{Kind}Request` (more than one input), `{Kind}Result` (the whole answer), `{Kind}Update`
   (stream items), `{Kind}Defaults` (typed model defaults), `{Kind}Capabilities` (what the model accepts, `Supports*` flags only).
   Methods `...Async`, streams `...StreamingAsync`, `IProgress<T>` before the token, the token last.
4. **Immutable data:** records carry `ReadOnlyMemory<T>` / `IReadOnlyList<T>`, never `T[]` (#371 did this for the 0.3 types).
5. **Registration:** `services.AddSharplightX()` for aggregates of a package, `services.AddXxxImporter()` / `AddXxxProvider()` for one
   format / provider, `services.Add{Client}()` for one task client. One overload with `Action<TOptions>`; providers needing other
   services use `services.AddOptions<T>().Configure<TDep>(...)`.
6. **Typed options beat environment variables.** A choice a user or operator makes per deployment or model is a typed option; the
   `SHARPLIGHT_*` variable stays only as a process-wide override for measurements. Diagnostics, A/B and kernel-selection switches stay
   toggles (about 400 of the ~440 names) and are not part of the API.
7. **Visibility:** a type is public when an application or an extension package (importer, provider, architecture) needs it. Tests
   reach internals through `InternalsVisibleTo`; Studio and the CLI get no special public surface (they use the public API or move the
   code into the app).

## Areas, ranked by user impact

Each area is one follow-up issue (files kept apart so they can run in parallel). "0.6" = must land before the release branch is cut
(#977 waits for it); "1.0" = still before 1.0, but may ship in 0.7.

| # | Area | Issue | When |
|---|---|---|---|
| 1 | Model loading: one model type, one load path | #1080 | 0.6 |
| 2 | Load options: precision knobs, duplicates, typed options for load-time toggles | #1081 | 0.6 |
| 3 | Text generation requests and results (sampling, chat, completions) | #1082 | 0.6 |
| 4 | Registration (DI) names and overloads | #1083 | 0.6 |
| 5 | Task clients: speech and audio | #1084 | 0.6 |
| 6 | Task clients: vision, image / video generation, 3D, time series | #1085 | 0.6 |
| 7 | Task clients: embeddings, reranking, classification, scoring | #1086 | 0.6 |
| 8 | Hosting (Sharplight.Hosting + Core hosting) | #1087 | 0.6 |
| 9 | HTTP server, Microsoft.Extensions.AI, Distributed | #1088 | 0.6 |
| 10 | Importers | #1089 | 0.6 |
| 11 | C API (ABI 2) | #1090 | 0.6 |
| 12 | Device and provider options, native library paths, toggle API | #1091 | 0.6 |
| 13 | `ImageInput` → `RgbImage` (mechanical, after 5-7) | #1092 | 0.6 |
| 14 | Serving engine surface (batch decoders, engine options, speculators, prompt assembly) | #1093 | 1.0 |
| 15 | Package API (artifact sets, package tools, KSET) | #1094 | 1.0 |
| 16 | Hub and ModelFeed | #1095 | 1.0 |
| 17 | Core internals sweep (architectures, graph passes, Jinja, provider SPI, Shaders) | #1096 | 1.0 |

### 1. Model loading: one model type, one load path (#1080, high)

Done in #1080 (old → new in migration.md "one model type, one load path"); the path stays in `TaskLoadOptions.ModelPath`.

Today: `LlmModel.Load` (3 overloads + `LoadHeader`, no async twin), `TaskModel.Load` / `LoadAsync`, `LlmModel.FromTaskModel` as a bridge,
`SpanScorer.Load` (no token), and `ModelLoader.Open` / `OpenHeader` / `Build` (2 overloads with different parameter orders) forwarding
to `ModelImporterCatalog.Open` / `OpenSet` / `OpenHeader` / `OpenHeaderSet` and `ArchitectureCatalog.Build`. `TaskLoadOptions.ModelPath`
duplicates the `path` parameter. api-overview.md promises "one model concept, one load path".

- `TaskModel` is the one loaded-model type; text generation is a view of it (`LlmModel` constructed from a `TaskModel`, or renamed —
  see the naming decision below). `TaskModel.LoadAsync` / `Load` are the load entry points; `LlmModel.Load` overloads, `LoadHeader` and
  `FromTaskModel` go (header-only loads become a load option or `ModelLoader.OpenHeader`).
- `ModelLoader` is the one public way to open / build (`Open`, `OpenHeader`, `Build`, same parameter order); the catalogs' `Open*` /
  `Build` become internal or are renamed so the two classes don't offer the same verbs with different return types.
- `ExportCompilation` exists on `TaskModel`, `LlmModel` and `SpanScorer`: keep it on `TaskModel.Artifacts`.
- `TaskModel.Compile` (2) and `CompileComponent` (4 overloads): one method each with optional parameters and a defaulted token.
- **Naming decision (made here):** the task is "text generation" everywhere else (`ITextGenerator`, `ModelKinds.TextGeneration`). Keep the
  `Llm` names (`LlmModel`, `LlmLoadOptions`, namespace `Sharplight.Llm`) — they are what users search for and every doc uses them — but
  move the non-generation task kinds out of `Sharplight.Llm` (`Sharplight.Llm.Embeddings`, `.Classification`, `.Scoring` → area 7).
- The hosting enum `Sharplight.Llm.Serving.Hosting.HostedModelKind` (`Chat`, `Embedding`, `Reranker`, `Task`) is easily confused with
  `Sharplight.Models.ModelKinds` (area 8 renames it).

### 2. Load options (#1081, high)

`TaskLoadOptions` / `LlmLoadOptions` / `AdapterOptions` / `CompileOptions` overlap:

- Six precision knobs with undocumented precedence: `AllowReducedPrecision`, `MatrixPrecision`, `HalfPrecisionMatrices` (`bool?`, default
  false, null = "on for GPUs"), `ExactSingleRowActivations`, `BlockScaledFp8`, plus `CompileOptions.SplitHalfMatMul`. Target: one
  `MatrixPrecision` (Strict / Fast / Full, `AllowReducedPrecision` folds into Fast), a weight-storage enum instead of
  `HalfPrecisionMatrices`, and `BlockScaledFp8` / `ExactSingleRowActivations` either typed enums in one precision group or device features.
- Duplicates with `AdapterOptions`: `ContextLength` (resolved "adapter if > 0, else load options"), `LlmLoadOptions.KvCacheType` /
  `RecurrentStateType`. One home each.
- `TaskLoadOptions.CancellationToken` next to the token parameter of `Load` (and `TaskModel.CancellationToken`): one token, the
  parameter, which is also the model's lifetime token.
- `TaskLoadOptions.FeatureToggles` (and `DeviceOptions.FeatureToggles`, area 12) set process-wide state from a per-model object: a second
  model with other values throws. Remove from per-model options; hosts set toggles process-wide (`ModelHostingOptions.FeatureToggles`,
  `FeatureToggles.Set`).
- Experts on disk: five `Expert*` properties plus toggles without a typed option (`SHARPLIGHT_EXPERT_HOST_RESERVE_MIB`,
  `_EXPERT_READER`, `_EXPERT_CACHE_POLICY`, `SHARPLIGHT_SPLIT_EXPERTS` — `PlacementOptions.SplitExperts` exists but `TaskLoadOptions`
  has nothing). Group them in one `ExpertOptions` with the missing typed members.
- Load-time toggles that are deployment choices: `SHARPLIGHT_NO_GRAPH_OPT` (→ `OptimizeGraphs`), `SHARPLIGHT_WEIGHT_WARMUP`,
  `SHARPLIGHT_FRAGMENTATION_CHECK`; `SHARPLIGHT_LOAD_TIMING` (→ a typed flag writing to `Log`; today it is parsed three different ways:
  Core accepts `1|true`, `MappedWeightWarmup` also `on`, the providers only `1`).
- `ReservePerDevice` / `ReservePerSegment` naming; collection property shapes (`IList` / `ISet` / `IDictionary` with setters vs
  `IReadOnly*`): one rule.
- Public env-reading helpers `CompileOptions.MatrixPrecisionFromEnvironment()` / `MatrixPrecisionOverride()` /
  `PlacementOptions.ReservePerSegmentOverride()` were made internal by #1062; the remaining defaults that read the environment inside
  record initializers move to one internal place.

- Done by #1081: one `MatrixPrecision` (`Reduced` replaces `AllowReducedPrecision`; precedence of `ExactSingleRowActivations`, KV / recurrent
  types and `WeightStorage` documented on it; `BlockScaledFp8` → `DisabledFeatures`; `SplitHalfMatMul` stays a `CompileOptions` kernel
  choice), `WeightStorage` enum, `KvCacheType` / `RecurrentStateType` / `ContextLength` only on `TaskLoadOptions` (init-only on
  `AdapterOptions`, a load throws when `Adapter` sets them), no `CancellationToken` / `FeatureToggles` in load options, `ExpertOptions`
  (also on `SegmentWorkerOptions`, `HostedExpertOptions` in hosting), typed `LoadTiming` / `WeightWarmup` / `FragmentationCheck`,
  `DeviceReserveBytes` / `SegmentReserveBytes`, environment overrides read in `ProcessOverrides` only. Collection rule: bindable options
  classes use settable `IList` / `ISet` / `IDictionary`, records `IReadOnly*` (`AdapterOptions.Dimensions` stays read-only: replaced whole).
  Provider timing lines still go to stderr (#1105).

### 3. Text generation requests and results (#1082, high)

The same knobs under different names on `TextGenerationOptions`, `GenerationRequest`, `ChatRequest`, `CompletionRequest`:

| | max tokens | end of generation | special tokens |
|---|---|---|---|
| `TextGenerationOptions` | `MaxNewTokens` | `StopAtEog` | `SkipSpecialTokens` = false |
| `GenerationRequest` | `MaxTokens` | `StopAtEog` | `SkipSpecialTokens` = false |
| `ChatRequest` | `MaxTokens` | `IgnoreEos` (inverted) | `SkipSpecialTokens` = true |
| `CompletionRequest` | `MaxTokens` | `IgnoreEos` | |

- One name and polarity: `MaxTokens`, `StopAtEog`; one documented `SkipSpecialTokens` default.
- Two sampling types: `SamplingOptions` and `SamplingParams` (superset: frequency / presence penalty, logit bias), greedy in three forms
  (`SamplingOptions.Greedy`, `SamplingParams.GreedyDefault`, `SamplingParams.Greedy = true`, or temperature 0). One `SamplingOptions`
  record with the union and one `Greedy` factory.
- Chat controls: `EnableThinking` + `ReasoningEffort` (+ template context `enable_thinking`) → one reasoning option;
  `JsonMode` + `ResponseFormat` (`OutputFormat.JsonObject`) + `ResponseFormatHint` → `ResponseFormat` alone; `ToolChoiceMode.Function` +
  `ToolChoiceFunction` → one `ToolChoice` record with factories.
- Results: `GenerationChunk` / `ChatEvent` and `GenerationResult` / `ChatChoice` have the same shape under different names; `FinishReason`
  (5) and `ChatFinishReason` (6, adds `ToolCalls`) are parallel enums; `Error` (string) next to `Failure` (exception). One finish enum,
  one failure member, `Text` vs `Content` consistently. `GeneratedToken(Id, Text)` vs `TokenLogprob(TokenId, Token)`.
- Verbs: `InferenceEngine.GenerateAsync` streams (an `IAsyncEnumerable`) while `ITextGenerator.GenerateAsync` returns the whole result —
  rename the engine's to `GenerateStreamingAsync`; `InferenceEngine.Submit` vs `ModelService.StartChat` / `StartCompletion`: one verb.
- Shared scheduling / cache members (`Tenant`, `CachePartition`, `CacheSalt`, `Priority`, `Timeout`, `QueueTimeout` only on one of
  them, logprobs, `MinTokens`) repeated on three request types.
- Text diffusion: `DiffusionGenerator` / `DiffusionOptions` / `ChatRequest.Diffusion` read like image diffusion → `TextDiffusion*`.

Server: `EngineChatModelProvider`, `ServingChatClient` users and the gateway build these requests; AspNetCore and Extensions.AI map them.

Done in #1082 (migration.md, 0.5 → 0.6, "Text generation requests and results"): `GenerationRequestBase`, one `SamplingOptions`,
`ToolChoice`, `ChatReasoning`, `OutputFormat.WithPromptHint`, one `FinishReason`, `Failure`, `Text`, `TokenLogprob(Id, Text, ...)`,
`InferenceEngine.GenerateStreamingAsync`, `ModelService.Submit`, `TextDiffusion*`; `SkipSpecialTokens` defaults to true everywhere.

### 4. Registration (#1083, high)

- `AddSharplightModelFormats()` also registers the architectures and video enhancement and registers the PyTorch importer twice →
  `AddSharplightImporters()` + `AddSharplightArchitectures()` (renamed from `AddBuiltinArchitectures`, the only "Builtin" aggregate).
- `AddSharplightTasks()` without architectures fails at load with an unknown-architecture error; `AddPackageImporter()` silently adds
  `ModelConverter`. Make each registration self-sufficient or name the dependency in the error (#1054: name the missing importer
  registration when no importer opens a file).
- `AddWavAudio()` / `AddVideoEncoders()` (also registers the decoder catalog) → names that say what they register.
- `AddModelLoader()` is public but every `Add*` already calls it; only Extensions.AI calls it directly → internal.
- Each of the 27 typed task-client adders has an `Action<TaskLoadOptions>` and an `Action<TaskLoadOptions, IServiceProvider>` overload
  (54 methods); same for `AddSharplightChatClient` / `AddSharplightEmbeddingGenerator`. Keep one form (the options builder covers the
  service-provider case).
- Factory overloads exist for importers and providers but not adapters; `AddTaskClientFactory<TFactory>()` and
  `AddTaskClientFactory<TClient>(kind, create, canCreate)` are both generic with different meanings.
- `AddSharplight()` has no switches (no CUDA, no way to leave packages out); `AddSharplightProviders()` registers Metal, Vulkan, CPU.
- No `AddSharplightHub()` (Hub types are constructed by hand in Studio and samples), while ModelFeed has `AddModelFeed()` that does not
  register `FeedClient` (area 16 owns the Hub / feed side).
- Out of this area: AspNetCore's `AddSharplight{Kind}` methods (area 9), `AddRemoteSegments` (area 9), importer options (area 10).

### 5. Task clients: speech and audio (#1084, high)

- Voice selection has four routes: `SpeechSynthesisOptions.Voice` (string), `ReferenceAudio` + `ReferenceText`, `VoiceProfile`,
  `SpeakerVoices` (name → `VoiceProfile` only). One `SpeechVoice` value (named / recording + text / profile) for `Voice` and
  `SpeakerVoices`.
- Voice activity in `SpeechRecognitionOptions`: `UseVoiceActivityDetection`, `VoiceActivity`, `VoiceActivityDetector` (a live client in an
  immutable record), `VoiceActivityDetectorKey` (`object`) → one nullable `VoiceActivity` options member; the detector comes from DI.
- Names: `Transcription` → `SpeechRecognitionResult` (rule 3); `ISpeechConversation.ConverseAsync` streams → `...StreamingAsync` form;
  `IVoiceActivityDetector.ComputeProbabilitiesAsync`; `TranscriptionSegment.Tokens` (model token ids in a task result).
- `SpeechSynthesisOptions.NormalizeText` + `TextNormalizer` → one member with `None` / default sentinels; `TextNormalizers.Detect` is a
  language detector.
- `ISpeechLanguageList` (one-property interface via `GetService`) → `ISpeechRecognizer.SupportedLanguages`.
- Audio files: `WavFile`, `WavAudioDecoder` / `Encoder`, `NativeAudioDecoder` / `Encoder`, `IAudioDecoder` / `IAudioEncoder` (all sync,
  the video side is async and stream-based); `WavSampleFormat` vs `AudioEncodingFormat` (no `WavPcm32`). Neural codecs (`IAudioCodec`) and
  file codecs (`IAudioEncoder`) share the verbs: rename the file ones (`IAudioFileEncoder` / `Decoder`).
- `AudioBuffer.ToModelInput` duplicates `ConvertTo`; `AudioResampler.Resample` duplicates `AudioBuffer.Resample`.
- Options `static Default` (= `new()`) on the speech / audio options: remove (one letter from the real `Defaults`); real presets get names.
- `IAudioGenerator.GenerateLatentsAsync`, `IMusicGenerator.GenerateCodesAsync` and the `*Noise` members of the options are parity-test
  hooks → a separate interface via `GetService` or internal.
- `AudioEncodeOptions.BitrateBitsPerSecond` vs video's `BitrateKilobitsPerSecond`; `AudioLabelScore` = `ImageLabelScore`.
- `SpeakableText` / `SpeakableSentences` (chat-to-speech helpers used by AspNetCore and Studio) — keep or move with area 9.

Done in #1084 (migration.md "Speech and audio task clients"). Deviations: the language list became
`ISpeechSynthesizer.SupportedLanguages` (the interface was implemented by synthesizers); `TranscriptionSegment.Tokens` is internal (the
recognizers use it); `WavFile` and the WAV / native codec classes are internal, files go through `IAudioFileDecoder` / `IAudioFileEncoder`
from DI (`AddWavAudioCodecs`, `AddSharplightAudio`); `SpeakableText` / `SpeakableSentences` stay public (AspNetCore's chat audio output).

### 6. Task clients: vision, generation, 3D, time series (#1085, high)

Done in #1085 (old → new in migration.md "Vision, image / video / audio generation, 3D and time-series task clients"). Decisions: the refiner
is a composition (`generator.WithRefiner(refiner)`), the video update's preview is a `VideoClip`, `PngCodec` only encodes and
`Sharplight.ImageCodecs.ImageCodec` is the one decoder (returns `ImageInput`), the time-series helpers are `ForecastSeriesAsync` /
`ForecastSeriesBatchAsync`, `ITimeSeriesForecaster.PredictionLength` is `DefaultHorizon`.

- Results named as nouns (`ImageClassification`, `ObjectDetection`, `TextRecognition`, `ImageSegmentation`, `SemanticSegmentation`,
  `PanopticSegmentation`) next to `{Kind}Options` → `{Kind}Result`; `IMeshGenerator` returns a bare `Mesh3D` (no seed) and the embedders a
  bare vector → result records.
- Defaults vs capabilities mixed: `ImageGenerationDefaults` / `VideoGenerationDefaults` / `AudioGenerationDefaults` carry `Supports*` /
  `RequiresImage` / `ControlNet` flags, `MeshGeneratorCapabilities` carries `Default*` values → split per rule 3. `Accepts*` / `Has*` →
  `Supports*`.
- Control images: `ImageGenerationRequest.ControlImage` + `Controls` ("exclusive"), and `ImageGenerationOptions.ControlScale` /
  `ControlStart` / `ControlEnd` / `ControlMode` duplicating `ControlCondition` → `Controls` only. `Scheduler` (string) vs `Sampler`
  everywhere else; `Refiner` (a client instance inside an options record).
- `VideoGenerationDefaults` kept a 0.3 constructor and `Deconstruct` shape: removed by #1062.
- `MeshGenerationRequest`: `Image` / `Images` / `Views`, `ForegroundAlpha` / `ForegroundAlphas` / `ViewAlpha(int)`, `Sides` parallel to
  `Images` → one list of views (image, alpha, side). `MeshFiles` has `To*` and `Write*`. `MeshGenerationOptions` mixes diffusion,
  grid and reconstruction settings.
- Segmenters: `IImageSegmenter` (prompted, SAM) vs `ISemanticSegmenter` vs `IUniversalSegmenter.SegmentInstancesAsync` (= object
  detection with masks) → `IPromptableSegmenter`, drop the duplicate.
- Time series: `ForecastAsync(history)` and `ForecastAsync(request)` return different types, plus `ForecastBatchAsync` → one request-based
  method; `TimeSeriesForecastOptions.Seed` is `int?` (all others `long?`); `PredictionLength`.
- `VideoGenerationResult` / `VideoEnhancementResult` (frames + fps + `ToClip()`), `Vision.VideoInput` and `VideoClip`: one frames type.
- Update types: `ImageGenerationUpdate.Preview`, `VideoGenerationUpdate.Preview` + `Frames`, `AudioGenerationUpdate.Audio`; `PreviewInterval`
  (`int`, 0 = off) only on image / video.
- Records with arrays: `CameraParameters`, `ReconstructedView`, `MeshGenerationRequest.ForegroundAlpha`, `VideoFrame.Data`,
  `SegmentMask.Pixels`.
- Options with plain values where the model has a default (`ImageUpscalingOptions.TileSize`, `ObjectDetectionOptions.ScoreThreshold`,
  `MaxDetections`, `Strength`, ...): nullable = model default (rule 2).
- `TextRecognitionOptions.Task` / `ITextRecognizer.Tasks` collide with `System.Threading.Tasks.Task` → `Mode` / `Modes`.
- Video package: `VideoDecoderCatalog.TryGet` vs `VideoEncoderCatalog.TryFind`, throwing `FindForPath`; the concrete FFmpeg / GIF / APNG
  encoders are public. `ImageCodec` (`DecodedImage`) vs `PngCodec` (`ImageInput`): two decoders, two pixel containers.
- Vision-language plumbing (`IMultimodalArchitecture`, `MultimodalContext`, `VisionPreprocessor`, `PreprocessedImage`, `VisionParameters`)
  is public for importers and tests → internal with `InternalsVisibleTo` (importers have it already).

### 7. Task clients: embeddings, reranking, classification, scoring (#1086, medium-high)

Done in #1086 (old → new in migration.md "Embeddings, reranking, classification, span scoring"). Decisions: namespaces
`Sharplight.Embeddings` (embedding and reranking kinds), `Sharplight.Classification`, `Sharplight.Scoring`; item lists named after their items
(`Embeddings`, `Predictions`, `Entities`, `Scores`), `TokenCount` on a per-input result and `TokenCounts` + `TotalTokens` on a batch result
(classifiers keep returning one result per text); `TextEntity` replaces both entity records; named prompts only (`Prompt`), literal text goes
in the input; query vs document is `EmbeddingInputType? InputType` on all three embedder options; the embedders expose `Tokenizer`;
`SparseVector` copies spans; `ISpanScorer` is a task client (kind `span-scoring`, `AddSpanScorer`, hosted as a `TaskModel` model; served on
`POST /v1/score/spans` since #1115), its graph bounds (64 questions, 512 options) are fixed instead of `SpanScorerLoadOptions`; the tokenized prompt types are internal and
`SpanQuestionKind` is `QuestionKind`; the encoder load defaults come from `TaskLoadOptions.ForKind(kind)`, which the registrations, the
hosting loader and Studio use.

- Namespaces: `Sharplight.Llm.Embeddings` / `.Classification` / `.Scoring` hold task kinds that are not text generation → their own
  namespaces next to the other kinds.
- Results: `TextEmbeddingResult`, `TextRerankingResult`, ... vs `TextClassification`, `TokenClassification`, `EntityExtraction` (rule 3);
  item members `Vectors` / `Embeddings` / `Predictions` / `Entities` / `Scores`; `TokenCount` vs `TokenCounts`; `TokenEntity` and
  `ExtractedEntity` are the same record.
- `TextEmbeddingOptions.Prompt` (a named prompt) and `Prefix` (literal text instead of a named prompt).
- Sync `Tokenize` / `TokenText` on async clients; `IMultiVectorEmbedder.Tokenize(text, bool query, ...)`; query vs document is
  `SparseEmbeddingOptions.Query` (bool) on one client and `EmbedQueriesAsync` / `EmbedDocumentsAsync` on the other.
- `SpanScorer` is not an `ITaskClient` (no async, no token, no metadata); `SpanScorerLoadOptions` / `PackedModelLoadOptions` have no users;
  `Span*` names collide with `System.Span`.
- `TextEmbeddingLoadDefaults` (static `Apply(TaskLoadOptions)`) → defaults applied by the registration / loader.

### 8. Hosting (#1087, high for custom hosts; touches sharplight-server)

Done in #1087 (old → new in migration.md "Hosting"): `SharplightHostingOptions`, one tuning shape `HostedModelTuning` for a model and the
defaults, `TimeSpan` spans and byte sizes, `Lazy` only, `HostedModelKind`, `AddSharplightHosting(IConfiguration)`, `IPreparedModel.Load` with a
defaulted token; `IChatModel` is the public chat model (`ChatModelInstance` internal). The positional `Fit` records stay for after 0.6.

- `ModelHostingOptions` (Hosting) vs `ModelHostOptions` (Core) differ by one letter and map fields (`Reserve` → `ReserveBytes`,
  `IdleTimeoutSeconds` → `IdleTimeout`).
- Four settings types for one model: `HostedModelOptions` (per model), `HostedModelDefaults` (~14 keys that cannot be set per model, and
  per-model keys that cannot be defaults), `HostedModelSettings` (resolved), Core `ChatModelOptions`. One shared tuning shape for model
  and defaults (JSON keys unchanged).
- Units: `IdleTimeoutSeconds` / `RestartExitDelaySeconds` (`double`) vs `TimeSpan` elsewhere; `ExpertCacheGiB` (`double`, GiB) vs bytes /
  `"4G"` sizes everywhere else.
- `Lazy` vs `LoadStartupModels` (two switches for one behavior); Core `ModelRegistration.LoadAtStartup` vs Hosting `Lazy` (opposite
  polarity); `HostedModelSettings.ConversationSlots` (= `Slots` for any task model).
- `HostedModelOptions.Kind` (`HostedModelKind.Chat` / `Embedding` / `Reranker` / `Task`) + `Task` (the task kind string): rename the enum
  (`HostedModelKind`) and its `Task` member at least; one kind string is the long-term form.
- `ModelHostingJson.CopyTo` is public, replaces `Models` and misses `FitMemory` (bug: `"fitMemory"` in a hosting file is ignored);
  `AddSharplightHosting(string configurationFile)` reads the file at registration → `IConfiguration` binding as the file route.
- `IModelHostManager` has one implementation and exposes the concrete `ModelHost`; `ModelHostManager` public. `PlanFit` overloads (one with
  four loose parameters next to `FitSettings`); `FitSettings` vs `HostedModelSettings` naming; `RemoveAsync` vs `UnregisterAsync`.
- Core hosting: `IPreparedModel.Load(limit)` + `Load(limit, token)` → one method with a defaulted token (server test fakes implement
  it); `ModelHost.RestartRequired` + `RestartRequiredLosses`; `DrainAsync` returns `Task` on the host, `Task<bool>` elsewhere;
  `ChatModelInstance` / `IChatModel` / `LoadedModel` re-declare the same members; `LlmLoadOptions.Sequences` vs `ChatModelOptions.Slots`;
  static helpers on `ChatModelOptions`; `SweepIdle`, `Describe()`.
- Public implementation types without outside users: `PlacedModelLoader`, `ChatModelLoaderFactory`, `TaskModelLoaderFactory`.

Server files named by the review: `Modules.Inference/InferenceModule.cs`, `Hosting/NodeDevices.cs`, `Hosting/NodeModelHosting.cs`,
`Hosting/KvPoolPlanner.cs`, `Hosting/MultiNodePlacementPolicy.cs`, the inference test fakes, `docs/inference.md`.

### 9. HTTP server, Microsoft.Extensions.AI, Distributed (#1088, medium; touches sharplight-server)

Done in #1088 (migration.md "HTTP server, Microsoft.Extensions.AI, Distributed"). Decisions: `AddSharplightServer(ModelHost, ...)` stays (an
application-owned host, as in Studio; a single `ModelService` is adopted into one); the endpoint switches are plain `bool`s on
`SharplightEndpointOptions` only (`Media` dropped, `Metrics` split from `Operations`); the option classes are `{Kind}ApiOptions` and keep their
own `MaxRequestBodyBytes` (the defaults differ: 64 MB audio, 1 MB images); `ISharplightUsageObserver` → `IUsageObserver`; both chat-client
options are classes with `ModelId`, `DefaultMaxOutputTokens`, `DefaultSampling`, `DefaultReasoning`, `ResponseFormatHint`; the Extensions.AI
backend pair is `TextGenerationBackendRequest` / `TextGenerationBackendResult`; `ISegmentTransport` stays public with internal members.

- `AddSharplightServer` has three overloads (`ModelService`, `ModelHost`, container host); the `ModelService` one is the single-model
  compatibility path → remove (a single model is adopted into a `ModelHost`).
- 13 instance registrations `AddSharplightEmbeddings`, `...Reranker`, `...ImageGeneration`, `...SpeechRecognizer` (two overloads, one
  keyed), ... next to `ServeHostModels`: name them after the client interface (`AddSharplightTextEmbedder`, ...), drop the keyed overload.
  Their option classes are `AudioModels`, `ImageModels`, `RetrievalModels`, ... holding registries as public `Dictionary`s and repeating
  `MaxRequestBodyBytes`.
- `AudioApi.MapSharplightAudio`, `ImageApi.MapSharplightImages`, ... are public duplicates of `MapSharplightServer` flags (tests only).
- API switches on both `SharplightServerOptions` and `SharplightEndpointOptions` (`Admin` is `bool` on both, `OpenAi` / `Anthropic`
  `bool?` with fallback, `Metrics` vs `Operations`) → endpoint switches in one place.
- `StaticApiKeyValidator`, `DefaultModelEndpointResolver` public without outside users; prefix inconsistency (`ISharplightUsageObserver`
  vs `IApiKeyValidator`, `IRequestAdmission`).
- Extensions.AI: `ServingChatClient` + `ServingChatClientOptions` (init record: `DefaultMaxTokens`, `DefaultSampling` = `SamplingParams`,
  `ModelId`) vs `SharplightChatClient` + `SharplightChatClientOptions` (class: `DefaultMaxOutputTokens`, `Sampling` = `SamplingOptions`,
  `ModelName`) and `SharplightChatClient.Load`; `Sharplight.Extensions.AI.TextGenerationResult` (mutable out-parameter class) collides with
  `Sharplight.Llm.TextGenerationResult`; tool-call markers on the client options and on the parsers; concrete parsers public.
- Distributed: `AddRemoteSegments` → `AddSharplightRemoteSegments`; `SegmentWorkerOptions.Listen` / `Advertise` strings next to
  `SegmentEndpoint`; frame-level protocol types (`Frame`, `FrameKind`, connection interfaces) public — check what the server's
  `ClusterSegmentTransport` needs first.

### 10. Importers (#1089, medium)

- Three entry styles: static `Open` only (15 importers), instance `Open` only (6), both (HuggingFace, Onnx, Demucs, Gliner, ...). Outside
  `src/` only `GgufImporter`, `HuggingFaceImporter`, `OnnxImporter` statics are used (tests, samples). Keep those three statics, make the
  rest internal; the ~13 importer classes only DI constructs become internal.
- Studio's `ModelInspector` news up `SeedVrImporter`, `Hunyuan3DImporter`, `GlinerImporter`, `PocketTtsImporter`, `MoshiImporter`,
  `DemucsImporter`, `TripoSrImporter` to call `CanOpen` — the only reason they are public. Format support helpers (`GgufHeaderProbe`,
  `GgufSupport`, `HfSupport`, `GgufModelShape`, `OnnxOpsetScanner`, ...) exist for Studio's compatibility checker and disagree in shape.
  Target: one importer-owned inspection API (`IModelImporter.Inspect` → `ModelInspection`) in Core.
- Format ids: `IModelImporter.Format` (`"hf"`, `"whisper.cpp"`, ...), `CatalogFormats` (`"safetensors"`, `"whisper-cpp"`) and Hub's
  `ModelFormat` enum: one vocabulary.
- Pickle options configured twice (`HuggingFaceImportOptions.PyTorch` and `AddPyTorchImporter(o => ...)`); a `PostConfigure` overwrites
  the user's value, and seven importers build private `TorchCheckpointOptions`, so DI limits never reach them. `TorchCheckpointOptions.Default`
  is a shared mutable instance. `AddPyTorchImporter` really registers the super-resolution and TripoSR importers.
- GGUF: `GgufFile`, `GgufModelFiles`, `GgufImporter` all open files; `GgufTensorEntry` vs `GgufTensorInfo`.
- `TorchCheckpointFile.BasePointer` (public `byte*`), `TorchTensorEntry` with arrays; `ImportanceMatrixFile.ToCanonical(..., ref unmapped)`.
- `OnnxImageDecoding.Register()` + `ImageDecodeKernel.Decoder { get; set; }` is a process-wide static registration (api-overview.md says
  there is none) → a decoder service passed through the container.
- `UltralyticsAdapter` (DI only) was made internal by #1062. `OnnxImporter.NodeParameters` stays public for now (Import.CosyVoice uses it); #1089 decides whether it becomes internal with an `InternalsVisibleTo`.

Done in #1089 (migration.md "Importers", format ids under "Changed behavior and defaults"). Decisions: `IModelImporter.Inspect(ModelInspectionSource)`
→ `ModelInspection` in Core, with three sources (a path, the first bytes of files read before a download, an architecture name alone) so
Studio's Hub probes use it too; Studio asks the catalog of `AddSharplightImporters()` (`Services/Compatibility/ModelInspections.cs`). Format ids:
`ModelFormats` in Core (the HF importer is `safetensors`), Hub's `ModelFormat` enum stays as the store's typed view (`ModelFormat.FromId` / `.Id`);
packages' build records with old ids are read through `ModelFormats.Normalize`. `OnnxOpsetScanner` stays public as the reduced surface for
probing an ONNX file by ranges (it seeks over the graph, which a prefix cannot do). `OnnxGraphAdapter` keeps its static `Build`; `OnnxOutputLayout`
stays public (documented for dynamic shapes). IVT: bench/ModelSweep and samples/Sharplight.GgufDump (`sharplight-ggufdump`) reach the GGUF readers.
The Diffusers importer reads its pickles with the container's `TorchCheckpointOptions` too (#1122).

### 11. C API (#1090, medium; ABI 2)

Done in #1090 (migration.md "C API (ABI 2)"). Decisions: `engine_prepare` → `engine_precompile` (the .NET name), `model_warm_up` stays
(`ModelService.WarmUpAsync`); queries are `get_` (`engine_get_devices`, `engine_get_restart_required`; `model_info` would clash with the
struct's name in C); one translate flag (`SHARPLIGHT_TRANSCRIBE_TRANSLATE`) for both transcription kinds; `drain_ms` stays a parameter; CUDA
text removed (the C API keeps Metal, Vulkan, CPU; adding CUDA is #1120); the environment-only settings are engine option fields
applied as process-wide feature toggles (`SHARPLIGHT_VULKAN_LIBRARY` is now read through `FeatureToggles`), to be moved onto area 12's typed
options when they land.

Breaks are allowed until 1.0, so do them once with `SHARPLIGHT_ABI_VERSION` 2 in 0.6:

- Names: `sharplight_transcription_live_*` functions vs the `sharplight_live_transcription` type; `model_warm_up` vs `engine_prepare`;
  `model_get_info` vs `engine_devices` (`get_` on some); translate flags in two families (`SHARPLIGHT_TRANSCRIBE_TRANSLATE`,
  `SHARPLIGHT_LIVE_TRANSLATE`).
- Struct layout: `sharplight_model_options` ends with `reserved` then `task` ("since 0.6"), `sharplight_chat_request` has `reserved` in
  the middle, `cpu_offload` is an `int32_t` boolean while other flags are bitmasks, `SHARPLIGHT_LOG_DEFAULT` aliases INFO.
- The C API registers only Metal, Vulkan and CPU, yet header and docs talk about `cuda:0` and CUDA sticky errors: add CUDA or drop the text.
- Environment-only settings a C host cannot pass: Vulkan library path, visible devices, memory limits, feature toggles → engine option
  fields (area 12 adds the managed options).

### 12. Device and provider options (#1091, medium)

- `DeviceOptions.Settings` (string dictionary: `threads`, `subgroup_size`, `max_shared_memory`, `submission_budget_ms`,
  `concurrent_workgroups`) next to typed `Threads` → typed properties only.
- `DisabledFeatures` has five shapes (`ISet` get-only / get-set, `IReadOnlySet`, `IReadOnlyCollection`); `DeviceFeatures.DisabledByEnvironment` public.
- Native library locations only as environment variables, read directly (not through `FeatureToggles`): `SHARPLIGHT_VULKAN_LIBRARY`,
  `SHARPLIGHT_CUDA_RUNTIME_DIR`, `SHARPLIGHT_CUDA_BLAS_DIR`, `SHARPLIGHT_FFMPEG_DIR`, `SHARPLIGHT_AUDIO_LIBRARY` → `VulkanProviderOptions.LibraryPath`,
  `CudaProviderOptions.RuntimeDirectory` / `BlasDirectory`, `SharplightVideoOptions.FfmpegDirectory`, `NativeAudioDeviceOptions.LibraryPath`
  (static loaders: set before first use, throw after). `SHARPLIGHT_VK_DEVICES` → `VulkanProviderOptions.VisibleDevices`.
- `SHARPLIGHT_COMPILATION_CACHE` is read directly too and is a fourth way to place the kernel cache (`DeviceOptions.KernelCacheDirectory`,
  `DeviceOptions.Storage`, `ArtifactStore.DirectoryFor`) → `StorageLayout` + `UseCompilationCache`.
- Provider shapes: `CpuProvider` has two constructors, the others `ctor(options = null)`; `ProviderName` const on three of four; provider-
  specific compile methods public on the concrete classes instead of through their Core interfaces; `CpuProviderOptions.Threads` vs
  `DeviceOptions.Threads`; `IncludeIntegrated` (CUDA) vs `UnifiedMemoryOnly` (Metal) vs nothing (Vulkan).
- `FeatureToggles`: `Read` / `Peek` / `Prefix` / `Normalize` are engine-internal (`Read` records the value) → internal; add shared
  `ReadBool` / `ReadInt` so `0|false|off` / `1|true|on` parse the same everywhere (today they don't, e.g. `SHARPLIGHT_FP8_BLOCK_SCALED`:
  empty = unset in Core, set in Shaders; `SHARPLIGHT_SSD_SEGMENTS` throws on `off`).

### 13. `ImageInput` → `RgbImage` (#1092, high, mechanical)

`ImageInput` is also the type of results (`IImageUpscaler`, `ImageGenerationResult.Images`, `VideoClip.Frames`, `VideoFrame.ToImage()`).
Done in #1092 (migration.md "`ImageInput` → `RgbImage`"): one mechanical rename; `PlanarImage`'s converters became `RgbImage.FromPlanar` /
`ToPlanar`. ~190 files.

### 14. Serving engine surface (#1093, medium)

Done in #1093 (old → new in migration.md "Serving engine surface"): `LlmModel.CreateEngine(ChatModelOptions)` is the one way to build an
engine; decoders, engine constructors, speculators, prompt assembly, `Generator` / `InferenceSession` and the single-consumer chat helpers are
internal; the ten tuning members of `EngineOptions` are internal (process-wide toggles where they had one); `ModelService(engine, options)`.
Deviation: `ChatModelOptions.NgramDraftTokens` instead of a `SpeculationMode` (hosting, CLI and Studio already configure two draft counts with
the draft-head-else-n-gram fallback). `Sampler` stays public (`Sharplight.Import.Diffusers` uses it).

- `IBatchDecoder` (~45 KV-block members), `MultiSequenceDecoder`, `SessionBatchDecoder` are public with users only in tests and bench tools;
  `LlmModel.CreateBatchDecoder` has 9 parameters and `new InferenceEngine(decoder, ...)` is the documented way to serve. Target:
  `LlmModel.CreateEngine(EngineOptions)` (or the engine built by `ChatModelOptions`) with the decoders internal (IVT for the bench tools).
- `Generator` + `InferenceSession` (raw `float[]` logits) as a second public generation path next to `ITextGenerator`: keep only if the
  single-sequence low-level API is a product; otherwise internal and docs section "2. Generate" moves to `ITextGenerator`.
- `EngineOptions`: ~10 of 25 members are tuning / A-B switches (`PricedPromptChunks`, `PricedStepShapes`, `StepShapeBuckets`,
  `TileAwarePrompts`, `SmallChunkRowsPerSequence`, `PrepareDecodeSteps`, `BatchTokensGranule`, `FairShareHalfLife`, `StepFloor`, ...) →
  toggles or an internal tuning object.
- Prompt assembly (`SequenceInput`, `PromptLayout`, `PromptMedia`, `PromptContentKey`, `EncodedMedia`, `IMediaEncoder`, and the matching
  `GenerationRequest.Prompt*` members) and speculators (`MtpSpeculator`, `BlockDraftSpeculator`, `SpeculationRequest`) → internal; a
  `SpeculationMode` on `ChatModelOptions` instead of `Func<LlmModel, ISpeculator>`.
- `ModelService` has two constructors and takes the chat template both as a parameter and in `ModelServiceOptions`.
- Chat-format helpers public for one consumer each (`Gemma4Values`, `JsonClr`, `ChatOutputParser`).
- Done by #1062: `DiffusionBatchDecoder`, `EngineMetrics` / `InferenceEngine.Metrics`, unused `LlmModel` constants and estimators.

### 15. Package API (#1094, medium)

- One concept, three names: artifact set / compilation cache / code set (`ModelPackage.ReadArtifactSets` returns `CompilationCache`,
  `CodeSet.ToArtifactSet()` returns `CompilationCache`, `ICompilationCacheStore`, `ArtifactStore`) → `ArtifactSet` everywhere.
- Package operations: `ModelConverter` is a service, `PackageOptimizer` / `PackageQuantizer` / `PackageRebuilder` / `PackagePrecompiler`
  static classes, `ModelPackage.Strip` / `Compact` static; long synchronous operations without `CancellationToken`, reporting through
  `Action<string> Log`; `PackagePrecompiler.PrecompileAsync` has four overloads; results `*Result` vs `PackagePrecompileReport`.
- `ModelPackageReader.Open` only inspects (`PackageInfo` with raw layout offsets) → `PackageInspector` / `ModelPackage.Inspect`.
  Done: `ModelPackage.Inspect` (#1094); the raw layout (section table, header, section / weight / attachment / entry offsets,
  `ModelPackage.SectionKinds`) is internal, Studio and `sharplight-convert info` read the section table themselves (#1131).
- Version 1 kernel sets (KSET): `ArtifactDescriptorKeys.LegacyKernelSetKind`, `ArtifactSetInfo.IsLegacy`, `ArtifactTiers.Mixed`,
  `PackageSectionKind.KernelSet`, `IComputeDevice.CompilationTarget` exist only to read old recompilable kernels → skip KSET sections
  as unknown, drop on rewrite (weights, graphs and metadata of old packages stay readable; model-format.md's promise is updated).

### 16. Hub and ModelFeed (#1095, low-medium; ModelFeed touches sharplight-server)

- `ModelStore` legacy store candidates (`LegacyDirectoryName` `models`, `LegacyApplicationDirectoryName` `data`) from early alpha layouts →
  remove; keep the "move the store" feature (system store candidate, `ModelStoreTransfer`).
- `Action<string> log` parameters (`FileDownloader.DownloadAsync`, `PullOptions.Log`, `ModelStoreTransfer.Transfer`, `FeedMirror`,
  `FeedVerifier`) → `ILogger`.
- `ModelManifest.Directory` settable on an init record; `ModelPuller.PullAsync` vs `InstallAsync`; Hub JSON records with 17 positional
  parameters; store settings (`ModelStoreSettings`, `ModelStoreResolution`, ...) are app configuration in the Hub package.
- ModelFeed: publishing and signing (`FeedPublisher`, `FeedMirror`, `FeedVerifier`, `FeedSigningKey`) live in the client library and
  `AddModelFeed()` registers the publisher in every app; `FeedJsonContext` exposes ~80 `JsonTypeInfo` properties; no `FeedClient`
  registration; transport classes public next to `FeedTransports.Create`; `FeedClient.Transport` / `StateKey`.
- Done by #1062: `ModelStore.Resolve(string)` / `ResolveRoot(string)`, `FeedDigest`, `FeedClient.VerifyManifest`.

Done in #1095 (migration.md "Sharplight.Hub" and "Sharplight.ModelFeed: publishing in its own package"). Publishing and signing moved
to a new package `Sharplight.ModelFeed.Publishing` (same namespaces; `FeedPublisher`, `FeedMirror`, `FeedVerifier`, `PackageFileHasher`,
`FeedSigningKey`), which the server's tests and `tools/model-feed` reference; `DetachedSignature`, `FeedTrust`, `FeedKeyFile`, `JwsHeader`
became internal. `FeedJsonContext` is internal behind `FeedJson.Read<T>` / `Write<T>` (the server reads and writes `PackageManifest` and
`FeedPackageSummary` that way). `FeedClient.Transport` / `StateKey` are internal; callers keep the transport they create
(`FeedTransports.Create`, whose `HttpClient` is optional for folders). `IFeedTransport` and `PackageDownloader` stay public (Studio's
caching transports, mirrors). Deviations: the store settings stay in Sharplight.Hub (they configure `ModelStore`; Core does not use
them); the portable store candidate (`<portable root>/models`) stays with the system one; `ModelManifest.Directory` is `init` (not
internal: Studio builds manifests in initializers); Studio's `HubService` keeps building its Hub objects per call (token and store root
change with the settings) instead of `AddSharplightHub`, which the Hub sample uses.

### 17. Core internals sweep (#1096, low user impact, large surface)

Mechanical `internal` (with `InternalsVisibleTo` where needed), ~1,500 public members less:

- All ~86 public types of `Sharplight.Architectures` (adapters, companion adapters, draft heads; only `AddBuiltinArchitectures` constructs
  them; some like `KokoroAdapter` are already internal). Extension points stay in `Sharplight.Models` (`IModelAdapter`,
  `ICompositeModelAdapter`, `IMultimodalArchitecture`); architecture ids used by importers become constants.
- Graph optimization passes (`ConstantFolding`, `CommonSubexpressionElimination`, ..., `IGraphPass`, `GraphOptimizer.CreateDefaultPasses`),
  `MultiSequence`, `SamplingHead`, `RecurrentRollback`, `RecurrentSnapshots`.
- Jinja internals (`JinjaEnvironment`, `JinjaTemplate`, `JinjaValue`, `CallArgs`, `FilterFunction`, `TestFunction`, the `environment`
  parameter of `ChatTemplate`); `ChatTemplate`, `ChatMessage`, `ChatContentPart`, `ChatToolCall`, `ToolDefinition` stay.
- Provider SPI helpers (`SharedArena<T>`, `SharedWeights`, `WeightBufferKey`, `DeviceCodeStorage`, `StoredArtifactSet`, `SegmentIoPlan`,
  `LoadProgressCounter`, ...): **decision** — third-party execution providers are not a 0.x goal, so these become internal with
  `InternalsVisibleTo` for the provider assemblies (Metal needs adding); the provider interfaces (`IExecutionProvider`, `IComputeDevice`,
  `ICompiledSegment`) stay public because applications open devices through them.
- `Sharplight.Shaders`: kernel compiler and the whole `Lowering` namespace public, used only by the GPU providers (IVT already) → internal
  except `KernelCompilerUnavailableException`; `VulkanSegment` / `MetalSegment` / `CudaSegment` public for profiling in the CLI → a
  provider-neutral profiling interface in Core, segments internal; `CudaException` (raw driver status).
- Model helpers for importers (`LatentAttentionWeights`, `AdapterTokenTable`, `CodebookWeight`, `RopeScaling`, `IStoredBlockEncoding`),
  DSP / graph builders (`OverlapAdd`, `Window`, mel filter banks, `PositionGridResampling`), storage test seams (`StorageEnvironment`
  delegates, `StorageSelection`, `StoragePointer`, `StorageWriteProbe`), `ExpertReadTuning`, `ActivationRangeProbe`.
- `CanonicalKeys.ClassifierLabels` (`"classifier.labels"`) vs `WellKnown.ClassifierLabels` (`"classifier_labels"`): two different keys
  with the same member name.

Done in #1096 (migration.md "Core internals sweep"). Decisions: the architecture types are internal and `AddBuiltinArchitectures` stays
the entry point; no architecture-id constants type was needed (the importers outside Core's IVT use their own literals and name the
adapters only in doc comments). `GraphOptimizer` keeps `Default`, `Id`, `Optimize`, `IsOptimized` and `PrepareForLoad`. `ChatTemplate` has one
public constructor `(source, bosToken, eosToken)`. Profiling goes through `IProfiledSegment` (Core, `Sharplight.Runtime`: `Profile`,
`LastGpuMs`, `ProfileData`, `ResetProfile`, `ProfileReport`, `Stats`, `Schedule`), so the three provider segments are internal; CUDA
segment failures reach callers as `DeviceExecutionException` with the internal `CudaException` inside. `StorageEnvironment.GetVariable` /
`CanWrite` keep public getters (Studio reads them) with internal `init`. `CompileOptions.SharedWeights` / `SegmentIo`,
`LlmModel.SharedWeights`, `TaskModel.SharedWeights`, `IWeightSource.TryGetEncodedFileRange` and `WeightInfo.Codebook` became internal with the
types they expose. `WellKnown.ClassifierLabels` → `ClassifierLabelCount` (the key string is unchanged). Studio parses LoRA roles itself
(`LoraRoles`) instead of `WeightPatches`. IVT added: Core → Import.PyTorch, the speech importers Chatterbox / CosyVoice / F5Tts / Xtts (mel
filter banks), ConvBench / VideoEnhancementBench and the test suites that needed it; Shaders → Native, `sharplight-convert`, Cuda.Tests,
Families.Tests (Metal already had Core's IVT). Left public on purpose: `StoredArtifactSet`, `DeviceCodeStorage` and `OfflineCodeSets` appear
in `IArtifactSetStore` / `IExecutionProvider.StoreDeviceCodeAsync` / `IOfflineDeviceCodeCompiler`, which Hosting's `ModelPrecompilation` calls
(#1094 kept them public).

## Environment variables

About 440 distinct `SHARPLIGHT_*` names are read in `src/` (Shaders ~290, Core ~60, Cpu ~40, Distributed ~19 — mostly the toggle
forwarding list —, Vulkan / Metal / Cuda ~15 each). Already typed, with the variable as override: CPU threads, matrix precision, expert
read depth / prediction, device and segment reserves, segment timing, FP8 block scaling, device sampling, the engine step / KV admission
switches, memory limits (`DeviceOptions.MemoryLimits`), the distributed transport settings, `SHARPLIGHT_HOME` (`StorageLayout`),
`SHARPLIGHT_MODELS` (`ModelStore.Resolve`), disabled features, split experts (`PlacementOptions`). The ones that still need a typed option
are listed in areas 2 (load) and 12 (devices, providers, native libraries); `SHARPLIGHT_MALLOC_TRIM_THRESHOLD` must stay an environment
variable (it applies before the first allocation of a C host). Everything else is a diagnostic / A-B / kernel-selection switch and stays a
toggle, outside the API promise.

## Done in #1062

The small removals listed as "done by #1062" above, with their migration entries in [migration.md](migration.md) (0.5 → 0.6), and the
policy in CLAUDE.md, [releasing.md](releasing.md#breaking-changes-until-10) and [migration.md](migration.md).
