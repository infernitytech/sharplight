# Notes for Claude Code

Sharplight is an inference engine for LLMs, ONNX models and other model kinds (speech, image/video generation, vision,
audio, ...) in C# for .NET 11, with Vulkan, CUDA, Metal and CPU execution providers (HIP for AMD GPUs in development: compiles, does not run yet; WebGPU in development: runs on wgpu-native (`Sharplight.WebGpu.Runtime` package), registered by the CLI (`--provider webgpu`), the C API on request only and Studio behind an opt-in setting). Start with README.md and
docs/api-overview.md; docs/roadmap.md has the goals and open work, docs/model-support.md and docs/onnx-support.md the
model coverage, docs/studio.md the Studio app, docs/releasing.md the release process (Nerdbank.GitVersioning,
`release/vX.Y` branches).

This file holds only what every session needs. **Before you change an area, read its note in `docs/notes/`** (index
below): they hold the per-area rules, pitfalls and asset locations that used to be here. References in code comments to
"CLAUDE.md, <topic>" now point into those notes. Add new area knowledge to the matching note, not here.

## Board and branches

Development runs through the mgent board: one issue per branch `issue-<n>` (in every repository the issue changes),
agent review, the server merges into `main`. Write `issue #N: ...` in commit messages, never "fixes / closes #N" (GitHub
would close its own issue N). `docs/handoff/` is the pre-migration handoff (2026-11-15) of the earlier single-machine
autonomous loop — its workflow (memory restore via restore.sh, the `wip/*` queue, "push only when asked") no longer
applies, but its toolchain and model-asset notes are still accurate.

Branches: `main` is the unstable integration branch (`0.X-alpha`; its pushes publish the unstable Studio channel, the
daily `0.X.0-alpha.<height>` NuGet alpha on nuget.org (#1061; no GitHub Packages feed since #2993), the verified catalog and the model feed); `release/vX.Y` carries each stable line. The old
`develop` branch was merged into `main` and retired (#47) — never target it.

One file per issue, never append to shared docs (#1359; the server's `git merge-tree` conflicts on parallel appends): changelog →
`changelog.d/<issue>.md`, migration breaks → `docs/migration.d/<issue>.md`, benchmarks → `docs/benchmarks/<issue>.md`, new model-support
sections → `docs/model-support/<issue>.md` (formats: `tools/changelog/assemble.py`; CI runs `tools/changelog/check-shared-docs.py`).

## Test policy (#1064, #1356)

Machine time and GPU slots belong to new work, not to repeated runs. Complete suites run once a night per machine class
(docs/nightly-tests.md), so a single issue runs only what its change can break, and each test runs once per issue.

- **At the start of every session run `python3 tools/nightly/file-pending.py`** (#1360; seconds). If it prints nightly drafts: per draft
  `list_issues` with its query, `create_issue` with its title / body / priority / labels / requires unless an open issue covers the test,
  then `python3 tools/nightly/file-pending.py --mark <file> --issues <numbers>`. This is how nightly failures reach the board.

- **Worker: run what `python3 tools/affected-tests.py` prints, nothing more** (plus the tests you wrote; `--run` runs the plan). It
  builds the affected test projects (never `Sharplight.slnx` unless a `Directory.*` file changed) and filters suites by `-class` / `-method`.
  Never a whole GPU suite per issue (Vulkan / Cuda / Metal kernel suites, Families, Vision): the planner filters them to one provider
  and caps a GPU plan at ~10 min, printing what it left to the nightly runs. Docs / CHANGELOG / comment-only changes need no tests.
  In `complete_work`, list the commands, the commit, the counts (passed / failed / skipped) and what the planner left to the nightly.
- **Reviewer: build, then run only tests the worker did not run** — the new tests the worker skipped, or a single test when the worker's
  evidence is missing, contradicts the diff or was taken on a different commit (`tools/affected-tests.py --head origin/issue-<n>` shows
  the plan). Re-running the worker's green tests is not review work; reading the diff is.
- **No "run X on GPU Y" / "re-measure after #N" follow-up issues.** Name the untested hardware or the stale measurement in
  `complete_work`; the nightly runs or a human decide. A hardware issue only for work the nightly can't do: a new reference, a new
  benchmark the issue itself asks for, or a model the nightly machine doesn't have.
- GPU memory assertions (#1872): the nightly shares the GPU with other processes (benchmarks), so a test that bounds device memory
  measures its own process (`NvmlApi.ProcessMemoryOf(uuid, Environment.ProcessId)`, as ManySegmentPlacementTests), not cuMemGetInfo's
  whole-GPU figure.
- Skipped tests are no evidence: a GPU case without a GPU, or a model case without its assets, skips. Say so instead of
  reporting it green.
- Benchmarks (#1356, #1359): a new measurement is its own file `docs/benchmarks/<issue>.md` (first line `# #1330: <title> (<hardware>)
  (<date>)`, subsections `## #1330.1 ...`, a second one `1330-2.md`), linked as `benchmarks/1330.md`; §1-§405 stay in docs/benchmarks.md.

## Build and test

- Requires the .NET 11 SDK (`net11.0`). On fedora-ws the SDK comes from dotnetup; non-interactive shells resolve
  `dotnet` to an SDK 10 install first, so run
  `eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)"` (or prepend
  `~/.local/share/dotnetup/dotnet` to PATH and set `DOTNET_ROOT` to it) before building. The eval itself exits
  nonzero (a harmless trailing `hash -d`), so don't chain it with `&&`.
- Build: the affected projects (`tools/affected-tests.py`, see "Test policy"); the whole solution is `dotnet build Sharplight.slnx -c Release`.
  Keep builds niced on shared machines (`nice -n 10`).
  The solution builds without compiler warnings (#852, #919): Directory.Build.props makes those kinds errors (ambiguous / unresolved crefs:
  write the overload's signature or the `M:` form; nullable CS860x: `!` where non-null is known). The test projects too (#1031): xUnit analyzer
  rules are errors — pass `TestContext.Current.CancellationToken` to every call that takes a token (xUnit1051; `dotnet format analyzers <csproj>
  --diagnostics xUnit1051 --severity info` applies the fix, check its overload choice), no `.Result` / `.Wait()` in tests (async test + `await`).
  The bench tools (`bench/ConvBench`, `bench/PplBench`, ...) are not in the solution: build them on their own
  (`dotnet build bench/<Tool> -c Release`) or they run stale engine DLLs. The batching engine's tools and tests (BatchBench, SpecBench,
  the serving loadgen and matrix, the engine / scheduler / prefix-cache / speculation suites) moved to the sharplight-server repository
  with the engine (#1947); this repository's engine tests cover the sequential engine (`SequentialEngineTests`, `CreateEngineTests`).
  `bench/PplBench` (perplexity, KL dumps, `--compare`) and `bench/SplitHeadBench` are back here (#1972): they score every prompt row through the
  open single-sequence decoder (`LlmModel.CreateBatchDecoder(..., maxLogitsRows: N)`, a session compiled with `R` up to N). Until #1972 PplBench
  ran Sharplight Server's multi-sequence decoder (contiguous cache), so compare its PPLs across that change with care. Server bench tools build
  against public engine API only (no Core InternalsVisibleTo for them).
  A bench tool that calls `SharplightDefaults.CreateServiceProvider` (returns `ServiceProvider`) references
  `Microsoft.Extensions.DependencyInjection` itself (#1255).
- Tests are xunit v3 executables: `dotnet run --project tests/<Suite> -c Release --no-build` (or `dotnet test`).
  Memory (#430): run big suites in a scope, `systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 dotnet <Suite>.dll`; a log without
  a summary line was killed (`journalctl -k`), and a pipe to `tail` hides the exit code. `Sharplight.Vulkan.Tests` runs serially
  (CollectionPerAssembly) whatever `-maxThreads` says. `tests/Shared/xunit.runner.json` (4 tests at once) is linked by the Vulkan, Cuda, Metal,
  Families and Vision suites; Families at 4 threads instead of 32: 32.4 -> 20.6 GB peak RSS, same time. Test weights: `tests/Shared/MemSource.cs`
  (pinned object heap; never pin with a GCHandle nobody frees).
- Model availability in tests: check for what the test loads (`ModelFiles.HasWeights` / `IsHfCheckpoint` in `tests/Shared/ModelFiles.cs`), not `Directory.Exists`: some `~/models/hf` folders hold only tokenizer files (tiny-random-GPTNeoXForCausalLM, Qwen3-0.6B, Qwen3.5-0.8B, gliner/gliner-bi-edge-v2.0, gliner/deberta-*), kept as tokenizer sources for `tests/Sharplight.Families.Tests/tools/mk_tiny_*.py` and tokenizer tests — don't delete them. Speech tests gate through `SpeechEnvironment.Available` (uses `HasWeights`), so a half-downloaded / gated folder skips (#1469).
- Scratch space (#1049): `SHARPLIGHT_SCRATCH` is the machine's scratch root (default `/tmp/sharplight`, `%TEMP%\sharplight` on Windows;
  point it at a disk-backed volume where `/tmp` is a small tmpfs, as on fedora-ws). Every test process compiles in `tests/Shared/TestScratch.cs`
  (Directory.Build.targets), which points its temp folder (`Path.GetTempPath()`, `Directory.CreateTempSubdirectory`, child processes) at
  `$SHARPLIGHT_SCRATCH/tests/<pid>` and deletes that at exit; the next test process deletes the folders of crashed ones. So in tests write
  temporary files under `Path.GetTempPath()` (never beside the test binaries or into `~/models`) and still delete large ones in `finally` /
  `Dispose`: the folder only goes away at the end of the run, and runs that leave more than `SHARPLIGHT_TEST_TEMP_REPORT_MB` (256) print their
  largest leftovers on stderr ("TestScratch: ... left N MB"). `SHARPLIGHT_TEST_KEEP_TEMP=1` keeps the folder. Bench scripts and agents put
  intermediates (converted packages, cut checkpoints, references, llama.cpp outputs) under `$SHARPLIGHT_SCRATCH/<issue or name>` too, not
  in ad-hoc `/tmp/<x>` folders. Before `complete_work`, delete your scratch outputs and, when large, your workspace's `bin/` / `obj/`;
  keep models in the shared `~/models` layout (download or extract there once) instead of private copies, and put results worth keeping
  in the artifact store. `tools/clean-scratch.sh [--days N] [--dry-run] [--bin-obj DIR]` deletes dead test folders, scratch entries older
  than N days (2) and old `sharplight-*` / `sl-*` / `tmp*.slm|gguf` leftovers in the temp folders; run it from cron / launchd on agent machines.
- Studio tests: docs/notes/studio.md. Model assets for tests and GPU device selection: docs/notes/testing.md.

## Style and layout

- docs/code-style.md is binding: one type per file, braces always, no single-line scopes, C# 14 extension blocks,
  file-scoped namespaces, XML docs on public members. The mechanical rules are build errors; before committing run
  `python3 tools/check-one-type-per-file.py && python3 tools/check-single-line-scopes.py` (CI runs them too).
- Buffer ownership (#1505, docs/api/buffers.md): a public method that allocates its result returns an owner (`PooledBuffer<T>` rented from
  `TaskModel.BufferPool` / a registered `BufferPool`, or an `IDisposable` result), hot paths add `Span<T>` / `IBufferWriter<T>` overloads, and
  `ReadOnlyMemory` / `Span` returns are documented borrowed views. Every public member exposing an array / `Memory` / `Span` needs a classified
  row in docs/api/buffers/<area>.md: `python3 tools/check-buffer-ownership.py` (CI; `--update` adds new members as `?`).
- NativeAOT (#628): every `src/` library is `IsAotCompatible`; IL2xxx / IL3xxx are build errors. Rules for AOT, the C API and
  ICU-free text (`string.Normalize` is a no-op; use `Sharplight.Text.UnicodeNormalizer`): docs/notes/native-aot.md.
- Layering: the core stays format-agnostic (format names only in `Sharplight.Import.*`); importers stay outside `Sharplight.Core`;
  architectures (adapters, graph builders, their task client factories) live in `Sharplight.Core/Architectures` (namespace
  `Sharplight.Architectures`, registered by `AddSharplightArchitectures()`; no separate architecture packages, #1338); every model kind is storable in `.slm`
  (docs/model-format.md); task clients follow the one DI pattern (`services.AddSharplight()`, `Add<Client>`).
  A client's `GetService` is `=> TaskServices.Resolve(serviceType, serviceKey, this, _model, ...)` (first match in order, #2155).
  Graph-pattern fusions (attention, GELU, LayerNorm, projections, ...) are passes of the shared Core optimizer
  (`src/Sharplight.Core/Graph/Optimization`, #1526), never importer-specific code; backend-specific fusions stay in the backends' lowering.
  Inference BatchNorm (#1527): importers emit it as a per-channel `· scale + shift` after the conv (arithmetic `Sharplight.Models.BatchNormValues`,
  graph side `Architectures/ConvNormalization`, weights `<conv>.norm.scale` / `.shift`) and `BatchNormFolding` folds it (into Conv / DeformConv / ConvTranspose /
  time-major Conv1d / SequenceConv2d / MatMul, #1552) — never fold it into weights in an importer. Graph builders over raw PyTorch running
  statistics (CamPlus, XTTS speaker encoder) wrap their weight lookup with `Architectures/BatchNormWeights.With` (#1568).
- Where shared import code lives (#1528, docs/import-sharing.md; "we do not want duplicate code"): before writing a helper in an importer,
  reuse or move it. Format-neutral pieces are internal Core types every importer sees through InternalsVisibleTo: decode a weight to
  floats / lazy f32 conversion `Sharplight.Models.WeightValues`, weight transforms `WeightTransforms`, weight_norm folds `WeightNormFolding`,
  FP8 and block-type decoders `Sharplight.Tensors.Fp8Codec` / `BlockDecoder`, GPT-2 byte table `Sharplight.Tokenizers.Bpe.ByteEncoding`.
  Lenient JSON config reads (`config.Int("k", 4)`, `IntOrNull`, `Float`, `Double`, `Bool`, `StringOrNull`, `FloatsOrNull`, ...) are the `JsonElement`
  extension block of `Sharplight.Models.JsonValues` (+ `JsonValues.ReadFile`), image mean / std defaults `Sharplight.Vision.ImageNormalization`;
  HF name prefixes `HfNames`, diffusers component configs `ComponentFolder.ReadConfig` (#1535) — no private `Int(JsonElement, ...)` helpers.
  Mapped files: `Sharplight.Storage.MappedFile` (the one mmap wrapper) and `MappedWeightSource` (a mapped byte range as a weight).
  Format-bound code stays in the project owning the format (tokenizer.json / config.json: Import.HuggingFace; torch pickles: Import.PyTorch,
  incl. `TorchCheckpointFile.Source` / `ToWeightInfo`, `TorchDType.ToDataType()`; GGUF: Import.Gguf). Safetensors reading (`SafetensorsFile` /
  `SafetensorsTensor` / `SafetensorsCheckpoint`, `OpenTorch` / `OpenAny`, `CheckpointFiles.IsSafetensors` / `IsTorch`) is its own small project
  `Sharplight.Import.Safetensors` (#1532): not Import.PyTorch, because the safetensors view already depends on the pickle reader (`OpenTorch`)
  and a PyTorch-only importer must not carry a safetensors reader; small importers reference it instead of Import.HuggingFace. An importer
  never references another importer only to borrow a helper — move the helper (a new importer gets its Core / Import.Safetensors
  InternalsVisibleTo entry). Importer plumbing (#1533): `ImporterScope` (dispose-on-failure, `scope.Complete()` into `OwnedResources`),
  `ModelSource.NameFromPath`, `WeightNormFolding.Pairs` / `AddFolded` (both weight_norm spellings), `TorchCheckpointOptions.With(...)`,
  `TorchCheckpointFile.ReadLogical`, DI `services.AddTorchModelImporter(torch => new X(torch))`, `HfTokenizerTranslator.AddWithoutConfig` /
  `HasTokenizer`, `OnnxProbe.TryProbe`. Numeric helpers (#1536): bf16 rounding only through `Sharplight.Tensors.BFloat16` (one NaN rule:
  sign-preserving quiet NaN), E4M3 / E2M1 through `Fp8Codec`, row / range / scalar decodes through `WeightValues.Decode(type, bytes, span)` /
  `DecodeAt`, RoPE interleaved ↔ rotate-half rows through `RopePermutation`, lazy transposes through `WeightTransforms.Transpose2D`.
  Graph builders (`Core/Architectures`, #1534) use the builder members `b.LinearModule` / `b.LayerNormModule` /
  `b.Conv1dModule` / `b.Conv2dModule` / `b.Constant(name, shape, float[])` (`Graph/GraphBuilderModules.cs`), `SnakeActivation.Apply(b, x, alphaName)` /
  `ApplyBeta`, `VocoderBlocks` (snake ResBlock1, DAC residual unit, Hann window constant), `BigVganBlocks` (anti-aliased SnakeBeta, AMP block,
  Kaiser filter, edge indices), `Window.Hann` / `Hamming` instead of private
  wrappers. Diffusion transformers / VAEs (#2145): `b.Sinusoids` (`DiffusionTimesteps`), `b.PatchifyChannelsFirst` / `UnpatchifyChannelsFirst` /
  `UnpatchifyChannelsLast` (`LatentPatches`), `AttentionPrecision.F16Safe`, `b.ConcatFrames` (`VideoFrames`); detectors `b.Mlp` (`ReluMlp`),
  `ObjectDetectorDefinition.Create`. GPU segments share `KernelProgramBounds` / `ProfileTable` / `InputStatisticsReadback` (Shaders/Lowering).
- `Sharplight.Core` folders (#504): task-specific code is in `Tasks/<Area>` (Audio, Bio, Classification, Embeddings, ImageGeneration, Llm, Scoring,
  Speech, ThreeD, TimeSeries, VideoEnhancement, VideoGeneration, Vision; a new task area goes there too; `Llm` is text generation only); the root holds only shared parts (Graph, Runtime, Models,
  Tokenizers, Images, Video, ...). Namespaces are public API and have no `Tasks` segment (`Tasks/Llm` is `Sharplight.Llm`).
- Shell scripts under `set -o pipefail` (#1201): never `producer | grep -q` on long output (readelf -V, curl, find) — grep -q
  exits at the first match, the producer dies of SIGPIPE and the `if` takes the no-match branch. Use `grep -c ... > /dev/null`
  (reads everything) or grep the file directly.

## Rules

- API breaks are allowed until 1.0 and wanted when they lead to the final API (human decision, 2026-12-02): remove or rename
  instead of keeping legacy overloads, `[Obsolete]` forwarders or compatibility shims. Every break still goes through
  `tools/api-compat/suppress.sh` plus an old → new entry in docs/migration.d/<issue>.md (below). 0.5 is skipped; the API baseline stays 0.3.3.
- Fixes are generic: no model-name special cases where a structural rule works, and no new module dependencies (a new package
  reference or project reference across layers) without a reason in the issue.
- Feature toggles (#491): read every `SHARPLIGHT_*` switch through the internal `FeatureToggles.Read` / `ReadBool` / `ReadInt` / `ReadDouble`
  (`Sharplight.Runtime`; engine projects have InternalsVisibleTo, #1091), never `Environment.GetEnvironmentVariable` — that makes it settable
  from `SharplightHostingOptions.FeatureToggles` / `FeatureToggles.Set`
  (CI: `tools/check-feature-toggles.py`; its allow-list is for paths, credentials and endpoints only). Document a new switch on its project's
  `DiagnosticSwitches`. A choice callers should make per model (not an A/B or diagnostic knob) belongs on the options object as a typed
  property, with the toggle at most as a measurement override. Promoted so far (#493, #1081, list in docs/api-overview.md "Feature toggles"):
  `DeviceOptions.Threads`, `TaskLoadOptions.MatrixPrecision` / `Experts.*` / `SegmentReserveBytes` / `SegmentTiming` / `LoadTiming` /
  `WeightWarmup` / `FragmentationCheck` / `Performance` (#1966: `PerformanceOptions`, nullable overrides of speed / precision defaults; a new
  default that trades precision for speed gets a member there), `DeviceOptions.SubmissionBudget` / `ConcurrentWorkgroups` / `SubgroupSize` / `MaxSharedMemoryBytes`
  and the native library locations (`VulkanProviderOptions.LibraryPath` / `VisibleDevices`, `CudaProviderOptions.RuntimeDirectory` /
  `BlasDirectory`, `SharplightVideoOptions.FfmpegDirectory`, `NativeAudioDeviceOptions.LibraryPath`, #1091: static loaders, configured by the
  provider / codec constructor, a different value after the first load throws). Overrides of typed options are read only in `Runtime/ProcessOverrides.cs` (never in an option's
  initializer); a load resolves them in `TaskLoadOptions` (`CompileMatrixPrecision()`, `PlacementSegmentReserveBytes()`, `CompileTimingLog()`,
  ...) and `CompiledModel.Compile` applies them once more (`PlacementOptions.WithProcessOverrides()`). On / off toggles parse with
  `FeatureToggles.ReadBool`, numbers with `ReadInt` / `ReadLong` / `ReadDouble` (malformed = unset, never `int.Parse`; the CI check flags it, #1121).
  Text-valued or tri-state switches (`VK_PROFILE=1|2`, `CONV_CL_SHARED=0|stage|both`, lists like `1,2,3`) keep their own parsing. Per-model options carry no toggles and no `CancellationToken` (the load's token is the model's lifetime token). A new `CompileOptions` property must also be copied where `MultiSequenceDecoder.Create` rebuilds
  the options and, if remote segments need it, in `CompileOptionsCodec`.
  Exposed where loads are configured (#497): hosting JSON `matrixPrecision` / `experts: { readDepth, predictionLayers, reader, ... }`
  (defaults and per model, `HostedExpertOptions`) and host `cpuThreads`, CLI `--matrix-precision` / `--expert-read-depth` / `--expert-predict` / `--threads` / `--segment-timing`
  (`RuntimeOptionSet`), Studio's load panel and *Settings > Engine > CPU threads*; a new typed load option belongs in all three.
  `AdapterOptions.PackageGraphs` too (#688): hosting `packageGraphs`, CLI `--package-graphs` / serve key `package-graphs`, Studio
  *Package graphs* (`.slm` only). `TaskLoadOptions.AudioFeatureExtraction` too (#819): hosting `audioFeatureExtraction`, CLI
  `--audio-features` (also `sharplight-transcribe`) / serve key `audio-features`, Studio *Audio features* (speech recognizers only).
  A/B runs: `--toggle NAME=VALUE` (CLI and every bench tool, `bench/Shared/BenchToggles.cs`).
  Coordinators send their toggles to segment workers (#494); list a switch that describes one machine (paths, devices, limits) in `FeatureTogglesCodec`.
- Catalog edits (#1008): the model tables of docs/compatible-models.md are generated from catalog/verified-models.json (row order =
  entry order in the JSON, deterministic). After changing the catalog run `dotnet run --project tools/catalog/Sharplight.CatalogTool -c Release -- docs`
  and commit the doc with it; `docs --check` and Hub.Tests `CompatibleModelsTablesAreGeneratedFromTheCatalog` fail on a stale doc.
- Studio leaves the model feed out for now (#2603): `IFeedService.Enabled` is off unless `SHARPLIGHT_STUDIO_FEED=1`; test fakes / `FeedOptions` in
  tests set it on (docs/studio.md). Publishing below is unaffected.
- Official model feed (#1363): `tools/model-feed/feed-models.json` lists what is published (logical ids `<model>.<quantization>`,
  never a file format; sources are catalog variants of the publishers' own checkpoints, `"quantize"` re-quantizes them). Publishing
  = a commit to main changing `tools/model-feed/publish-request.json` (`entries` / `unlist` / `promote`); docs/model-feed.md. A quantized
  variant becomes `verified` only through a `"verified"` note after `tools/model-feed/quality/quality-check.py` passed (#1368).
- This repository is mirrored PUBLICLY to github.com/infernitytech/sharplight — no secrets, tokens, personal data or
  internal hostnames in commits.
- The enterprise server lives in the private sibling repository `sharplight-server` (same workspace); it builds the engine
  from source (#2991: submodule `external/sharplight` or a sibling checkout), no engine NuGet packages. Keep engine API
  changes and their server callers in the same issue.
- Control tokens in generated text (#677, docs/api-overview.md "Control tokens in the text"): serving and the MEAI chat clients hide them
  (`SkipSpecialTokens`, default true on every generation type since #1082) except those the chat template writes, the parser's markers, stop-string tokens and
  HTML table markup declared special (DeepSeek-OCR's `<td>` / `<tr>`, `SpecialTokenSets.Markup`, #2181) (`SpecialTokenSets`, `ModelService.ChatProtocolTokens`). A new output marker the parser must see has to be in the template or in `ModelService.ProtocolTokens`.
- Public API breaks (#658, docs/releasing.md "API compatibility"): `dotnet pack` compares every package with the last nuget.org version
  (`api/ApiCompat.props`) and fails on an unlisted break, including renamed parameters and added parameters with defaults (binary
  breaks). For an intended break run `tools/api-compat/suppress.sh` (rewrites `api/suppressions/*.xml`) and add old → new to the newest
  section of docs/migration.md as `docs/migration.d/<issue>.md` (`tools/api-compat/check.py` must pass); changed defaults / behavior go there by hand.
  Until 1.0, prefer the right API over compatibility (#1062, docs/releasing.md "Breaking changes until 1.0"): remove legacy overloads,
  compatibility shims, `[Obsolete]` forwarders, duplicate entry points and old option / JSON names instead of keeping them, but never
  silently (suppression + migration.md entry). Open API work for 0.6: docs/api-review-0.6.md.
- Failures of a generation must surface as errors (#660): providers throw `DeviceExecutionException` / `DeviceLostException` for failed work, samplers throw
  `InvalidLogitsException` for rows without a finite value (device sampling returns token -1), the sequential engine drops the failed session's reusable
  context. Inject them in tests with `FakeBatchDecoder.Fault` / `Corrupt` / `ResetFault` (`FailedGenerationTests`).
  Device losses (#668, `DeviceLostTests`): build `DeviceLostException` with the opened `IComputeDevice` (`DevicePool.Retire` matches that instance, so a late
  report never retires a reopened device); Vulkan device calls go through `VulkanDevice.CheckDevice`, CUDA failures through `CudaApi.Check` / `CudaApi.Failure`
  (sticky codes → loss), Metal command buffers through `MetalPendingWork.Failure`. After a loss the engine fails everything and serves nothing; `ModelHost`
  unloads and reloads (not adopted models).

## Machines

Details: docs/notes/machines.md. GPU sessions get their GPU(s) assigned; Vulkan sees every GPU regardless of
`CUDA_VISIBLE_DEVICES`, so pin Vulkan work with `SHARPLIGHT_VK_DEVICES` (docs/notes/testing.md).
- fedora-ws (2x RTX 4090): .NET 11 from dotnetup (see "Build and test"); `/tmp` is a small tmpfs, so point `SHARPLIGHT_SCRATCH` at disk;
  the stored HF token is expired (`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`); `LLAMA_ROOT=~/.local/share/llama.cpp`.
  Manual sweep (#1399, 2026-12-04, 62 → ~200 GB free): the big wins were `uv cache clean` (~95 GB; venvs keep their hard links),
  idle slots' bin/obj (~38 GB) and `~/scratch/<issue>` folders of done issues (~35 GB). The machine is shared with other projects
  (`~/r260`, `~/vr_*`, `~/*22*`, g3max / stockly / vidrestore workspaces, `~/.local/share/Steam`) — leave those alone; `~/scratch/nightly`
  belongs to the nightly timer.
  Housekeeping (#2228, after the disk filled up again): `tools/infra/disk-guard.sh` runs hourly as the systemd user timer
  `sharplight-disk-guard.timer` (install / update: `DISK_GUARD_MIN_FREE_GB=300 DISK_GUARD_WARN_GB=100 DISK_GUARD_DELETE_MODELS=0
  DISK_GUARD_WORKSPACES=~/.multiclaude/workspaces/sharplight~multi:~/scratch/nightly tools/infra/disk-guard-install.sh`; log
  `~/.local/state/sharplight-disk-guard/deleted.log`). It never deletes models here (the nightly cpu run reads most of `~/models`):
  put new checkpoints in `~/models` only when a test needs them, delete one-off downloads / HF hub copies / scratch yourself, and
  keep `~/scratch/<issue>` for one issue. `du` overstates on this btrfs (compression, reflinked build outputs): measure with
  `btrfs filesystem du -s` or `df`. Podman test databases leave anonymous volumes; the guard prunes unused ones after a day.
- fedora-blackwell (RTX PRO 6000): llama.cpp b11177 builds in `~/llama-ref/{cuda12,vulkan}/llama-b11177`, b12948 in `~/llama-ref/b12948` (#1293); vLLM in `~/.venvs/vllm`
  (vLLM comparisons belong to the serving benchmarks of sharplight-server); llama.cpp HEAD CPU build in `~/scratch/llama.cpp-up` (docs/notes/llm-families.md).
  `~/sharplight-nightly` and `~/scratch/nightly` belong to the vulkan nightly timer (#1365, docs/nightly-tests.md) — leave them alone.
- 68a2a82ba96a (RTX PRO 4500 container): `dotnet` is `~/.dotnet/dotnet`; NVIDIA Vulkan does not initialize, so GPU work runs on CUDA.
- 9031898e6dc8 (RTX 5090 container): same — `~/.dotnet/dotnet`, NVIDIA Vulkan does not initialize (ICD lacks `vkCreateInstance`), Vulkan cases skip; Vulkan benchmarks go to fedora-blackwell.
- Mac mini (Apple M6, `requires: macos, gpu`): Metal work and macOS CI notes in docs/notes/metal.md.
  One GPU for all slots (#1898): test suites take a machine-wide lock when they open a GPU device; run benchmarks and other GPU commands
  under `python3 tools/gpu_lock.py -- <command>` (docs/notes/metal.md "Machine-wide GPU lock").
  Its 228 GB disk is shared by all slots: delete your own scratch / temp / model copies before finishing, check `df -h` before big downloads;
  `tools/infra/disk-guard.sh` cleans up every 20 min (models in `~/models`, keep list, details: docs/notes/metal.md "Mac mini disk", #1048).
  Metal's `com.apple.gpuarchiver` work folders: each written binary archive leaves one, which `MetalBinaryArchive` deletes at disposal when it is certainly its own (serialized, exactly one new entry seen; #1072).

## Area notes (docs/notes/)

Read the note of every area your change touches before you start:

| Note | Area |
| --- | --- |
| [machines.md](docs/notes/machines.md) | per-machine toolchains, `$LLAMA_ROOT`, provisioned model sets |
| [testing.md](docs/notes/testing.md) | tiny test-model artifacts, popularity sweeps, GPU device selection in tests, Vulkan.Tests memory; affected-tests rules and nightly runs: [docs/nightly-tests.md](docs/nightly-tests.md) |
| [studio.md](docs/notes/studio.md) | Studio app and its headless UI tests, Settings > Coding tools |
| [llm-families.md](docs/notes/llm-families.md) | LLM architecture bring-up, llama.cpp references, importers, vision towers (mmproj) |
| [speech.md](docs/notes/speech.md) | speech recognition, live transcription, TTS, speech-to-speech, audio models |
| [tasks.md](docs/notes/tasks.md) | vision task models, time series, 3D, retrieval, classification, GLiNER |
| [image-generation.md](docs/notes/image-generation.md) | diffusion, CogVideoX, Mochi, bundled FFmpeg |
| [quantization.md](docs/notes/quantization.md) | AQLM and HF quantized formats, re-quantizing packages |
| [cpu-kernels.md](docs/notes/cpu-kernels.md) | CPU ISA tiers, CPU quantized matmuls, native SME / AMX kernels (native/sharplight_cpu; AMX tested under Intel SDE) |
| [onnx.md](docs/notes/onnx.md) | ONNX translator, ONNX attention, ORT benchmarks |
| [serving.md](docs/notes/serving.md) | the open engine seam, segment workers, multi-node RDMA, threading, cancellation (the batching engine's notes are in sharplight-server) |
| [memory.md](docs/notes/memory.md) | MoE experts on disk, mapped weights, segment I/O memory, weight splitting |
| [metal.md](docs/notes/metal.md) | macOS / Mac mini, Metal kernels, precompilation, largest buffer, native heap |
| [native-aot.md](docs/notes/native-aot.md) | NativeAOT rules, C API and its packages, ICU-free text, Android |
| [cuda.md](docs/notes/cuda.md) | CUDA C++ / NVRTC kernels, cuBLASLt, CUDA-only fusions, device loss |
| [hip.md](docs/notes/hip.md) | HIP provider (AMD GPUs): generated HIP prelude, hiprtc, wave64 (CDNA) as logical 32-lane warps or native 64-lane subgroups (wave64_hip.slang), WMMA matrix forms on RDNA 3 / 4 (hip_wmma.slang, tools/hip/wmma_exchange_check.py), MFMA forms on CDNA (hip_mfma.slang, tools/hip/mfma_exchange_check.py), kernel census (tools/hip/census.sh), testing with ROCm pip wheels |
| [webgpu.md](docs/notes/webgpu.md) | WebGPU provider: pointer emulation in WGSL (WgslSourceRewriter), wgpu-native quirks, testing on the fallback adapter, the browser build (emdawnwebgpu, JSPI, precompiled WGSL; tools/webgpu-browser) |
| [vulkan.md](docs/notes/vulkan.md) | Vulkan driver pitfalls, Vulkan GEMM / attention variants |
| [gpu-common.md](docs/notes/gpu-common.md) | lowering shared by GPU providers: row invariance, split-K / f16, precision, convs, TopK, Slang |
| [packages.md](docs/notes/packages.md) | `.slm` packages, compilation artifacts, precompilation, rebuilds |

Open-core split (#1946, #1947): the batching engine (continuous batching, step pricing, wave hold, micro-batches, the paged KV block /
prefix cache, speculative decoding) is a Sharplight Server feature in the private sharplight-server repository; its scheduler notes, tests
and bench tools live there (docs/ there). This repository keeps the kernels, the multi-sequence graph support, the paged-attention ops, the
sequential engine and the public extension points listed in docs/api-overview.md ("Extension points for a batching engine"). Notes below
that mention BatchBench, SpecBench, `InferenceEngine` or speculators describe tools and code of that engine.
Step 3 (#1948): distributed inference (`Sharplight.Distributed`: remote segment provider, segment workers, TCP / TLS / RDMA transports,
hosting `workers`, the CLI's `segment-worker` / `--workers`) moved there too. Its Core hooks are public extension points (docs/api-overview.md
"Extension points for remote segments": `SegmentCodec`, `SharedWeights`, `ExpertStore.Create`, `DeviceInfo.IsRemote`); Core never special-cases a
provider name. A device-dependent default is a `DeviceInfo` property the provider sets (e.g. `PrefersGraphFrontEnds`, #2049), never a
`Provider == "cuda"` check in Core.

User-facing docs stay in `docs/` (cuda.md, macos.md, kv-cache.md, model-format.md, native-aot.md, c-api.md, hosting.md, ...);
measurements go into docs/benchmarks/<issue>.md (see "Test policy"), model coverage into docs/model-support.md (new sections: docs/model-support/<issue>.md).
