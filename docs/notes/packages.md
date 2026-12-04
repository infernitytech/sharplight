# Packages, compilation artifacts and precompilation

Agent notes moved from CLAUDE.md (#1065). Compile-only segments, the package format and providers, stale artifacts, offline precompilation for absent GPUs, package rebuilds. User-facing docs: docs/model-format.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- Package operations (#1094): they live on the `PackageTools` service (convert, optimize, quantize, rebuild, precompile, add / remove artifact sets, strip,
  compact; no static helpers), report through `IProgress<PackageProgress>` (no `Log` callbacks), and precompile targets come from the `PrecompileTarget`
  factories (`AllDevices`, `Device`, `Profile`). KSET (v1 kernel sets) is retired: skipped like an unknown kind, dropped by the next rewrite.
- Compile-only segments (#652): profile devices return segments with `ICompiledSegment.CanExecute` false; `CompiledModel.SetInput` skips them,
  so client constructors may set inputs, but anything else a constructor runs (Execute, GetOutput, state copies) breaks precompilation: check
  `CompiledModel.CanExecute` first. `WindowKvPrecompileTests` (Families; tiny Gemma 3 / 4 VL GGUFs of artifacts `models/tiny-siglip-vl-assets-issue-98`
  and `models/tiny-gemma4-vl-assets-issue-104`) precompiles window-cache sessions for Vulkan / CUDA / Metal profiles; a window-sized session needs
  few rows per pass (`BatchTokens` 64: the automatic 2048 rows make the ring too big at 4096 context, and no block table is set).

- Package format and providers (#689, docs/model-format.md "Extending the format"): `Sharplight.Package` / `CompilationArtifacts` name no
  provider; Vulkan / Metal / CUDA store code only through `ArtifactTargets` + their `IExecutionProvider` stages and never touch package
  sections. Readers must never fail a package because of an artifact set (unknown provider / tier / kind, newer ARTS format, damaged
  directory: `ArtifactSetCodec.TryReadDirectory`, `PackageInfo.UnreadableArtifactSets`); `ProviderIndependenceTests` (Package.Tests
  references no GPU provider) checks open / load / edit with sets of absent providers.

- Stale artifacts (#653, docs/model-format.md "Stale artifacts"): `ArtifactCompatibility.Check` / `ModelPackage.CheckArtifacts` (per set
  Usable / Stale / OtherDevice with `ArtifactKeyMismatch` reasons), `LlmModel` / `TaskModel.LoadStatistics` (recorded by the internal
  `LoadStatisticsRecorder`, the progress receiver of every load and compile of the model: pass it, not `Options.Progress`, into new
  `CompileOptions` of a model), `IComputeDevice.CodeStatistics` (a new GPU provider fills it), `sharplight-convert artifacts` / `prune`.
  Surfaced (#686) in Studio's inspector (*Artifacts* → *Check on this machine* / *Prune*: `IPrecompileService.CheckArtifactsAsync` /
  `PruneArtifactSetsAsync`, `ArtifactsViewModel`), hosting (`LoadedModel.LoadStatistics` → `HostedModelStatus.LoadStatistics`; a new
  `LoadedModel` subclass wrapping a model should override it) and the C API (`sharplight_model_get_load_statistics`).
  Checked on a real Vulkan GPU (#704, RTX 4090): `InspectorArtifactCheckGpuTests` (Studio.Tests, skips without a Vulkan GPU) precompiles
  for the first Vulkan GPU, re-stores the pipeline-binary set under another `binary_key` (what a driver update leaves), checks, prunes
  with compaction and re-checks with the real `PrecompileService`; `SHARPLIGHT_TEST_ARTIFACT_SLM=<x.slm>` runs it on a real package.
- Vulkan device-code size and portability (#1324, docs/load-times.md): kernel binary data is content-addressed once per set
  (`vulkan/pipeline_binary/data/<sha-256>`, `PipelineBinaryCodec` format 2); NVIDIA stores the pipeline cache instead (driver workaround),
  so on NVIDIA GPUs a precompiled Vulkan package has a `pipeline-cache` set. Check precompiled packages on a fresh driver cache
  (`__GL_SHADER_DISK_CACHE_PATH=<empty dir>`), not only on the machine that built them.

- Offline precompilation for GPUs that are not present (#34): CUDA profiles of known models come from `CudaKnownGpus`
  (`sharplight-convert precompile x.slm --profile cuda:rtx-4090`, `profile --known`/`--list`). Metal (#252): `MetalKnownFamilies`
  (`metal:apple7` .. `apple10`), one shared code tier for all Apple-silicon families (`KnownFamilyProfileTests`). The PTX a load asks for depends on the SM
  count, so a new model needs its exact `cuDeviceGetName` name and SM count; `KnownGpuProfileTests` (GPU-gated) checks a live GPU's entry.
  Studio's *Precompile for other devices…* (#251, `PrecompileTargetsViewModel`) runs local devices and such profiles in one session
  (`PackageTools.PrecompileAsync(path, targets)` with `PrecompileTarget.Profile`); PTX for a known model needs NVRTC only, no GPU.
  CUDA profiles also get the binary tier offline (#250, `IOfflineDeviceCodeCompiler`): NVRTC SASS per kernel, `kind=cubin-arch
  target=sm_XY` (`cubin-arch/<hash>`), matched on compute capability + ABI only; loads prefer `cubin/` (driver JIT), then `cubin-arch/`,
  then the PTX. Building it re-translates every kernel whose cubin is not stored (`ArchCubinCache`), about 1.5x the PTX-only time.
  On a live RTX 4090 (#265, benchmarks §201) they serve every kernel and halve the cold load of Qwen3-8B (first token 2.9 s vs 5.0 s) at
  unchanged run time. To measure cold kernel loads, set `CUDA_CACHE_DISABLE=1` (the driver's JIT cache otherwise hides the PTX JIT) and an
  empty `SHARPLIGHT_COMPILATION_CACHE` dir; the CLI runs on Vulkan unless given `--provider cuda`, and Vulkan ignores `CUDA_VISIBLE_DEVICES`.

- Package rebuilds (#654, docs/model-format.md "Rebuilding packages" and "Compatibility promise"): `ModelLoader.Build` (internally `ArchitectureCatalog.Build`) records a
  `ModelBuildRecord` on every adapter-built definition (sources' metadata, weight names by `WeightInfo` identity, adapter options, builder
  revision; BILD section), and rebuilds a package from its stored weights per `AdapterOptions.PackageGraphs` (`Auto`: on an explicit non-f16
  KV cache type, a context across `graph.context_threshold`, or an older builder revision; `sharplight-convert rebuild`). Raise
  `ModelBuildRecord.CurrentBuilderRevision` when a graph correction must reach existing packages (a rebuild costs 0.05-0.2 s, benchmarks §291).
  Definitions built outside the catalog or copied with `new ModelDefinition { ... }` must carry `BuildRecord` along (GraphOptimizer, quantizer do).
