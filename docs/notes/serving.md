# Serving and runtime threading

Agent notes moved from CLAUDE.md (#1065): the engine seam, load-time threading and cancellation. User-facing docs: docs/hosting.md, docs/serving-multitenant.md, docs/kv-cache.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

The batching engine's notes (engine lanes, step pricing, latency bound, wave hold, step shape buckets, batch decoder sizing, the scheduler
thread under CPU contention, the vLLM comparison and the serving matrix) moved to the sharplight-server repository (docs/ there) with the
engine (#1947). The multi-node notes (segment protocol buffers, segment workers, RDMA transport) moved there with the
`Sharplight.Distributed` package (#1948).

- Engine footprints (#2333): an engine factory's `EstimateFootprint` is what `ModelHost.Admit` compares with the free memory, so keep it near the
  loaded size (`IGenerationEngine.DeviceMemoryBytes`): per session / lane only the decoder's state, activations and media embedding rows
  (`LlmModel.MediaRowBytes`); once per engine the weights, their scratch share (`PlacementPlanner.ScratchBytes`) and the media towers
  (`ChatEngineBuilder.MediaFootprint`: one vision encoder and one audio tower, one image / clip at a time). Measured with
  sharplight-server's `bench/rag-eval/SetMemBench` (`--only <role>`). Admission keeps no placement reserve (`PlacementOptions.DeviceReserveBytes`),
  so a model whose estimate fills the last GiB passes admission and can fail in placement.
- Engine seam (open-core split, #1946, #1947): everything above the engine (`ModelService`, `ModelHost`, `LlmChatModelLoader`, Hosting's
  `ChatModelLoaderFactory`, AspNetCore, CLI, Studio, C API, Extensions.AI) sees only `IGenerationEngine` and picks the engine through
  `IGenerationEngineFactory` (`ChatModelOptions.Engine`, DI in Hosting; null = `SequentialEngineFactory.Default`). The open default is
  `SequentialEngine` (one request per `SequentialSession`, FIFO, sessions never share a step, one token per step: no speculation). Request
  checks and sampling are shared with any batching engine through `RequestAdmission` / `SequenceSampling` / `RequestSampler`. Sharplight Server
  supplies its own factory and builds its decoders from the public extension points (`LlmModel.PlanBatchDecoder` / `PlanDraftHead`,
  `MultiSequenceCompilation.Compile`, `PagedKvLayout`, `IBatchDecoder`, `EngineSequence` / `EngineSlot` / `EngineMetrics`,
  `StopStringFilter`, `PromptLayout`, `ChatEngineBuilder`; docs/api-overview.md). A change to one of them is a change to the
  server's engine, so it goes through a migration entry like any public break.
- Session truncation (#2345): `InferenceSession.Truncate(length)` only moves `Position` / `RopePosition` back — nothing is cleared, the
  caches are addressed by position (`WellKnown.PastScalar`, identity block table) and the next pass overwrites the dropped rows before a
  query reads them. Exact only where `InferenceSession.TruncatesExactly(graph)` holds (every stateful node is `CacheWrite` or a causal
  `CachedAttention` without chunk / selection / compression over uncompressed KV states; checked on the definition graph in
  `LlmModel.CreateSession`, before the paged transform); a new stateful op or attention attribute whose earlier rows depend on later rows
  or on a running state must stay out of that list. Otherwise, and for encoder-decoder or position-wrapping sessions, a context whose rope
  position differs from its cache position, or a window ring that no longer holds the keys before the cut (`_highWater`: rows written
  since the last reset; key q is gone once q + ring was written), `Truncate` resets and returns 0. `SequentialEngine.Start` reads
  `decoder.Length(0)` after `Truncate` (the `IBatchDecoder.Truncate` contract: a decoder may keep less). `SessionBatchDecoder.MaxSpeculativeRows`
  stays 0. Tests: Cpu.Tests `SessionTruncateTests` (hand-built two-layer decoder, f16 / q8_0, plain and ring), `SequentialEngineTests`.
- Sequential engine without threads (#2140): on browser-wasm / WASI (`BackgroundCompute.YieldsToEventLoop`) `SequentialEngine` runs each
  session as an async work item (`WorkAsync`) instead of a thread: `Start` admits the request, then one `Advance` (a prefill chunk or a
  decode step) per `Task.Delay(1)` so the host's event loop runs between steps; idle workers await a `TaskCompletionSource` that `Signal()`
  completes wherever the threads get `Monitor.PulseAll`. A hidden-state sink's hold is polled between timers there, never slept on. The
  threaded path runs the same `Start` / `Advance` in a loop, so a change to a request's steps lands in both. `SequentialEngineEventLoopTests`
  force the mode (`eventLoop: true`) on any host; the browser itself is covered by `samples/Sharplight.WebSample/test/run.sh`.
- KV cache type from the checkpoint (#1023, docs/kv-cache.md 2.4): `general.kv_cache_quantization` (`fp8` from ModelOpt `kv_cache_quant_algo` /
  compressed-tensors `kv_cache_scheme`) makes `ArchitectureCatalog.WithCheckpointKvCache` build `f8e4m3_b32` caches when the load sets no type
  (`AdapterOptions.RequireKvCacheType` false). Front ends must pass null, not "f16", for "the model's default" (CLI `--kv-type` has no default value now).
- Load-time and connection work must not block thread-pool threads (#386: cold compiles grew a server's pool to 160 threads, 4-5 s
  waits for every awaited continuation): blocking bodies go on `LoadThreads.ForEachAsync` / dedicated threads, short parallel loops of a
  load take `LoadThreads.Options` (bounded dedicated scheduler), timed reads use `TimedReceive`, never `Task.Run(blocking).WaitAsync`.
  Check with a thread-pool probe in the hosting process (docs/api-overview.md "Threading contract").
- Cancellation (#638, docs/api-overview.md "Threading contract"): a model's lifetime token (`TaskModel.CancellationToken`, `LlmModel`'s
  `_cancellation`: the token given to `Load`) goes into every `CompileOptions` the model builds;
  a new compile path of a loaded model must pass it too (`PlacementFor`, `VisionEncoder.Create`, `PackedBatchRunner.Compile`). `ModelHost` keeps one
  `CancellationTokenSource` per load (`CancelLoad`, unload while loading, dispose); a cancelled load ends `Unloaded` with `ModelLoadCanceledException`.
  Kernel compiles take the load's token too (#682: `SlangCompiler.Compile` / `CompileLibrary` / `CompileCuda` overloads with a token, the lowering
  passes `_opt.Compile.CancellationToken`): a queued Slang job is skipped when every request for its kernel was cancelled before it started
  (`CompiledKernel.AddInterest` / `TryStart`; faults with `OperationCanceledException`, leaves `_memCache`, so the next request queues it again).
  #647: request tokens cancel lazy compiles through `TaskModel.CompileComponent(..., CancellationToken)` / `Compile(..., CancellationToken)`
  (the request is detached once the compile returns, so cached graphs stay usable); a new client compile on a request path must pass its token.
  Segment constructors take kernels synchronously (state-reset launches): call `KernelLaunch.WaitForKernels(launches, options.CancellationToken)`
  before such launches, or a cancelled cold load waits for every queued Slang / NVRTC compile (CUDA Qwen3-0.6B: 14.5 s -> 0.12 s,
  `LoadProgressRealTests.CancelDuringKernelCompile_EndsTheLoadPromptly` with `SHARPLIGHT_COMPILATION_CACHE=off CUDA_CACHE_DISABLE=1`).
  `ModelHost` cancels set `LoadCancelRequested` under the gate and `DoLoad` checks it before publishing; `LoadAsync`'s token cancels a load
  only its caller still waits for, a request's token never does.
