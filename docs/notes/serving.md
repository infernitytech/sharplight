# Serving and runtime threading

Agent notes moved from CLAUDE.md (#1065): the engine seam, segment workers, multi-node RDMA, load-time threading and cancellation. User-facing docs: docs/hosting.md, docs/serving-multitenant.md, docs/multinode.md, docs/kv-cache.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

The batching engine's notes (engine lanes, step pricing, latency bound, wave hold, step shape buckets, batch decoder sizing, the scheduler
thread under CPU contention, the vLLM comparison and the serving matrix) moved to the sharplight-server repository (docs/ there) with the
engine (#1947).

- Engine seam (open-core split, #1946, #1947): everything above the engine (`ModelService`, `ModelHost`, `LlmChatModelLoader`, Hosting's
  `ChatModelLoaderFactory`, AspNetCore, CLI, Studio, C API, Extensions.AI) sees only `IGenerationEngine` and picks the engine through
  `IGenerationEngineFactory` (`ChatModelOptions.Engine`, DI in Hosting; null = `SequentialEngineFactory.Default`). The open default is
  `SequentialEngine` (one request per `SequentialSession`, FIFO, sessions never share a step, one token per step: no speculation). Request
  checks and sampling are shared with any batching engine through `RequestAdmission` / `SequenceSampling` / `RequestSampler`. Sharplight Server
  supplies its own factory and builds its decoders from the public extension points (`LlmModel.PlanBatchDecoder` / `PlanDraftHead`,
  `MultiSequenceCompilation.Compile`, `PagedKvLayout`, `IBatchDecoder`, `EngineSequence` / `EngineSlot` / `EngineMetrics`,
  `StopStringFilter`, `PromptLayout`, `ChatEngineBuilder`; docs/api-overview.md). A change to one of them is a change to the
  server's engine, so it goes through a migration entry like any public break.
- Segment protocol buffers (#1516, docs/api/buffers/distributed.md): a received `Frame` owns a pooled payload; whoever consumes the
  message disposes it (views from `PayloadReader.Bytes` / `Rest` die with it). `PayloadWriter` is `IDisposable` over the connection's
  pool (`ISegmentConnection.Pool`); reused writers are marked `Reused`. Don't keep a payload view past the frame: copy, or take the
  frame's owner over as the peer mailbox does.
- Segment workers (#57, benchmarks §214): `WorkerSession` runs each compiled segment's requests in order on a lane (thread) of its own,
  compilations on lane 0; abort numbers are global, per-lane reply / scratch buffers. A CUDA segment waits for another's pending execution
  only within its `StateScope` (`CudaDevice.PendingOf`): anything new that segments of *different* compiled models share on a device must
  bring its own ordering. `SHARPLIGHT_WORKER_CONCURRENT_SEGMENTS=0` = one thread per connection.
- Multi-node RDMA (#58, docs/multinode.md "Transport"): `RdmaSegmentTransport` binds rdma-core verbs by P/Invoke with hard-coded ABI
  offsets (`VerbsNative`; re-check with `tools/rdma-layout-check.c` against new headers). No machine has an RDMA NIC or root for
  Soft-RoCE, so the tests run on the in-process `FakeRdmaProvider`; `RealDeviceCarriesFrames` skips without a device. `IsSupported` also creates a probe queue pair: GitHub's hosted runners have
  a verbs adapter with an active port whose `ibv_create_qp` fails (EOPNOTSUPP), and the handshake treats that as no device (#384). Headers/libs without
  root: `apt-get download libibverbs-dev libibverbs1 libnl-3-200 libnl-route-3-200` + `dpkg-deb -x` (then `LD_LIBRARY_PATH`).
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
