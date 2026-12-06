# Serving, scheduling and runtime threading

Agent notes moved from CLAUDE.md (#1065). Engine lanes, segment workers, multi-node RDMA, batch-decoder sizing, step buckets, load-time threading, cancellation, the vLLM comparison. User-facing docs: docs/hosting.md, docs/serving-multitenant.md, docs/multinode.md, docs/kv-cache.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- Engine seam (open-core split, #1946): everything above the engine (`ModelService`, `ModelHost`, `LlmChatModelLoader`, Hosting's
  `ChatModelLoaderFactory`, AspNetCore, CLI, Studio, C API, Extensions.AI) sees only `IGenerationEngine` and picks the engine through
  `IGenerationEngineFactory` (`ChatModelOptions.Engine`, DI in Hosting; null = `SequentialEngineFactory.Default`). The open default is
  `SequentialEngine` (one request per `SequentialSession`, FIFO, sessions never share a step; request checks and sampling shared with the
  batching engine through `RequestAdmission` / `SequenceSampling`). `InferenceEngine` and the batching-only types (`MultiSequenceDecoder`,
  `KvBlockCache` / `KvBlockPool` / `KvBlockHash` / `KvWindowBlocks`, step cost / wave hold / latency bound, `RequestQueue`, `StepProfiler`)
  carry a "moves to Sharplight Server" remark and are reached only through `BatchingEngineFactory`; Sharplight Server registers that
  factory (`inference:batching`). Batching tests and bench tools construct `InferenceEngine` / `BatchingEngineFactory` directly.
  A sequential session speculates only on a decoder that rolls back (today the one-slot `MultiSequenceDecoder`; `InferenceSession`
  cannot truncate), so moving `MultiSequenceDecoder` out (#1946 step 2) needs a single-sequence rollback decoder in the open engine.
- Segment protocol buffers (#1516, docs/api/buffers/distributed.md): a received `Frame` owns a pooled payload; whoever consumes the
  message disposes it (views from `PayloadReader.Bytes` / `Rest` die with it). `PayloadWriter` is `IDisposable` over the connection's
  pool (`ISegmentConnection.Pool`); reused writers are marked `Reused`. Don't keep a payload view past the frame: copy, or take the
  frame's owner over as the peer mailbox does.
- Segment workers (#57, benchmarks §214): `WorkerSession` runs each compiled segment's requests in order on a lane (thread) of its own,
  compilations on lane 0; abort numbers are global, per-lane reply / scratch buffers. A CUDA segment waits for another's pending execution
  only within its `StateScope` (`CudaDevice.PendingOf`): anything new that segments of *different* compiled models share on a device must
  bring its own ordering. `SHARPLIGHT_WORKER_CONCURRENT_SEGMENTS=0` = one thread per connection.

- Engine lanes (#56, benchmarks §217): `InferenceEngine(IReadOnlyList<IBatchDecoder>, …)` runs one scheduler per decoder (decode
  micro-batches over a pipeline; `ChatModelOptions.MicroBatches`, hosted `microBatches`, `serve --micro-batches`). The first lane is the
  engine callers hold; its `_lanes` lists the others, which share its `EngineMetrics` and request ids. Scheduler code must use the lane's own
  `OwnContextLength` / `_slots`, not the engine-wide `ContextLength` / `SlotCount`. `PipelineBench --engine N --gen G` measures serving;
  `MinTokens` there would sample on the host (EOS mask) and return full logits rows. GPU stages (#442, §274: one GPU each, `CUDA_VISIBLE_DEVICES`
  per process; `bench/results/s442/run.sh`, `OUT=` for a rerun's folder): lanes pay only with ≥ 16 slots each (2 lanes of 8 still 0.93x
  after #599's 5-8-row fix, §274.1), so `microBatches` defaults to 0 = automatic (#602, `ChatModelOptions.AutomaticMicroBatches`):
  min(stages, slots / 16) lanes; stages (`ChatModelOptions.ConcurrentStages`) = every device with a remote segment worker (provider
  "remote"), else the distinct local non-CPU devices (two GPUs in one process gain alike, #618 §286; `PipelineBench --devices 0,1`); an explicit count wins.
  A one-slot lane is a multi-sequence decoder (the loader passes `singleSlotSession: false` while the prefix cache is on); the public
  `CreateBatchDecoder(1, …)` gives a single-sequence session, another graph that rounds differently (#1077): references for lanes use the internal overload.

- Multi-node RDMA (#58, docs/multinode.md "Transport"): `RdmaSegmentTransport` binds rdma-core verbs by P/Invoke with hard-coded ABI
  offsets (`VerbsNative`; re-check with `tools/rdma-layout-check.c` against new headers). No machine has an RDMA NIC or root for
  Soft-RoCE, so the tests run on the in-process `FakeRdmaProvider`; `RealDeviceCarriesFrames` skips without a device. `IsSupported` also creates a probe queue pair: GitHub's hosted runners have
  a verbs adapter with an active port whose `ibv_create_qp` fails (EOPNOTSUPP), and the handshake treats that as no device (#384). Headers/libs without
  root: `apt-get download libibverbs-dev libibverbs1 libnl-3-200 libnl-route-3-200` + `dpkg-deb -x` (then `LD_LIBRARY_PATH`).

- Against vLLM (#1020, benchmarks §329 = current gap table and open follow-ups): vLLM 0.33 is in `~/.venvs/vllm` on fedora-blackwell only.
  `bench/s234_gate.sh gap|serve <out>` runs `s42_gap.sh` / `s16_serve.sh` for both engines gated on foreign SM use of the measured GPU
  (`MODELS` = table names or `name=checkpoint-dir` pairs, `VLLM_ARGS` / `VLLM_SERVE_ARGS` / `SL_SERVE_ARGS`, `CONCS`, `PMON_GPU`); compare within one gated hold, never across days.
  #1021 (§333 = the re-measured points, follow-ups #1106-#1110): the NVFP4 checkpoints are in `~/models/hfsnap/{Qwen3-8B-FP4,Qwen3-8B-NVFP4,Qwen3-30B-A3B-NVFP4}`;
  vLLM runs them with `--linear-backend cutlass --moe-backend cutlass` (FlashInfer's FP4 JIT fails), the ModelOpt one also with `JIT_MODELS=<name>` (its FP8-KV
  attention is JIT-compiled). FlashInfer's JIT (its CUTLASS FP4 GEMM, xqa attention) builds on fedora-blackwell with `CUDA_HOME=~/.local/cuda-13.2`, that
  `bin` and the venv's `bin` on `PATH`, `NVCC_CCBIN=/usr/bin/g++-15 CXX=/usr/bin/g++-15 CC=/usr/bin/gcc-15` (CUDA 13.2 rejects gcc 16) and `MAX_JOBS=6` (the
  default parallel build ran out of memory) (#1329, §393). fedora-blackwell is a desktop shared with other agents: ~27 GB of the GPU is taken (vLLM `--gpu-memory-utilization 0.6`), its
  load average sits at 9-14 (`MAX_LOAD=16`), and an agent's leftover `llama-server` makes `s16_serve.sh` refuse to start (rc=2; the queue moves on).
  Per-kernel profiles of both engines: `bench/results/s1021/profile.sh` (vLLM without FlashInfer's sampler, like `s16_serve.sh`); `bench/s1021_summarize.py`
  pools the serving rounds of several passes. Replace non-engine process names in `*.pmon.txt` / `*.gpu.txt` before committing (the desktop's apps show up).
  MoE serving tok/s on loadgen's random words depends on the generated text (#1159, benchmarks §343): greedy continuations loop on a few tokens, the
  batch routes to few experts and decode gets cheaper. A kernel change that moves prefill numerics can move Qwen3-30B-A3B at 16 streams by ±15 %
  through the text alone. Check `out_distinct_chunks_mean` in the loadgen JSON before blaming main. Pin MoE kernel claims on BatchBench steps
  (`--text`, `--mixed`, `--engine N --engine-profile`) or on `NATURAL=1` serves. A/B builds by alternating them, never against an old day's number.
  9031898e6dc8 (RTX 5090, #1023) has vLLM 0.34 in `~/.venvs/vllm` (FlashInfer kernels from `vllm download-kernels`; JIT-built FlashInfer modules such as the xqa decode attention need the venv's `bin/ninja` and `/usr/local/cuda/bin/nvcc` (13.2) on PATH, else vLLM fails or, with a forced `TRITON_ATTN`, runs 10-20 % slower, #1251), .NET 11 in
  `~/.dotnet` (`PATH` + `DOTNET_ROOT`), Qwen3-8B-FP8 / nvidia/Qwen3-8B-FP4 in `~/models/hfsnap`, wikitext-2 in `~/data/wikitext2_test.txt`; its host load
  average is ~30 from other containers, so run the gate with `MAX_LOAD=200`. `sharplight serve` needs `--max-queue` above the stream count beyond 64.
- KV cache type from the checkpoint (#1023, docs/kv-cache.md 2.4): `general.kv_cache_quantization` (`fp8` from ModelOpt `kv_cache_quant_algo` /
  compressed-tensors `kv_cache_scheme`) makes `ArchitectureCatalog.WithCheckpointKvCache` build `f8e4m3_b32` caches when the load sets no type
  (`AdapterOptions.RequireKvCacheType` false). Front ends must pass null, not "f16", for "the model's default" (CLI `--kv-type` has no default value now).
  ITL tail (#1024, §349): in the closed loop vLLM's p99 is low because it prefills a whole wave (8,192-row steps) and its streams stay in
  step; judge scheduling changes on both the closed loop and Poisson arrivals (`RATES`), `bench/results/s349/sweep.sh` + `pareto.py`.
  `EngineOptions.MaxInterTokenLatency` (`InferenceEngine.LatencyBound`) caps steps on `PromptRowCost` (decode-only step of the decode rows +
  a decayed fit of what prompt rows add, over every prompt-bearing step; `_cost` until 4 such steps); it must stay off by default. Never price
  the bound on `TileStepCost`: that fit only sees steps of ≥ 1 tile, which a tight bound stops running, so its price froze at the first large
  steps' and the bound starved prompts (#1555: 0.12-0.26x vLLM on E4B). Its floor is also a prompt pace (waiting prompt rows enter within
  1/16 of a generation, whole tiles): a target below the decode-only step (Qwen3.8-27B at 20 ms) otherwise left prefilling streams idle.
  Results and the pace-divisor A/B: docs/benchmarks/1555.md.
  `EngineOptions.MaxStepStretch` (#1685, off by default; `SHARPLIGHT_STEP_STRETCH`, `SHARPLIGHT_STEP_PACE_DIVISOR` for A/Bs) is the same bound
  with target = X x `PromptRowCost.DecodeOnlyMs(decodeRows)`; `LatencyBounded` makes the engine learn the prices whenever either bound is set.
  Chunked prompts cost the closed loop throughput through idle streams (a prefilling stream does not decode), not through per-row price
  (flat at ~0.11 ms/row on the 27B from 64 to 1,024 rows). Turning it on by default needs #1761 (Vulkan K-quant 64-256-row chunks cost 2x
  per row) and #1762 (prompt-bearing steps pay ~8-10 ms extra in serving). The closed-loop p99 gap to vLLM is wave synchrony (#1763).
  Wave hold (#1763, `EngineOptions.MaxWaveHold`, off by default; `SHARPLIGHT_WAVE_HOLD_MS` for A/Bs; `InferenceEngine.UpdateWaveHold`):
  a wave starts when prompts are prefilled and nothing decodes; finished prompts get `EngineSequence.WaveHeld` (first token out, no decode)
  until no prompt is left / the hold elapsed / `StepCostModel` predicts the rest past the hold. Held sequences are "not decoding" for every
  scheduler rule (`Decodes(s)`: ScheduleDecode, AdaptiveStepTokens' wave floor, LatencyBound, ProposeDrafts). Predict with the fitted step
  prices, never the wave's own rate: a first step of prefix-cache hits (80 rows in 31 ms) predicted 22 s and released the wave, and one
  early release desynchronizes a closed loop for good (docs/benchmarks/1763.md). The trace prints `wave-held N (ms)`.
  Tile edges (#1777, `EngineOptions.TileEdgeSteps`, default on, `SHARPLIGHT_STEP_TILE_EDGES=0` for A/Bs): the bound's `PromptRowCost` has a
  third, fitted term per token tile the prompt rows start beyond the decode rows' (`PromptRowCost.Tiles`: none up to half a
  `BatchTokensGranule` tile — the decode-sized GEMMs, Vulkan K-quant `gemm_kq` ≤ 64 rows — then one per 128-row tile; ridge to 0 when the
  steps seen don't identify it, so flat-cost devices keep the plain fit). A bound inside the first tile stops at half a tile, a pace floor
  past half a tile is filled to the tile, and #1685's short-rest ride is priced (now vs a later step). Edges are the engine's tile
  constants, not read from the lowering: a provider whose GEMM tiles differ only loses the rounding, the fitted term still prices them.
  Serving A/Bs on fedora-blackwell's desktop: check `nvidia-smi pmon` for the compositor (5-11 % SM when the desktop is in use) and
  never build during a run; two default runs differed by 12 % (docs/benchmarks/1685.md).
  Default wave policy (#1138, §350): kept; the closed-loop p99 of `base` counts prompt-bearing gaps per stream (6-8 per 128 tokens), the whole-wave
  settings trade it for TTFT. Serving A/Bs need the host-load gate on (`MAX_LOAD` <= ~8 on fedora-blackwell): §349's 6 % `base` gap was host load.

- Batch decoders fit themselves to the device (#210, benchmarks §154, docs/kv-cache.md "Defaults and sizing"): without a fallback,
  `CreateBatchDecoder` shrinks a default-sized paged pool, then halves its rows per step below `LlmModel.BatchTokens` (≥ 128) until
  `LlmModel.DecoderNeed` fits. Code that steps a `MultiSequenceDecoder` itself must chunk prompts by `dec.MaxBatchTokens`, not by the
  load option. `BatchBench --log` prints what the decoder gave way on. `BatchBench --slots 1` is a one-slot multi-sequence decoder
  (internal `CreateBatchDecoder(..., singleSlotSession: false)`; #247, §190): measure one sequence with it, not with `--slots 2`, whose
  idle slot's window ring costs ~0.8 GiB on Gemma 4 31B. Target decoders without drafts have no window margin (`WindowKvMarginFor`).
  Hosts (`LlmChatModelLoader`: `serve --slots 1`, Studio, the CLI REPL, the C API) serve one slot on that one-slot decoder too (#714: the
  `SessionBatchDecoder` reuses only whole contexts, so every new prompt was prefilled again), unless prefix caching is off; the public
  `CreateBatchDecoder(1)` still returns the session, which tests use as the reference path. Window boundaries a later prompt may continue
  from (shared prefixes, prompt ends) are kept cached longest (`IBatchDecoder.KeepKvWindow`, `KvBlockPool.Keep`, docs/kv-cache.md 2.8); the one-slot window pool holds one kept window beside the live one for them (`KvWindowBlocks.KeptWindowsFor`, #745).
  `windowSlots` / `ChatModelOptions.KvWindowSlots` (#366) sizes the window pool below every slot's ring; then every engine budget that
  reads `KvBlocksFree` / `KvBlocksNeeded` must also read the window gauges (`KvWindowBlocksFree` / `KvWindowBlocksNeeded`, docs/kv-cache.md 2.8).
  `BatchBench --engine N` runs N greedy chats through `InferenceEngine` on the bench's decoder (`--gen`, `--serial`, `--engine-out` ids);
  `bench/results/s375/engine.sh` + `compare.py` check token parity. Batched GPU output differs from serial at near ties (other GEMM shapes),
  so compare runs under the same batching (#375, §195).

- Scheduler thread under CPU contention (#1653, benchmarks/1653.md): per-step work on the scheduler thread must not fork-join over the
  thread pool when the work is small. A `Parallel.For` waits for its slowest worker, and on a host whose CPUs other processes keep busy
  that costs a time slice (3-6 ms) per step. Device-sampled steps commit serially (`ProcessResults`, `HostSampledInputs`). Waits for the
  GPU must not spin through a whole step: `CudaSegment.SleepWhileRunning` sleeps until ~2 ms before the predicted end
  (`SHARPLIGHT_CUDA_SLEEP_WAIT`). A controlled A/B runs on a pinned CPU set with busy loops: `bench/s1653_cpuload.sh`, `bench/s1653_idle.py`.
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

- Step shape buckets (#651): `MultiSequenceDecoder` pads prompt-bearing steps to 64-row buckets only where the compiled model records step
  shapes (`ICompiledSegment.RecordsShapes`, CUDA / Vulkan / Metal; a new recording provider must report `SegmentRunTimings.Recorded` / `RecordMs`)
  and, with `EngineOptions.PricedStepShapes`, where `StepShapePrice` (row price fitted over the rows a step ran, pad rows included, against the
  reported recording time) says the pad rows cost less; nothing pads until both are measured. Step profiles have a `pad_rows` column and the price after each step
  (`shape_row_ms`, `shape_record_ms`, #671). CUDA serving A/B in benchmarks.md §289 (`bench/results/s289/ab.sh`, `rounds.py`).
  Prompt-bearing means a non-speculative input of several rows (#1437): speculative verification steps (a token and its drafts) keep their
  exact shapes like decode steps, and pad rows never extend a speculative input (padding 2 × 4 verification rows to 64 changed the verified
  rows' features on CUDA and a block drafter's proposals).
  A bucketed step fills its runs table with empty runs up to the slot count, so it can have more runs than rows: lowering rules that assume every
  run has rows (the mixed attention step's flash-half skip, `SkipWithoutLongRuns`) must apply only where the step binds `WellKnown.EmptyRunsStepSymbol`
  to 0 (#1057: with 128 slots, mixed steps of ≤ 142 rows lost their prompt runs' attention: garbage first tokens under bursts of short prompts;
  `StepShapeBucketTests.PaddedSteps_OfManySlots_MatchExactSteps`). Per-step symbols that no tensor has go into the program's symbols via `GraphLowerer._stepSymbols`.
  The priced chunk rule (`TileStepCost`, #674, §290) prices steps without their recording where shapes repeat
  (`MultiSequenceDecoder.BucketsStepShapes`), counts pad rows as prompt rows, caps host stalls at 1.25x a tile count's price, measures the
  small chunks on their own tile count (a few probe steps) before refusing them and has hysteresis; judge it per round with
  `bench/results/s290/regimes.py` (chunk regime and host stalls from step profiles), not by one server's ITL.
- Serving matrix (#1452): `bench/s1452/` (README) runs Sharplight / vLLM / llama-server at 1-64 streams (closed loop, Poisson at 70 % of
  capacity, 8K prompts, text check) on the #1292 checkpoints, gated (foreign SM ≤ 6 %, load ≤ 16); `report.py` renders docs/benchmarks/1452.md.
  A 64-slot server holds ~90 GB of the RTX PRO 6000 for its whole run, so the Vulkan nightly on fedora-blackwell fails with "has no room"
  when they overlap (#1660) — don't run the matrix during the nightly window. llama-server b12948's default `--cache-ram` thrashes on hybrid
  models (use `--cache-ram 0` for comparisons); its Vulkan build needs `-c 294912 --kv-unified` for 64 slots on this GPU.
