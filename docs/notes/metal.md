# Metal and macOS

Agent notes moved from CLAUDE.md (#1065). The Mac mini, macOS CI, Metal kernels and precompilation, largest-buffer splitting, the macOS native heap. User-facing docs: docs/macos.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

Note (#1947): BatchBench, SpecBench, `InferenceEngine`, `MultiSequenceDecoder`'s engine-side scheduling and the speculators named below moved to Sharplight Server with the batching engine; their notes now live in the sharplight-server repository (docs/ there). The kernel and graph facts here still apply to the open code.

- Mac mini disk (#1048, docs/macos.md "Disk space"): 228 GB shared by all slots, so it fills fast. Models live in `~/models/<category>/<name>` (one shared copy per model:
  link (`ln`, same-folder symlinks) instead of copying; the HF hub cache `~/.cache/huggingface` holds only small files), scratch in `~/scratch/i<issue>` or `/tmp/i<issue>`.
  `tools/infra/disk-guard.sh` runs every 20 min as the LaunchAgent `dev.sharplight.disk-guard` (`tools/infra/disk-guard-install.sh`; re-run it after changing the script):
  it always deletes gpuarchiver work dirs, temp `archive-*.metallib`, Sharplight test temp entries (`sl-*`, `sharplight-*`, `*.slm`, GUID names, ...) older than 2 h that no
  process holds, and issue scratch dirs older than 24 h; below 40 GB free also bin/obj of idle slots and least-recently-used models; below 15 GB it writes
  `~/Library/Logs/sharplight-disk-guard/warning`. Models an open issue needs go into the keep list `~/.config/sharplight/disk-guard-keep.txt`. Agents must delete
  their own scratch, .slm / GGUF copies and temp files before finishing, check `df -h` before large downloads / conversions (skip them below 20 GB free), and
  name scratch dirs after the issue so the guard can tell them apart. Deletions are logged in `~/Library/Logs/sharplight-disk-guard/deleted.log`. The nightly metal run (#1366, docs/nightly-tests.md) keeps its own clone in `~/sharplight-nightly/repo` and its worktree plus builds in
  `~/scratch/nightly/metal`; the guard treats `~/scratch/nightly` like a workspace root (old `bin/` / `obj/` go below 40 GB free).
  Manual sweep (#1397, 2026-12-04, 18.2 → 21.8 GB free): `du` overstates what deleting build outputs frees, because .NET copies into `bin/` as APFS clones
  of `obj/` (two idle slots' `bin/` / `obj/`: `du` 37 GB, `df` +1.8 GB). Space goes to `~/models` (~116 GB; every folder there is referenced by tests, bench scripts or
  open issues, so delete models only via the guard's LRU / keep list), kernel caches `~/Library/Caches/sharplight` (~2 GB, live), `~/.nuget/packages` (~5 GB),
  venvs (`~/venvs`, `~/.venvs`, ~6 GB) and reference sources `~/src` (llama.cpp b12774, transcribe.cpp, slang). The uv / pip download caches are safe to delete
  (uv venvs here are clones, Pythons live in `~/.local/share/uv`).
  Second sweep (#1560, 2026-12-05, 5.5 → 10 GB free): idle slots' `bin/` / `obj/` (`du` 18.5 GB, `df` +1 GB), NuGet's `~/.local/share/NuGet/http-cache`
  (1.5 GB; the guard now clears download caches below 40 GB free), a done issue's tool dir `~/tools/i1006` and `/tmp` website-screenshot scratch. `~/models` is 128 GB and
  every entry there was read within 3 days (tests / nightly), so the LRU step frees nothing: the disk is simply too small for the fixtures plus builds. About 40 GB
  of `df`'s 192 GB used lie outside `/Users/m1` (other accounts `/Users/gmh-jacket`, `/Users/ops`, unreadable without sudo); kernel caches stay
  (`~/Library/Caches/sharplight` 2.3 GB, Metal's `$(getconf DARWIN_USER_CACHE_DIR)/com.apple.metal` 2.5 GB).
  Third sweep (#1493, 2026-12-05, 3 → 13 GB free; admin: "delete everything you think is not needed"): `~/models/gguf/Qwen3.8-27B`
  (10.9 GB IQ3_XXS, doesn't fit the M6's GPU), Sharplight's `~/Library/Caches/sharplight/artifacts` and the Metal driver cache of dotnet
  (`$(getconf DARWIN_USER_CACHE_DIR)/com.microsoft.dotnet.dotnet/com.apple.metal`, both regrow). Idle slots' `bin/` / `obj/` freed almost
  nothing again (APFS clones). Swap (`/System/Volumes/VM`, 1 GB files, up to 4 GB seen) and CoreML compiles share the disk: ORT's CoreML EP
  writes a `.mlmodel` plus a `.mlmodelc` to `$(getconf DARWIN_USER_TEMP_DIR)` (DINOv2-L fp32: 1.1 + 4.4 GB, freed when the process ends);
  below ~5 GB free it fails with "volume is out of space".
- macOS / Arm64 (docs/macos.md): the fleet's Mac mini (Apple M6, `requires: macos, gpu`) runs Metal work directly; CI (`.github/workflows/macos.yml`) runs on GitHub's `macos-15` and
  `ubuntu-24.04-arm` runners for main pushes touching `src/Sharplight.{Metal,Vulkan.MoltenVK,Cpu}` and weekly (#31). MoltenVK is opt-in (#661):
  `Sharplight.Vulkan` does not reference it; an executable gets `libMoltenVK.dylib` only with `SharplightBundleMoltenVK=true`
  (`Directory.Build.targets`; Sharplight.Vulkan.Tests sets it on macOS, macos.yml's CLI builds pass `-p:`), so plain CLI / Studio
  builds on a Mac list Vulkan as unavailable (`VulkanLibrary.MissingOnMacOS`). NEON code paths can
  only be exercised there; locally, `SHARPLIGHT_CPU_ISA=v128` runs the same `Vector128` code where a kernel gates it on `Use128`.
  CPU against llama.cpp CPU on both runners (#242, docs/macos.md "CPU against llama.cpp"): `bench/arm64/cpu_vs_llama.py`; the local `gh`
  token is expired, so read results with `bench/arm64/read_ci_results.py` (anonymous check-run annotations of the public mirror);
  `--tests` prints the suites' counts and failed tests, which `tools/xunit-annotations.py` annotates in the "Failed tests" steps (#261); test steps run through `tools/xunit-run.py <name> <command>`, which annotates a non-zero exit with its code and console tail ("xunit-exit <name>", #392: xunit v3 exits 1 with 0 failed tests when its runner throws, and that is printed only to the log), also when the step timeout cancels it, and a green suite's `[Long Running Test]` lines as "xunit-slow <name>" notices (#393).
  M1 CPU micro-benchmark notices come from `macos-bench`, the MoltenVK suites from `macos-arm64` (core) and `macos-vulkan` (the rest); keep each job's step `timeout-minutes` below its job timeout: a job that times out can lose every annotation (#549). `xunit-run.py --timeout` stays 3-5 minutes below the step's box: a step timeout itself leaves no `xunit-exit` (#551). A green "Save the kernel cache" step can have failed: look for `cache-warning` in `--tests`. The next step looks the entry up and saves again under `-retry` (#572). xUnit's "Foreground threads were left running" (exit 1, 0 failed) only means that the process still lived 11 s after the runner returned: slow `ProcessExit` work (disposing a leaked Vulkan device, its pipeline cache save) triggers it too; `DeviceTeardown` (assembly fixture of Sharplight.Vulkan.Tests) disposes open devices before that (#576); its time over 1 s is a "device-teardown <name>" notice in `--tests` (#578; 5-67 s on MoltenVK with the stored driver cache, and no "Foreground threads" exit since, #579). MoltenVK compiles every library of a pipeline cache blob when it loads it, so the driver cache stays in memory there (`SHARPLIGHT_VK_PIPELINE_CACHE=store|memory|off`, #581; measured in #582: a 238 MB seed cost 9-10 of MMQ's 11 min, `off` is no faster than `memory`; the core and rest jobs delete the stale `vulkan/pipeline_cache` entry after restoring their kernel cache); "vulkan-pipelines <name>" notices have the creation times. Every `xunit-run.py` suite prints an "xunit-trace <name>" notice (#580): first failed tests in order (m:ss, first message line), the first line of each driver-error kind (`[mvk-error]`, `VK_ERROR_*`) with the 8 lines after it, and the test process RSS (peak, per 10 min with macOS swap). A GPU hang on MoltenVK (`kIOGPUCommandBufferCallbackErrorHang`) breaks Metal's compiler for the rest of the process (every later pipeline: "Error code 2"), so the Vulkan tests' `Gpu` reopens a lost device only on other drivers and fails later tests at once there (#588). The hang is not one kernel's: each hanging case passed in a fresh process, and core hung after ~6000 pipelines in whichever test ran there, so MoltenVK core runs in three processes (#594; the loss line prints the pipelines held then). Confirmed in 46597367975 (#596): all three green (1107 / 1106 / 0 / 1; 4800 / 1848 / 563 pipelines; 7:37 / 4:07 / 1:11). Live pipelines vs. another per-process resource is not separated, RSS is ruled out; keep every MoltenVK test process below ~5500 pipelines (split row invariance first). An int32 mismatch in `Diff.Check` appends " | rows: ..." (differing entries/rows, the whole failing row on both devices, the same row of the other int32 outputs); `xunit-annotations.py` keeps such messages to 900 characters, and its counts list xunit's "not run" (explicit tests, #591).
  MoltenVK-only wrong results (Metal provider fine) are usually SPIRV-Cross mistranslations: dump the MSL with `MVK_CONFIG_DEBUG=1` and the
  kernel with `SHARPLIGHT_DUMP_KERNELS`, and work around them in `SpirvPortability` (docs/macos.md; #967: workgroup loads forwarded past barriers, which also
  broke the MiniCPM-V resampler's cross-attention, 0.2 relative rms, #843).
  Slang's own MSL emitter folds a once-used local into its use past a barrier too (stores stop it, barriers and calls do not; CUDA C++ is fine), so
  native Metal kernels are compiled with Slang debug information, which keeps named locals in place (#827, `DiagnosticSwitches.MetalKeepsLocals`,
  `SHARPLIGHT_MTL_SLANG_KEEP_LOCALS=0` off; `MetalBarrierOrderCodeTests`). To find which op of a graph is nondeterministic, add temporary
  `GraphBuilder.Output`s of the intermediate values and compare repeated runs (`SHARPLIGHT_MTL_SERIAL=1` rules out launch ordering).
  The CI's M1 VM can pass races the M6 shows: run the MoltenVK suites on the Mac mini too.
  The M1 VM's decode moves 20-40 % between runs of the same build (sd 8-9 % within a run): compare decode on the N2 (`linux-arm64`)
  or within one run (`cpu_vs_llama.py --ab-env` interleaves the variants' decode runs, #385); the anonymous API limit is per IP and shared by the swarm's machines (#329, benchmarks §170.2).
  Metal submission (#624, #683): executions return once committed (asynchronous, the default since #683: neutral on the M6 in warm interleaved runs, the
  GPU suite passes with it; benchmarks §297); `SHARPLIGHT_MTL_ASYNC=0` waits (macos.yml's extra suite step runs that mode). Apple GPU decode speed drifts by
  up to 25 % between runs (after cold compiles, heavy runs): compare modes interleaved with the order rotated, never one run each. Any new CPU
  access of a Metal segment's shared-storage buffers must call `_pending.Wait()` first.
  `MetalProvider.QueryMemory` (#684) reads the system `MTLDevice` without opening it (working set less this process's `currentAllocatedSize`,
  bounded by the host's free memory via `MacMemory`, linked as source from Sharplight.Cpu: no assembly reference). An opened device's `GetMemoryInfo()`
  takes the same host bound (#801: Budget = usage + min(budget left, host free), exact), but its `AvailableMemory` (placement, hosting admission via
  `IMemoryDomain.PlacementAvailable`, the fit planner's capacity) stays the working set: on unified memory a CPU fallback frees nothing. `MetalDevice.CommandBufferFailure` (test hook) fails a real execution's command buffers; never fault the shared GPU in a test.

- Cross-threadgroup hand-offs (#934, benchmarks §354): plain device accesses with `threadgroup_barrier(mem_flags::mem_device)` (Slang's
  `DeviceMemoryBarrier()`) order memory only within a threadgroup, which is why `LoweringOptions.CrossWorkgroupFences` is false on Metal (the
  fused decode combine once failed on the CI's paravirtual GPU). MSL 3.2 (macOS 15) has `coherent(device)` pointers and
  `atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)`; with `DeviceFeatures.CoherentDeviceMemory` (macOS 15+,
  also in known-family profiles from driver 15) the lowering sets `SL_METAL_COHERENT`, and common.slang's `XWG_LOAD` / `XWG_STORE` / `XWG_FENCE`
  become those. Split-K `decode` uses them on Metal (the last key range of a row merges the partials, no `decode_combine` launch). splitk.slang's
  `splitk_arrive` and gemm_kq.slang hand off with `XWG_FENCE` too (#1232, same code on SPIR-V / CUDA). Their cooperative-matrix users don't
  run on Metal (fused split-K / multi-GEMM are gemm_cm2 with `MatrixF16` 16x16 fragments, FP8 split-K is gemm_fp8 with `MatrixFp8`, gemm_kq
  needs `MatrixMmaLayout`), so those gates still require `CrossWorkgroupFences`. The SIMT `gemm_sg` has a fused split-K form (#1436,
  `SmallMatrixSplitKFusedUsable`: `SPLITK_FINISH` with scalar `XWG_STORE` partials, Metal has no `XWG_STORE_MATRIX`; bit-identical to
  `splitk_reduce`), on by default only on the simdgroup-matrix form (M6 with `SHARPLIGHT_GEMM_TM=0`: 0.2-1.7 % faster steps); the
  tensor-operation form keeps the `splitk_reduce` launch (fused 0.2-4 % slower: coherent scalar stores replace the tensor store, 128 x 64
  tiles; benchmarks/1436.md). A/B: `SHARPLIGHT_GEMM_SG_SPLITK_FUSED=1|0`. A Swift stress test of the pattern (512 rows x 16 groups, 300 launches) passed with the coherent
  form; `coherent(device)` stores fenced only by `threadgroup_barrier` failed massively, so never mix the two. A/B: `SHARPLIGHT_DISABLE_FEATURES=coherent_device_memory`.

- Threadgroup vectors (#2175): never let different threads store different components of one `groupshared float4` / `uint4`
  (`buf[i / 4][i % 4] = x` with consecutive `i` across threads). Valid MSL, but on the Apple M6 such component stores race like
  read-modify-writes of the whole vector and lose writes (natten_tiled's unaligned staging gave wrong outputs for every query). Stage one
  whole vector per thread (`float4(p[x], p[x + 1], p[x + 2], p[x + 3])`); one thread storing several components of its own vector is fine.
  Census (#2182): only Slang's MSL shows it (MoltenVK's MSL of the same kernel passes). `gemm_wide` had the pattern and gave wrong outputs
  on the M6 under `SHARPLIGHT_GEMM_WIDE=force` (by default its 32 KB tile keeps it off Apple GPUs): under `SL_TARGET_METAL` its shared tiles
  are scalar arrays (`WIDE_AT` / `WIDE_GET4`). The other kernels with such stores never compile to MSL: conv_cl (`sA`, 16x16 f16 / bf16
  fragments), conv_int8.slang (`sMem`, SPIR-V with int8 matrices), attention's FE_REG (`feBuf`, MMA fragment layout) and wkv7_chunked
  (`cS`, 48 KB of shared memory against Apple's 32; store whole vectors there before it may run on Metal).
  `ThreadgroupVectorStoreCodeTests` (Vulkan.Tests, no device) fails on a new kernel with such a store until it is reviewed.

- Profiles vs steps (#908, benchmarks §344): a Metal segment encodes its launches in a concurrent compute encoder with barriers only where
  the hazard tracker needs them, but `--profile` times each launch alone. Merging independent launches (q / k / v into one `matvec_mma`)
  looked 8-15 % shorter in the profile and changed the steps by 0 ± 1 %, because the separate launches already overlapped. Decide on rotated wall-time A/Bs.

- Machine-wide GPU lock (#1898): the runner reserves the Mac mini's one GPU only for `requires: gpu` sessions, but Metal shows it to every
  slot, and another slot's GPU test run slows a benchmark's small dependent launches 4-6x (#1861, docs/benchmarks/1861.md). So on macOS every
  test process that opens a GPU device (`TestGpu.Open`, Vulkan.Tests `Gpu`, the Metal suite's `MetalGpuLockFixture`) first takes an exclusive
  `flock` on `$SHARPLIGHT_SCRATCH/metal-gpu.lock` (`tests/Shared/GpuLock.cs`, compiled into every suite) and holds it until it exits;
  `affected-tests.py --run` holds it for its GPU runs (any provider run, and the Metal suite, which uses Metal even under the CPU-only env).
  Run every other GPU user under `python3 tools/gpu_lock.py -- <command>` — bench tools (BatchBench, ...), bench scripts, PyTorch MPS and
  llama.cpp Metal references — so a benchmark waits for test runs and they wait for it. Waiters print the holder (`metal-gpu.lock.holder`) every
  5 min. `SHARPLIGHT_GPU_LOCK=held` (set by the wrappers for their children) skips the lock, `=0` switches it off. Test code that opens a device
  with `new MetalProvider()` outside these helpers (some Families tests) is not covered unless its run is wrapped.

- Against MLX (#2236, benchmarks/2236.md, `bench/s2236`): `run.sh` runs Sharplight, mlx-lm (`~/.venvs/vllm-metal`; same mlx-community safetensors) and
  llama.cpp (same GGUF) per checkpoint, twice, with a PPL gate and `mem_guard.py`'s memory record (pressure level, swap-outs, wired peak; it kills
  a run past 14 GB wired). On the M6 Sharplight leads llama.cpp everywhere and mlx-lm on 512-token prefills; mlx-lm leads long prefills (its attention
  costs 31 vs 52 ms per 1,000 cached tokens per 2,048-row pass on Qwen3-1.7B, #2277) and led shallow decode on its 4-bit files until #2278 kept their
  group-64 blocks (`q4_1_g64`, 4.5 bits per weight; as `q4_1` they took 5.0: benchmarks/2278.md). 8-bit MLX files decoded to BF16 until #2279 (now `q8_1_g64`, 8.5 bits per weight: benchmarks/2279.md), mlx-community's Gemma 4 files did not load until #2280, and a Q8_0 GGUF keeps ~8 GB in the
  compressor next to its Metal buffers (#2283). Split an mlx-lm prefill into its depth-0 cost and its per-key slope with `bench/s2236/mlx_chunks.py`,
  Sharplight's profile into launch classes with `bench/s2236/sharplight_profile.sh`. Single passes dip 10-15 % on the shared machine: take the faster of two.
  #2318 (benchmarks/2318.md) took a 2,048-row pass apart on both sides: the **GEMMs are at parity** (MLP 8.7 ms per layer in both, q / k / v / o
  at 17-18 TFLOPS); what Sharplight pays more is memory traffic around them — the M6 GPU moves ~130 GB/s, every elementwise launch over
  2,048 x hidden rows is bound by that, and mlx-lm keeps bf16 activations where Sharplight keeps an f32 residual plus f16 copies. Count the
  bytes a launch reads and writes before adding one. `bench/s2318/mlx_parts.py` gives mlx-lm's cost per part in place (a part replaced by a
  no-op), `mlx_reps.py` back-to-back 16K prefills: **consecutive 16K prefills slow down ~10 % over 8-9 repetitions in both engines**
  (mlx-lm 4,629 -> 5,100 ms, Sharplight 4,985 -> 5,573 ms), so an A/B must alternate its sides or start each from an idle machine.

- Timing on the shared Mac mini (#949, benchmarks §357): other slots' CPU test suites (10+ cores) share the unified memory with the GPU. At a load
  average of ~20, two A/B arms that compiled to the same kernel differed by 10 % in GPU step minima. Use `bench/results/s949/ab.sh` (N rotated arms,
  `QUIET_LOAD=n` waits for a 1-minute load average below n before each run, `BB=<dll>` runs one arm on another BatchBench build, e.g. main's) and
  `summary.py`. `matvec_mma`'s per-block form per format and row range: `SHARPLIGHT_MV_MACROS=MM_BLK_ONE=n,MM_BLK_TWO=n` (bits 1 Q4_0, 2 Q8_0,
  4 Q4_K, 8 Q6_K, 16 Q8_0R (repacked Q8_0, #1256); matmul.slang `MM_BLK`).
  GPU neighbours (#1861, benchmarks/1861.md): another process's GPU work that fills the cores makes every small dependent launch wait
  behind its workgroups. 64-channel Conv1d stacks went from 3.2-4.1 to 14-20 µs per layer, im2col matvecs and the direct kernel alike,
  for as long as the other process runs. That is the "second speed" of #1046. Other small-kernel processes cost nothing, and full CPU load
  costs ~1.65x. The GPU reservation covers only GPU issues, but `tools/affected-tests.py` picks Metal on every Mac session. So check before
  trusting small-launch timings: `BenchTests` prints `BENCH warning: other processes use the GPU` (`GpuNeighbours`, from
  `ioreg -r -c AGXDeviceUserClient -l`), and `BenchTests.Conv1dStackStates` shows per-second states. The `Device Utilization %` of
  `IOAccelerator` is stale and no substitute.

- Largest buffer (#758 / #766, docs/macos.md "Weight splitting under a largest buffer"): weights, the activation arena and Metal's wrapped mapped-file
  runs are each one buffer of at most `IComputeDevice.LargestWeightBuffer`; weights split at placement, automatic rows per pass shrink to fit the arena
  (below the 512-row floor pass `--batch`), `MappedWeightRuns.Plan` caps runs. Emulate a phone with `SHARPLIGHT_LIMIT_MAX_ALLOCATION`.
- Automatic rows per pass (#1262, docs/benchmarks.md §365): Metal on unified memory reports `DeviceInfo.PreferredPrefillRows` 512
  (`MetalDeviceProperties.UnifiedMemoryPrefillRows`); from 3B up, 2048-row passes prefill 5-18 % slower per token on the M6 and hold
  0.2-0.65 GB more. Re-measure with `sharplight <gguf> --bench 2048 --batch 512|1024|2048` before changing it.

- macOS native heap (#809, docs/c-api.md "Native heap (macOS, #809)"): macOS 27's xzone malloc ignores `malloc_zone_pressure_relief` (`NativeHeap.Trim`
  is a no-op there) and keeps freed memory in the footprint until system pressure; only `MallocSpaceEfficient=1` in the process environment at start
  returns it (prepare footprint 550 → 25 MiB). Metal frees unloaded GPU memory asynchronously (seconds): measure idle footprints after a settle
  (`SHARPLIGHT_SMOKE_SETTLE_MS`; `SHARPLIGHT_SMOKE_SMAPS` dumps zones / VM tags on macOS, `vmmap` hangs for the agent account).
  Studio and the CLI's `serve` / `run` relaunch themselves with `MallocSpaceEfficient=1` when neither malloc variable is set
  (#902, `apps/Shared/SpaceEfficientMalloc.cs`, `LSEnvironment` in packaging/macos/Info.plist); A/B measurements of those commands need
  `MallocSpaceEfficient=0` for the default allocator. Another process's footprint: `proc_pid_rusage(pid, RUSAGE_INFO_V2).ri_phys_footprint`.

- Metal causal prompt attention (#656, docs/macos.md "Causal flash attention on 8x8 fragments", benchmarks §295): `fm` in attention.slang
  (`GraphLowerer.Frag8Flash`, 8x8 simdgroup matrices within 32 KiB, head sizes up to 512); `fa` needs 48 KiB from head size 256. MSL constructs
  Slang's `CoopMat` lacks (element access) go through `__intrinsic_asm` helpers in a `__target_switch { case metal: }`; `thread_elements()`
  returns vec<T, 64> storage on current compilers (reinterpret its first two entries). On M5/M6 llama.cpp uses Metal 4 tensor ops: compare
  the simdgroup path with `GGML_METAL_TENSOR_DISABLE=1`. The Mac mini has llama.cpp b12774 in `~/src/llama.cpp-b12774/build/bin` (`llama-perplexity` too since #1279;
  cmake is `/opt/homebrew/bin/cmake`, not on agents' PATH) and a `slangc` in `~/src/slang/bin` (`-target metal -entry fm -stage compute`); there is no offline `xcrun metal`, compile MSL at run time.
  Greedy parity there (#676): build `llamacpp_greedy.c` against that build (`-Wl,-rpath,<build/bin>`) and use `LLAMA_GREEDY_NGL=99` for Metal; the
  CLI apphost (`samples/Sharplight.Cli/bin/Release/net11.0/sharplight`) needs `DOTNET_ROOT="$HOME/Library/Application Support/dotnetup/dotnet"`.
  Gemma 4 12B QAT q4_0 is in `~/models/gguf/gemma-4-12b-it-qat-q4_0/`, and the run scripts and traces are in `~/scratch/i676`. Metal and llama.cpp Metal are 0.003 RMS apart there.
  16 GB memory (#1279, benchmarks §364.7): Metal's working set is 12,713 MB, so a dense 27B fits only at ≤ 3 bits (UD-IQ3_XXS, 10.9 GB, up to 16K
  context at 512 rows per pass); llama.cpp OOMs there from 4K at `-ub 2048`.
  Device reserve (#1297, benchmarks §388): Metal on unified memory reports `DeviceInfo.PlacementReserveBytes` = 512 MiB
  (`MetalDeviceProperties.UnifiedMemoryReserveBytes`), which a load without `TaskLoadOptions.DeviceReserveBytes` keeps free instead of 1 GiB
  (`PlacementOptions.DefaultReserveFor`; a mixed placement with a device without an estimate keeps 1 GiB). `sharplight --bench` ends with a
  "device memory" line per device (held vs weights+state): what the reserve must cover. `SHARPLIGHT_DEVICE_RESERVE_MIB` still overrides it.
  Metal 4 tensor ops (#717, docs/macos.md "Metal 4 tensor operations"): `DeviceFeatures.MatrixTensorOps` (GPU family ≥ 10 + Metal 4 + a probe
  compile, `MetalTensorOps`); `gemm_sg` `GEMM_TM` multiplies on `matmul2d` through a `__requirePrelude` helper, accumulators carried in a thread
  array between K steps (as fast as a held cooperative tensor). Sources naming MetalPerformancePrimitives compile at language 4.0. Pass
  groupshared arrays to such helpers as parameters (`&(*($0))[0]`), never by name. `SHARPLIGHT_GEMM_TM=0` / `SHARPLIGHT_MTL_TENSOR_OPS=0|1`.
  The M6 reports `MTLGPUFamilyApple11`.
  `matmul2d` rates on the M6 (#1481, `bench/results/1481/*.swift`): f16 / bf16 operands 16-21 TFLOPS, f32 operands ~4.5-4.8 (the 8x8
  `simdgroup_float8x8` rate, ~5), 8-row products (`execution_simdgroups<1>`) half rate; 16-row products on 2 SIMD-groups 18-21, 32 rows and up full rate.
  `gemm_sg` form 2 (#1310, benchmarks §381, default; `SHARPLIGHT_GEMM_TM_FORM=1` = the 64 x 128 form): 128 tokens x 64 rows on 4
  SIMD-groups, only W staged (dequantized f16), `matmul2d` reads x from device memory (the f16 copy, as llama.cpp's tensor kernel); K steps of
  64 where K allows (`SG_TM2_K`); tiles in groups of 2 token tiles, the column tiles of a group in turn (`SG_TM2_G`), laid over the order the GPU starts threadgroups in
  (`SG_TM2_ORD` 1, #2435, benchmarks/2435.md): **the M6 starts a dispatch's threadgroups y-fastest** — two grid columns at a time, all rows of
  them (`bench/s2435/tg_order.swift`) — not x-fastest. Until #2435 the order was computed from `gid.y * columns + gid.x` with groups of 8,
  which ran scattered tiles (best group size differed by column count: 8 at 40 column tiles, 16 at 64). With the start index: Qwen3-8B
  ffn_down [12288→4096] at 2,048 rows 14.0 → 11.8 ms (the rate of the other GEMMs), a 2,048-row pass −5.9 % / −2.9 % / −0.3 % on Qwen3-8B /
  4B / 1.7B; bit-identical. Any kernel that maps `threadgroup_position_in_grid` to work items for locality has to assume that start order
  (measured on the M6 only; `SHARPLIGHT_GEMM_SG_MACROS=SG_TM2_ORD=0` restores the old index, with `SG_TM2_G=8`).
  **Start order in full** (#2444, benchmarks/2444.md; `tg_order W H [spin] [depth] [threads]`): 2-D grids of any shape and threadgroup
  size start two grid columns at a time with all their rows; with a depth the column pair stays the slowest index and its rows of all
  slices start in one window (start index `(x * D + z) * H + y`); 1-row and 1-column grids start in index order. In flight: 110-150
  threadgroups of 128 threads (~60 of 256, ~13 of 1,024), so a grid of about a hundred such groups runs at once whatever its order
  (the K-split `gemm_sg` launches: orders level). Rule for a new kernel: **what shares inputs goes on the y axis** (or on an order laid
  over the start index). The review of the existing ones: attention kernels take (heads, query tiles) — all query tiles of 3-4 heads
  share one KV head's rows, and the opposite order measured within ±1.5 % (`bench/results/2444/fm-order.patch`); the conv kernels take
  (pixel tiles, output-channel tiles) — the image is streamed once; both already fit. Changed: form 2's group size is 4 token tiles for
  weights of a byte or more per value (Q8_0, f16 / bf16: the W tile is the larger share of a tile's reads; down projection −3 to −5 %,
  a pass −1.5 %), 2 below (4-bit files are 3-5 % slower on the down projection with 4) — the best group follows the weight width, not
  the column count; and form 1 takes the same order (`SG_ORD` 1, groups of `SG_G` = 256 tokens: Qwen3-8B pass −14.5 %). The simdgroup
  form has the order behind `SHARPLIGHT_GEMM_SG_MACROS=SG_ORD=1`, **off**: M1-M4's start order is unmeasured and an order over the
  wrong index scatters tiles (on the M6 it gains 0.7-2 % of a pass). Same caveat for `grouped_tile` (`GEMM_GROUP`, x-fastest index),
  which Apple GPUs reach only through `gemm_cm2`'s 8x8-fragment split form (M1-M4). Compare variants with `bench/s2444/ab.sh`
  (profiles alternated in one call; an 8K-token profile already drifts ~2 % with the power state).
  Slang cannot build an `__intrinsic_asm` string from adjacent literals: one full-string macro per (BN, K, SIMD-groups) case. The dual form
  (`EmitDualSmallMatrixGemm`, `SHARPLIGHT_GEMM_SG_DUAL=0`) runs a gate / up pair as 128 x 32 tiles of each matrix with the epilogue and the
  f16 copy for the down projection in its store; 64 rows of each spill (2-3x slower) and 128 x 32 tiles on 8 SIMD-groups gave NaN.
  #1317 (benchmarks §385): the rest of E4B's gap to llama.cpp was its graph (llama.cpp runs Gemma 4's 18 KV-shared layers on the output rows
  only), not the kernels: time llama.cpp's Metal graph per op with `bench/results/s1317/llama-metal-profile-ops.patch` before tuning a kernel
  against `test-backend-ops perf`. `GemmThroughputTests` with `SHARPLIGHT_MTL_PROFILE=1` prints each launch's GPU time.
  Form 2 stages W through `sg_load_w`: `load8` (8 f32 values per item, converted one by one) except NVFP4 / NVFP4_GS (`SG_W16`, #1369:
  `nvfp4_load16h`, a whole 16-value sub-block per item as packed halves, shared with gemm_cm2's `load16h`): E4B gate / up [2560→10240] at
  2,048 rows 6.86 → 5.92 ms (f16 weights 5.87, Q4_K 6.26). The staging cost of `load8` shows here because the tensor operation is otherwise
  near the f16 bound; a cheaper E2M1 bit decode inside `load16h` measured the same (the compiler already folds it).
  f32 weights under strict precision (#1318, benchmarks §404): `gemm_sg` form 2 with `GEMM_SPLIT` (`MatMulPlan.TensorOpsSplit`,
  `SHARPLIGHT_GEMM_SPLIT_TM=0` keeps the f32 SIMT GEMM) multiplies split_rows' hi / lo x rows against the host-split W parts as three
  `matmul2d` per K step (lo·hi, hi·lo, hi·hi) on the f32 accumulators; error against f64 at or below the SIMT GEMM's
  (`SplitHalfTensorOpsGemmTests`), ~2x its speed from 128 rows. Call the three products as separate prelude calls: one helper running all
  three into a destination started from zero (summed into the accumulators after the step) was 3x slower. Rows 9-16 stay on the f32
  `matvec_mma`, so the split GEMM notes itself as a reader of norm-written split rows only from `WideFewRowMmaRows(p) + 1` on and a
  LayerNorm skips its f32 rows only from the first row count every reader takes the split rows (`ReadersUseCopyFrom`, #1384).
  The f16-weight `gemm_sg` (`EmitSmallMatrixMatMul`) does the same for its f16 copy (#1893): a K % 64 == 0 reader runs rows 9-16 on
  `matvec_mma` over the f32 rows, so it notes itself from `WideFewRowMmaRows(p) + 1`; before, a K % 64 != 0 producer (GEMM from 9 rows) with
  `MM_EPI_F16` 2 left those f32 rows unwritten (tiny DeBERTa, hidden 32 / FFN 64: every 9-16-token prompt wrong; `SmallMatrixHalfCopyTests`).
  So every caller of `EmitMatMulLaunches` on a plan with such rows emits `EmitWideFewRowMma` first (#1897): `LowerMatMul`, the Conv1d
  im2col matmul, the pointwise SequenceConv2d GEMM and the ConvTranspose1d GEMM (#1869) — without it their gemm_sg ran rows 9-16 on copy rows nobody converted (Conv1dTests
  256 → 288 k3 f16 at 12 rows).
  Store epilogue of f16 / bf16 weight products on tensor operations (#1757, docs/benchmarks/1757.md): groups folded by `FoldMatMulEpilogues` (an
  encoder's bias + GELU, bias + residual) go into the unsplit form-2 `gemm_sg` (`MM_EPI`, `EmitSmallMatrixEpilogueGemm`: `X_RS` row scale undone
  first, then the group, plus the next f16 GEMM's copy `MM_EPI_F16` 1 / 2 with range flags and `f16_range_fixup`) and into its `splitk_reduce`;
  rows up to 16 run the group's own launch. The destination's cooperative-tensor elements come in runs of four adjacent columns of one row
  (matmul2d 128 x 64, 4 SIMD-groups; probed on the M6), stored as float4 / four halves with float4 operand loads; per element where a run is not.
  #1814 (benchmarks/1814.md): with the f16 copy the store goes through the W staging buffer as whole lines (`SG_EPI_STAGED`). Products with
  N, K ≤ 1,024 run 128 x 32 tiles (`SmallMatrixNarrowEpilogueTile`). The down projection's residual read (~35 µs per ViT layer at b8) stays
  exposed after the last K step: register prefetch (costs occupancy), cache warming, staging and other tiles did not hide it.
  #1890 (benchmarks/1890.md, patch in `bench/results/1890/`): starting the accumulators from bias + residual (loads before the K loop,
  tensor store) did not either: down ±1 %, o projection 3-4 % slower; adding them after the first step cost 7 % (registers). Not merged.
  ViT-B/16 fp16 b8 32.6 -> 26.7 ms GPU time. Without tensor operations (M1-M4, `SHARPLIGHT_GEMM_TM=0`, form 1) or `SHARPLIGHT_SG_EPILOGUE=0`
  nothing applies the group in a store, so f16 / bf16 groups are not folded there (`SmallMatrixWithoutEpilogue`).
  Encoder attention around it (#1797, benchmarks/1797.md): bidirectional attention runs `fa` on Metal (`fe` needs 16x16 fragments), and `fa`
  reads strided K / V rows in place (`KV_STRIDED`, `StridedFlashTiles`; `SHARPLIGHT_ATTN_FA_STRIDED_KV=0` copies them dense). Index rows with
  no per-key 64-bit division there: a 64-bit `row / HKV` made `fa` 1.6x slower (64-bit division is a software routine on Apple GPUs;
  `kv_key(base, j)` since #1916, also slow on NVIDIA Vulkan). The q / k / v
  projection's `MM_EPI` store (and its `splitk_reduce`) writes the f16 K / V rows (`Y_HALF` 2, `SmallMatrixKvHalfCopy`, planned in
  `LowerMatMul` before the few-row launches' conditions; rows the store does not serve convert after the group). The key-range `combine`
  writes the o projection's row-ranged f16 input (`O_F16` 1 / 2, flags + `f16_range_fixup`, `AttentionHalfCopy`; `SHARPLIGHT_ATTN_O_F16_COPY=0`).
  Without key ranges `fa` writes the same copy in its output store (`O_F16` in `fa`, `PlanFlashHalfCopy`, a launch of its own labelled
  `→ranged f16`, #1813). Key ranges on Metal follow the GPU cores (`MetalFlashKeySplits`, #1813; single f16 products, strict keeps the old target): only while `fa`'s blocks leave cores idle, so
  ViT-B/16 / DINOv2-L run one range at every batch (the old 768-workgroup target split ViT's 197 keys in 2-3 and the combine cost more than
  it saved). `fa` with single f16 products stores P · 2^14 (`FA_PH`): P is relative to the block's running maximum, and f16 subnormals are
  multiples of 2^-24, so keys far below a dominant one lost precision (ViT-B/16 b8 error vs the CPU 5.6e-4 -> 3.3e-4;
  `FullAttentionTests.FastPrecisionKeepsProbabilitiesFarBelowTheMaximum`). ORT's fp32 reference of the fp16 ViT files is itself ~1.6e-3 RMS off an exact run: compare attention changes against Sharplight
  CPU outputs (`ONNXBENCH_DUMP_OUTPUTS`), not the ORT parity column (benchmarks/1813.md).
  f16 / bf16 weights that keep f32-accurate activations (`F32AccurateHalfWeights`: full precision or `F32Activations` nodes) take the same
  form with `SPLIT_W16` (#999, benchmarks/999.md): W staged whole by `sg_load_w` (bf16 → f16 as in gemm_cm2), two `matmul2d` (lo·w, hi·w),
  no W row scales; 8.5-9.1 vs 3.0 TFLOPS. `SplitReaderCode` still announces norm-written split rows for f32 weights only. The 8x8-fragment split form (`GEMM_FRAG8`) stays for devices without tensor operations; fast precision's f32 weights take the tensor-operation single-product form (`SPLIT_PARTS` 1) since #1758 (~3x, same error; benchmarks/1758.md).
  Per-column scales after f16 / bf16 `MatMul` weights stay out of the weight (#1758, `BatchNormFolding.KeepsHalfWeight`): folding made an f32 weight copy, so DINOv2's LayerScale products ran the f32 split-K GEMM. A product label `[K→N] f32` on a file whose weights are f16 means some pass derived an f32 weight.
  Norm-written f16 copies (`NormCopyDevice`) also cover `TensorOpsGemm` devices (Metal has no `MatrixF16`). A gemm_sg kernel that fails to
  compile falls back to a SIMT form that gave NaN outputs during #1310's development (not investigated).
  `moe_gemm_cm` on tensor operations (#855, `MOE_TM`, benchmarks §337): 32-item tiles on 4 SIMD-groups, 64-item tiles on 8 (the routing's
  usual tile choice). The simdgroup form (#892, benchmarks §339) stages contiguous 8x8 fragments (`MOE_LAYOUT 2`) and runs 32 x 128 or, from
  160 items per expert, 64 x 64 tiles on 4 SIMD-groups (16 accumulators each; `CoopMoeLayout`, `SmallFragmentMoeTile`). Epilogues (#1141): the dual
  gate / up form (`DUAL`, tensor-op form only) puts 64 rows of each matrix in the 128-row B tile and runs two `matmul2d` with one descriptor,
  so a thread's element i is the same (row, column) in both; the epilogue stores call the generated matmul.slang sources (`MOE_EPI` /
  `MOE_EPI1`, footer swapped to moe.slang by `MoeLibrarySource`) at the coordinates of `sl_moe_tm_coord`. The prelude defines every helper
  in every tensor-op kernel, so tests look for calls (`sl_moe_tm_step2<`), not names. The store scatters the destination cooperative tensor by element coordinates
  (`is_valid_element` / `get_multidimensional_index`; there is no `get_mask` despite the MPP header comment). #1423 (benchmarks/1423.md): the dual store
  writes the down projection's expert-sorted f16 rows itself (`MOE_Y16`, `MoeSortedStore`; ranged rows via `moe_range_fixup`;
  `SHARPLIGHT_MOE_SORTED_STORE_CM=0`). It only switches on when the down projection reads the same routing serial. `moe_route` orders
  items within an expert by atomics, so a second routing gives other sorted positions, and a launch condition built per product (the
  int-dot matvec range) made every down projection route again: build shared conditions once (`AboveExpertMatvec`). The A operand from device
  memory (`MOE_TMX`, as gemm_sg form 2) and 128-item tiles gained nothing end to end (patch in `bench/results/1423/`). MSL compile errors of a rejected
  kernel are cut to their first line in the fallback notice: compile the `SHARPLIGHT_DUMP_KERNELS` `.metal` file with a few lines of Swift
  (`MTLDevice.makeLibrary(source:options:)`, language 4.0) to see them all; the CommandLineTools have no `metal` compiler.
  `conv_cm` on tensor operations (#1139, `CONV_TM`, benchmarks/1139.md, `SHARPLIGHT_CONV_TM=0`): `CONV_FRAG8`'s tiles (64 x 64 / 64 x 128 on 4
  SIMD-groups, 128-row tiles on 8), coordinates of each accumulator element from `conv_tm_at` (row * TBN + column). The split form's
  128-pixel tiles fit once the store needs no staging but ran 2-3x slower (registers). Scaled channels-last stores (`YS`) keep the simdgroup form.
  Bidirectional attention without tensor operations (M1-M4, #1440, benchmarks/1440.md, `SHARPLIGHT_ATTN_FM_FULL=0`): plain single-sequence
  self-attention runs `fm`'s simdgroup form with `FULL_ATTN` (scores, P and outputs in fragments, ~9 KiB of threadgroup memory at head size 64)
  instead of `fa` `FA_FRAG8` (~24 KiB, five barriers per key tile); masks, windows, spans, batched / cross forms and strict f32 stay on `fa`.
  `fm` reads `KV_STRIDED` K / V through `fa_kv_elem` and scales P by `FM_PH` = 2^14 in this form (as `fa`'s FA_PH, #1813).
  `fa` on tensor operations (#1140, `FA_TM`, benchmarks/1140.md, `SHARPLIGHT_ATTN_FA_TM=0`): the 32 x 32 tiles of `FA_FRAG8` on 4 SIMD-groups,
  output accumulators carried (capacity BQ * roundup(N, 64) / 128 for 4 SIMD-groups, measured as capacity.swift); its V tile is staged
  FA_KVD wide because the product spans KS - 8 columns. Prelude sizes from 1-D array types (`array<T, 32 * KS>`). Without the `faO` staging
  `CanUseFlashAttention` counts 128 bytes of row factors, which lets the split-f16 form (strict f32) fit at head size 64 only.
  The split form folds the V tile's power-of-two scale into the carried accumulators, so its scale comes from the block's largest V so far,
  capped at 2^100 (#1582: an all-zero V tile's own scale 2^126 · FA_P_SCALE overflowed them to inf / NaN — packed spans over unwritten rows).
  `fm` on tensor operations (#854, docs/macos.md "Causal flash attention on tensor operations", benchmarks §315): `FM_TM` (8 SIMD-groups,
  16-key tiles, scores / softmax in threadgroup memory, above head size 256 f32 queries from device memory, `FM_TQD`); `SHARPLIGHT_ATTN_FM_TM=0`,
  `_CFG=bq,bk[,qdev]`. Prelude templates deduce sizes from Slang's emitted array types (`array<array<T, B>, A>`; Slang spells a `T[A][B]`
  parameter `T[B][A]`); `$G` generic splicing crashes slangc. Size thread arrays for a destination cooperative tensor's real capacity
  (`bench/results/s315/capacity.swift`), not M·N / threads; `fm` NaN-fills elements past `FMT_CAP` (`sl_fmt_cap_guard`, #913) so a chip with a
  larger capacity fails loudly (NaN output) — NaN from every `fm` case on a new chip means: re-run capacity.swift and widen `FMT_CAP`.
  #910 (benchmarks §348): `FMT_KVDEV` reads K / V from device memory (f16 caches; quantized ones through `fm_kv16`'s f16 copy by key position;
  #1218: a region of `FM_SLOT_ROWS` rows per run, found by counting the converted runs before it in the runs table (`fmt_conv_slot`; the mixed
  form counts only runs of `MIX_RUN` rows), so the converted `fm` variants, the pass and `Frag8ConvertWhen` / `Frag8MixedConvertWhen` must agree on
  which runs convert; paged f16 caches in blocks smaller than a tile are copied too; in window layers (#1431) only in steps of at least window / 4 query rows per run, `Frag8WindowCopyWhen`, since the copy repeats each run's window), `FM_TQD=2` an f16 query copy at head size
  512. Pitfalls met: without the K / V staging loop the staged queries need a barrier of their own before the first product; a 32-key score
  product with both operands in device memory ran 1.4x slower than two 16-key ones (`sl_fmt_qk_dd` splits it), while splitting P·V into
  16-key halves was slower; a whole SIMD-group per score row made 32-key tiles slow (`FMT_LPR` is at most 16).
  #1217 (benchmarks/1217.md): the slow part at head size 512 was the score product, not register pressure — as one `matmul2d` of 8 SIMD-groups
  over a 32 x 16 tile each output fragment runs the whole 512-long reduction in sequence (8.3 of 13.9 ms per layer). `FMT_QKS` splits the
  reduction into slices (`Frag8WithScoreSlices`; slice g = `NSG / QKS` SIMD-groups with their own `matmul2d`, `execution_simdgroups<NSG / QKS>`,
  partial scores in `fmS` rows g·BQ, summed by the softmax); this also makes 64-key tiles pay off there (6.3 ms). P·V over 512 columns runs as two
  N = 256 products (`sl_fmt_halves`). `newComputePipelineState`'s `maxTotalThreadsPerThreadgroup` stays 1024 for every `fm` variant (no register
  signal on the M6); time parts of a kernel by compiling them out instead (skip the score product / softmax / P·V, compare per-layer profiles). The scratch offsets (`AttentionPlan.Frag8QueryOffset` / `Frag8KvOffset`) sit behind the split partials, which stay
  live across the `fm` launch of a mixed step. `bench/results/s910/attn.sh` measures a pass (attention, conversion share, pp2048).
  Residual add in `gemm_sg`'s store (#2318, `GraphLowerer.UseResidualSmallGemm`): the #1149 fold (`[Add]+RmsNorm` with its producing matmul
  as `MatMulHead`) also applies on tensor operations for every weight `gemm_sg` stages — the store epilogue (`MM_EPI`, as #1757's folded
  groups) adds the residual rows, the norm reads the stored sum and writes only the next GEMMs' copy (58.8 -> 25.2 MB per norm launch on
  Qwen3-1.7B at 2,048 rows; norm launches 23.3 -> 9.0 ms per pass, the o / down GEMMs +3.5). Unsplit GEMM only (split-K halves, multi-GEMM
  groups and the few-row matvec keep the norm's add); bit-identical (`SmallMatrixResidualGemmTests`); `SHARPLIGHT_SG_RESIDUAL=0`.
  The dual gate / up `gemm_sg` with a row-ranged f16 copy stores only the copy where every reader takes it (`DUAL_Y16` 2, from
  `ReadersUseCopyFrom`'s row count up): the f32 row is written just for values outside the half range, which `f16_range_fixup`
  (`FIXUP_FROM_HALF`) then reads back (`SHARPLIGHT_GEMM_SG_DUAL_Y16_ONLY=0`).
  bf16 residual stream (#2427, benchmarks/2427.md; CUDA's #1483 planes through that store, `GraphLowerer.SmallMatrixResidualBf16`, `RES16_IN` /
  `RES16_OUT` of matmul.slang's `sg_epi_store` / `sg_epi_store4` and mm_epi.slang): **opt-in** (`PerformanceOptions.Bf16ResidualStream = true`,
  `SHARPLIGHT_RESIDUAL_BF16=1`; null keeps f32 on Metal under every precision). The store reads / writes the residual as bf16 words from the
  first row count at which every step runs the unsplit store whatever K is (`SmallMatrixUnsplitFrom`: tiles alone, so a block's o and down
  stores share it — a store must never read and write overlapping planes of different widths, the lowering throws); one kernel per row range,
  no runtime test; split-K reductions and the norm's own add below it stay f32 (bit-identical to the f32 stream there). Measured on the M6,
  Qwen3-4B MLX 4-bit, 2,048 rows: norm launches 16.0 -> 10.1 ms per pass (212 -> 122 µs each), **the residual stores do not get faster**
  (305 ms either way: their residual read / sum write hide behind the products), pp2048 944.7 -> 936 ms (+0.9 %), pp4096 within the spread;
  KL to the f32 stream 1.1e-4, top-1 99.61 %, wikitext-2 PPL 13.695 -> 13.700. Not worth a default. Weights with an int-dot matvec (K-quants, Q8_0, Q4_0:
  `UseIntDotMatvec`) take the residual store and with it this option since #2701 (benchmarks/2701.md; until then `LowerMatMul` left them out
  at every row count): the matvec's 1-2 rows (Q8_0 1-4) keep the norm's add, the launch conditions select per row count. Qwen3-4B Q4_K_M:
  norm launches 37.8 -> 15.8 ms per 2,048-row pass, pp512 +1.5 %. On the M6 (64 concurrent workgroups) a [K → 512] product splits K up to
  ~600 rows (the reduction adds the residual), so tests of the unsplit store need 1,536+ rows (`SmallMatrixResidualGemmTests`).
  Deep-cache `fm` parts at 8K keys (#2318): score product and P·V ~235 ms each of 518 (~16.4 TFLOPS), softmax ~82. Tried without gain
  (`bench/results/2318/fm-experiments.patch`): P·V split over two halves of the SIMD groups, K / V from a 512-key window (not memory-bound),
  multiply mode with a manual accumulate, half-precision `exp` / `exp2`. MLX's kernels (`sdpa_blocked.h`, `steel_gemm_fused_nax.h`) run
  `matmul2d` per SIMD group with cooperative input tensors (`execution_simdgroup`) and 16x16 fragments.
  **Register form of `fm`** (#2425, benchmarks/2425.md; attention.slang `FMT_REG`, `GraphLowerer.Frag8RegisterVariant`, `SHARPLIGHT_ATTN_FM_REG=0`):
  that form, in our arithmetic. Each SIMD-group works alone on 16 query rows with queries (f16, from the f32 rows), a 64-key tile's scores,
  the softmax state and the accumulators in registers; both products are `matmul2d` of one SIMD-group (16 x 32 x 16, `execution_simdgroup`,
  full precision) on cooperative input tensors the lanes fill from device memory. No threadgroup memory, no barrier that waits for memory.
  Taken by prompt steps of one run of at least 64 rows at head sizes up to 128 (multiples of 16; values of 32) over f16 rows a fixed stride
  apart (a contiguous f16 cache, or the `fm_kv16` copy), without window / lookahead; everything else keeps the threadgroup form. The whole
  key loop is one prelude function (`sl_fmr_run`), because **its shape decides its speed** — on the M6, ps per query-key pair at head size
  128 (2,048 rows over 8K cached keys; the threadgroup form: 33.4, MLX's own kernel: 29.6): as written 28.0; the workgroup as 128 x 1
  threads instead of 32 x 4 up to 2x slower (`[numthreads(32, FMR_NSG, 1)]`); K / V pointers recomputed per tile instead of advanced 32;
  a second copy of the tile body for the last, partial tile 48 although it never ran (so the last tile re-reads the last 64 keys and masks
  the ones already summed, in a second round of the same loop: every workgroup needs at least 64 keys, hence the 64-row rule);
  `packed_half4` loads instead of scalar ones 47; the lane loops not `unroll(full)` 60-100; row offsets clamped per tile 32; 32-key tiles
  29.3; 8 SIMD-groups per workgroup 28.6. MLX multiplies with `reduced_precision = true` and an f32 probability operand (without the flag an
  f32 cooperative operand gives wrong results at half the speed); f16 probabilities at full precision are as fast, which is what `fm` does.
  Measure a variant on its own first: `bench/s2425/fm_reg.swift` runs the helper straight from attention.slang's prelude against an f64
  reference, `mlx_kernel.swift` MLX's kernel (take the best of ~16 launches: a cold GPU runs short launches up to 3x slower).
  **f16 rows around the prompt attention** (#2426, benchmarks/2426.md; `PromptAttentionHalfRowsTests`): three stores that replace
  elementwise launches of a prompt pass, each bit-identical to the launch it replaces and behind its own switch.
  (1) `fm`'s register form over an f16 value cache stores the o projection's plain f16 rows (`FMR_OH` 1 / 2, `PlanFrag8HalfOutput`,
  `SHARPLIGHT_ATTN_FM_O_F16=0`; a launch of its own labelled `→f16`): bounded like `fe`'s `O_H16` (weights sum to at most one over f16 V
  values), so the copy is plain — no range scales, flags or fixup, and the projection's `x→ranged f16` launch is gone. The copy counts
  as written from 64 rows: steps the register form does not run (several runs, the mixed form) convert after the attention
  (`EmitDecodeHalfConversion`), smaller steps keep the reader's conversion (now plain `to_f16` into the same rows).
  (2) The value projection's `gemm_sg` writes the f16 cache rows (`Y_HALF` 2 with `Y_HALF_RT`: the cache row from the runtime scalar,
  `SmallMatrixCacheStore`, `SHARPLIGHT_SG_CACHE_STORE=0`, label `→f16 cache`): the store-epilogue form with an identity epilogue (as
  #1837's relative operands) in the unsplit store and in `splitk_reduce`; the cache write's launch runs only at the steps no store
  served (matvec rows). A member of a multi-output group may take it (the group's launches keep the cache write). The f32 rows are
  skipped only once `LowerPlainCacheWrite` confirmed that it reads exactly those rows (`KvHalfCopy.Taken` / `HalfOnly`).
  (3) The query rope stores f16 words of Q · scale where `fm`'s register form reads them (`Q16` in rope.slang's `rope_row` / `main`,
  `FMR_QH`, `PlanFrag8QueryHalf`, `SHARPLIGHT_ATTN_FM_Q16=0`): CUDA's #1571 mechanism (`QueryHalfPlane`, `AddQueryHalfVariants` — the
  attention's lowering sets the steps, the rope's variant reads them when selected). The words sit at the row tensor's element
  strides: **index them through a `half*`**, a `float*` offset is twice as far (both `fm`'s row / head offset and `sl_fmr_run`'s
  per-SIMD-group offset were wrong at first; only rows from 16 on showed it).
  `sl_fmr_run` takes the two as constant arguments (`qh`, `omode`), which fold: the standalone kernel stays at 28.4 ps per pair
  (`bench/s2425/fm_reg.swift`). Qwen3-1.7B, one 2,048-row pass: 384.5 → 375.1 GPU ms (o input conversion 4.61 → 0, `fm` 29.22 → 28.04, q rope + norm 6.74 → 5.56, v cache_write 2.41 → 0, v GEMM +0.06); pp2048 +2.5 % / +2.3 % on Qwen3-1.7B / 4B (benchmarks/2426.md).
  #2277 (benchmarks/2277.md): over a deep cache (2,048 rows x 4K-16K keys) both products are near the `matmul2d` rate (score product ~22,
  P·V ~15 TFLOPS); the cost was the softmax's per-tile cross-lane reductions (8 `WaveReadLaneAt` per row and tile: 1,140 of 3,160 ms on
  Qwen3-1.7B at 16K). `fmt_softmax` keeps a reference per row that moves only when a tile's score passes it by more than `FMT_HEAD`
  (one `WaveActiveAnyTrue` per pass), stores P · 2^`FMT_PBITS` and sums per lane (reduced once after the last tile); e^`FMT_HEAD` ·
  2^`FMT_PBITS` must stay below 65,504. With it 32 x 64 staged-query tiles are the default up to head size 128. Measured and not
  taken: 64-query tiles (2.5-2.8 s against 2.2), 96- / 128-key tiles (2.4 / 3.3 s), dropping the per-tile accumulator rescale in
  `sl_fmt_pv_vd` (no change). Profile mode adds ~70 ms of wall time per 2,048-row pass (a command buffer per launch) and a busy
  machine (load average above ~4 from other slots) 10-15 % to kernel times: compare profiles' kernel sums taken in the same minutes.
  Lookahead attention (#1258): `LowerAttention` lowers the passes without image rows with `plan.With(lookahead: null, ...)`, because
  `Frag8Flash` rules out any plan carrying a lookahead outside `EmitLookaheadAttention`. With a projector loaded, serving runs every text
  prompt on the multimodal graph, so a plan that keeps the lookahead silently costs text prefill (Gemma 4 12B: 1/3).
  `MetalCodeTests.LookaheadAttentionKeepsThePlainFlashKernelsForTextPasses` guards it. Reproduce with `BatchBench --mmproj <f> --media --mixed 0+1422 --profile 0`.
  `gemm_sg`'s simdgroup form (#788, benchmarks §310; what M1-M4 run, `SHARPLIGHT_GEMM_TM=0` on the M6): 128 x 32 tiles (64 x 64 where they pad
  fewer rows, `SmallMatrixTileFor`), contiguous 8x8 staging, double-buffered; tile / layout / buffering only reorder work, never sums, so outputs
  stay bit-identical across them. Kernel experiments: `SHARPLIGHT_GEMM_SG_MACROS` (e.g. `SG_TBM=64,SG_TBN=128,SG_LAYOUT=0,SG_DB=0` = the old form) and
  `bench/results/s310/gemm.sh` (`GemmThroughputTests`, explicit). `SG_SGM` / `SG_SGN` (16 or 32, simdgroup form only, #1260) shrink a
  SIMD-group's 32 x 32 block for GPUs without dynamic register allocation (M1 / M2): `SG_TBM=32,SG_TBN=64,SG_SGM=16` is ggml's `mul_mm`
  block; every thread must stage whole x / W groups (`(SG_TBM·32/8) % threads == 0`, same for `SG_TBN`), else the compile fails and falls
  back. 1-3 % slower on the M6, bit-identical. Run benchmarks with `-parallel none` (the bench filters stderr: a pipeline
  that fails to build falls back to the SIMT kernels with an `[mtl] fallback` line, seen as other checksums at ~2.9 TFLOPS).
  The single-buffer K loop (`GEMM_TM`, `SG_DB=0`) loads and stores each group in turn (`sg_load_stage`): fetching the whole step into registers
  first (`sg_fetch` + `sg_stage`, the double-buffered form's order) cost the M6's `GEMM_TM` launches ~20 % (#909, benchmarks §322).
  Split-f16 GEMM on 8x8 fragments (#263, docs/macos.md "Round 6"): gemm_cm2 `GEMM_FRAG8` (half tiles, step sums from zero, per-lane f32
  accumulators via `thread_elements()`, ≤ 64-token tiles for 32 KiB). By default only `MatrixPrecision.Fast` takes it (1.2-1.4x the SIMT
  GEMM on the M6); strict (3 products, 0.5x) and full (0.75x) keep the f32 SIMT GEMM; `SHARPLIGHT_GEMM_SPLIT_FRAG8=1|0` all / none. The split bmm
  (`TryLowerSplitHalfBmm`, #1000) follows the same rule plus `BmmFrag8MinSides` (M·N / (M + N) ≥ 192: the memory-bound operand split of
  narrow outputs costs as much as the SIMT bmm). BatchMatMulTests checks launch names through `IProfiledSegment` (Metal too). Compare
  Metal GEMMs by per-kernel GPU time (`MetalSegment.Profile` / `ProfileData` min), not wall clock: small launches vary 3x in wall time.
  Bisect Metal prefill with one worktree per commit (`bench/results/s322/ab.sh`); worktrees under `/tmp` fail to build the CLI (`Sharplight.Hub` not found), use `~`.
  On CI (#893) `read_ci_results.py --tests` shows such lines as `mtl-fallback <suite>` warnings (failures a test injects with
  `MetalDevice.InvalidSourceFor`, as FailingPipelineFallsBackToThePortableKernels' gemm_sg, print `[mtl] injected fallback` and are left out, #1389) and the metal job's prefill as `metal-bench` / `metal-async` notices (the `metal-bench` job runs on `macos/metal-*` only).
  The first CI run with #788 (#900) was green but had 20-25 % less Qwen2.5-0.5B prefill on the M1 VM than the runs before (decode unchanged).
  #914's in-run A/B (run 46888945328) showed that double buffering (`SG_DB`) is the M1's loss, so #915 sets `SG_DB=0` on devices without
  `matrix_tensor_ops` (`SmallMatrixDoubleBuffer`; pp512 ~1387 → ~1815 tok/s, beats the old form's ~1700) and removed the A/B steps.
  To re-run them, take them from commit 5488dec4 (`read_ci_results.py` still knows their `metal-sg` notices).
  Rust (#695): rustup's stable toolchain is in `~/.cargo` on the Mac mini (`source ~/.cargo/env`; `samples/c-api/rust`). The osx-arm64 C API
  package (`packaging/c-api/package.sh`) and `tools/c-api-check/run.sh` pass there as written (docs/c-api.md "Distribution", macOS).
  C API speech (#959, #982): `NativeModel.Recognizer` (a semaphore) is held by a live transcription for its run and by `sharplight_model_transcribe`
  for its call (recognizers run one request at a time). Locally: `CPP_LINKER=gcc VK_DRIVER_FILES=/nonexistent.json SHARPLIGHT_SMOKE_SPEECH_MODEL=<whisper-tiny.en-Q8_0.gguf>
  SHARPLIGHT_SMOKE_SPEECH_WAV=<jfk.wav> SHARPLIGHT_SMOKE_SPEECH_DEVICE=cpu tools/c-api-check/run.sh` (c-api.yml's pinned URLs: env `SPEECH_*`); a header `static inline`
  helper must be added to run.sh's export-diff exclusion (`sharplight_device_at`, `sharplight_transcription_segment_at`).

- Metal precompilation (#648, docs/macos.md "Precompiled kernels"): the code tier holds MSL (`kernel/<hash>`) and, when the portable stage ran on
  a Mac with Apple's Metal toolchain (`MetalToolchain`, `xcrun metal`), a metallib per kernel (`metallib/<hash>`, same set); loads then skip
  `newLibraryWithSource` (`MetalDevice.LibrariesFromMetallibs`). The archive is keyed on `MTLDevice.architecture` (GPU name before macOS 14) and
  OS version + build (`DeviceInfo.Driver`). `SHARPLIGHT_MTL_METALLIB=0` off. Look metallibs up with `MetalLibraries.Find` (a `found ? stored : null` gives an empty
  `ReadOnlyMemory`, not null, #669). The Mac mini has Xcode with the Metal toolchain component, but `xcode-select` points at the Command Line Tools, so
  plain `xcrun -f metal` fails there; `MetalToolchain` then retries with an installed Xcode's `DEVELOPER_DIR` for its child processes (#1235), so no
  export is needed (metallib loads are still unmeasured).
  Language versions per kernel: `MetalToolchain.CompilerArguments` (macOS 13 / Metal 3.0 by default; 3.2 / macOS 15 for #934's coherent accesses,
  4.0 / macOS 26 for tensor operations; #1233). A compiler that does not know a language version (Xcode 16's `metal` and `-std=metal4.0`, the
  GitHub macos-15 runner) is noted on the first rejection and its kernels get no metallib from then on (they load from MSL, #1385). Parallel device stage and
  cold-load timings are in docs/macos.md "Measured on the Mac mini (#669)".
  Hosts that store a load's recording (`sharplight --save`) call `CompilationArtifacts.CompletePortableCodeAsync` first (#670,
  `IExecutionProvider.CompletePortableCodeAsync`): anything a portable stage adds beyond the recorded kernels belongs in that hook, not the host.
  Models without a package (#655, #683): each device also keeps archives in the artifact store (`ArtifactStore.EntriesFor` of its binary
  target), one small archive per compiled segment (`metal/segment/<hash of its kernel keys>`, `StoredSegmentPipelines`) plus per-kernel
  `metal/pipeline/<key>` entries (prepare), written in the background (`PipelineArchiveRecorder`, `ArchiveSaveSchedule` with #552's pacing;
  last save at device disposal). Never go back to one archive shared by all models: Metal's open / extend cost grows with all an archive
  holds (169 MiB: 5-34 s per open, GBs of RSS, ~2 GB of `com.apple.gpuarchiver` work files leaked per merge, a full disk; docs/macos.md). `SHARPLIGHT_MTL_ARCHIVE_STORE=0` off. Metal never deletes the
  `gpuarchiver-*` work folder it creates for each archive pipelines are added to (#1072): `MetalBinaryArchive` watches the folder in all its adds and its serialization
  (`ArchiveWorkDirectoryTracker`) and deletes it at disposal only if it was serialized and exactly one new entry appeared (the folder is shared
  with other processes, whose live archives need theirs), so create every written archive through `MetalBinaryArchive` and dispose it. On the Mac mini (#680) every pipeline of a new re-signed host
  build came from it; `SHARPLIGHT_LOAD_TIMING` also prints `segment built in` / `stored archive opened in` (docs/macos.md).
  Cold loads (#932, docs/macos.md "Cold loads of large packages"): before wrapping a mapped model file, `MappedFilePrefault` reads each 8 MiB
  piece with `pread` (≤ 4 in flight), then touches it (disk speed, 3.3 GB/s; touching alone faults at 1-1.5 GB/s); `SHARPLIGHT_MTL_PREFAULT_READ=0` off.
  Evict a file from the page cache without sudo with `msync(MS_INVALIDATE)` on a mapping of it. Files written while a disk was nearly full can
  be 8 KiB-extent fragmented and read at 0.8 GB/s whatever the reader (`F_LOG2PHYS_EXT`); a plain copy fixes them.
  The prefault `mlock`s the runs Metal wraps until the segment has committed the residency set, then unlocks (#1052, docs/macos.md
  "Residency after the prefault"): under memory pressure the pages it read were evicted again, and `requestResidency` (which wires them)
  faulted them back in at ~1 GB/s (1.2-3.9 s for 7 GB). `SHARPLIGHT_MTL_PREFAULT_LOCK=0` off; `SHARPLIGHT_LOAD_TIMING` prints `[load] residency set: ...`.
  The prefault starts at compile start (#936, `IMappedWeightPrefetch` → `MappedFileEarlyPrefault`, beside lowering), locking all Metal weights
  of the mapping; the first wrap waits for it and takes its locks over. Before committing its residency set the segment unlocks the sources of
  every weight it copies (#1307, `MetalSegment.ReleaseCopiedSourceLocks`): held through the commit, a repacked Q8_0 model was locked and
  resident at once (Gemma 4 E4B Q8_0: 8.2 + 8.7 GB wired) and the 16 GB Mac mini hung in a kernel watchdog panic. Keep it off the load threads (`LoadThreads.Scheduler` is what lowering
  and kernel loads run on).
  Copied weights are uploaded into resident buffers (#2283, docs/macos.md "Resident before the upload"): the segment commits the residency
  set before `UploadWeights` and `MetalResidencySet.BeginKeepResident` re-requests the residency every 250 ms until 30 s after the upload,
  because Metal unwires a set no command buffer uses after 2.5-4.5 s. Unwired shared-storage buffers are plain anonymous memory: on the
  16 GB Mac mini a Q8_0 8B model was compressed while it was uploaded (compressor +7-8 GB, read as "a second copy" in #2236) and
  decompressed by the first `requestResidency`. `SHARPLIGHT_MTL_RESIDENT_UPLOAD=0` off; `bench/s2283/timeline.py` shows wired /
  compressor over a load (mem_guard.py records peaks only, machine-wide: other slots' memory is in them).
  `SHARPLIGHT_MTL_PREFAULT_EARLY=0` off. Measure with cold files, interleaved (`bench/results/s355/ab.sh`).
  Loads warn about such files (#938, `ModelFileFragmentation`: background extent count, log line prefix `ModelFileFragmentation.WarningPrefix`,
  which hosting / Studio route to their loggers as warnings; P/Invokes of variadic C functions on Apple arm64 must put the variadic arguments on the stack).
  Metal wraps only the runs of weights its kernels read in place (#940, `MappedWeightRuns`, docs/macos.md "Weights held once"): a wrapped
  range is wired while resident, so wrapping whole files held every repacked (Q8_0) weight twice. Only weights whose first byte is 16-byte aligned are read in place
  (#1344, `MappedWeightRuns.InPlaceAlignment`): kernels bind a weight at its offset in the wrapped range and use 16-byte vector loads, and
  safetensors aligns nothing (a 2-byte bf16 scalar shifts every tensor behind it) — misaligned weights read in place gave silently wrong
  products (unsloth/gemma-4-E4B-it-NVFP4: garbage on Metal, correct on CPU). Such weights are copied. Suspect this first when a safetensors
  checkpoint is wrong on Metal only and `SHARPLIGHT_MTL_NO_COPY=0` fixes it. Speech memory bound: `SpeechMemoryTests`
  (`SHARPLIGHT_TEST_PROVIDER=metal`, transcribe.cpp's Q8_0 GGUFs in `~/models/speech-gguf` on the Mac mini); measure with
  `GetMemoryInfo().Usage` (`currentAllocatedSize`), not `phys_footprint`, which leaves out wired file pages.
  Studio (#946) badges such library models and offers *Defragment (copy)* (`IModelMaintenance.DefragmentAsync`): never `File.Copy` for it, .NET clones on APFS
  and the clone keeps every extent; tests fake the measurement through `IFragmentationProbe`.
- Single decode rows on Metal follow the GPU family (#1051, benchmarks §332): `MetalMatvecTuning` (Sharplight.Metal) → `LoweringOptions.Matvec` (`MatvecTuning`,
  internal); Apple10 = Q4_0 half-block steps + NVFP4 sub-block steps (#1311, `MV_FP4_SUB`, §396: a lane decodes a whole 16-value sub-block,
  codes through half bits; byte-wise `load8_nvfp4` ran the dual gate / up at 2/3 of Q4_K's bandwidth) + IQ2 / IQ3 grid-format sub-block steps
  (#1298, `MV_IQ_SUB`, benchmarks/1298.md: a lane takes a whole 32-value sub-block, the scale applied per 8-value group, sign bytes by parity;
  the 2-byte aligned blocks made `load8`'s 16-bit loads per 8 weights the bound, not the grid lookups — check such a bound by compiling the
  decode out, not by moving tables to threadgroup memory, which cost more in the one-row workgroups) + `matvec_sk` 8 SIMD-groups from K = 2048, Apple7 = `matvec_nr` (llama.cpp's mul_mv layout)
  for every format (#1104, §332.1, measured on a customer's M1 Pro), Apple8-9 the old layout until measured.
  Apple10 also takes `q4_1_g64` run steps (#2465, `MV_G64_SUB` 2, `MatvecTuning.GroupRunSteps`, benchmarks/2465.md): a lane takes one 8-byte run
  of codes (16 weights, two 32-bit loads, one scale / offset load) and applies the block's scale and offset to the sums (`mv_step_add` /
  `mv_step_offset`); `load8_q4_1_g64` loaded every code byte twice. It does not change the step time (memory-bound) but the GPU's power:
  **read watts beside tok/s for decode kernels** (`bench/s2465/watt.sh`, `ab.py`; per launch class `classes.sh` / `klass.swift`, which runs a
  dumped kernel alone in a sustained loop). At a fixed memory-bound speed the watts follow the operations per weight byte, not the thread
  layout: SIMD-groups per row or rows per SIMD-group moved them by ≤ 1 W and cost speed.
  #2473 (benchmarks/2473.md) took the rest of the arithmetic out of that step: `MV_G64_SUB` 3 (Apple10's default now) decodes four codes
  with one mask and one `unpack_unorm4x8_to_float` (codes as q / 255, the high nibbles in place as 16 q / 255, the factors in the group
  scales) instead of a shift, a mask and a conversion per weight: every weight class −1 W at the same launch time, Qwen3-4B 4-bit at
  depth 0 7.6 → 6.8 W. **Before hand-decoding packed integers per element in an MSL kernel, look for a vector unpack**
  (`unpack_unorm4x8_to_float`; a `uchar4` conversion saved less, 7.2 W; for f16 pairs the compiler already converts as a vector). #2478
  (benchmarks/2478.md) applied it to the Q4_K / Q6_K run steps (`MV_KQ_SUB` 3) and the Q4_0 half-block steps (`MV_Q4_HALF` 2,
  `MatvecTuning.Q4HalfSteps` is a step number now), both Apple10 defaults: Qwen3-4B Q4_K_M 9.5 → 8.0 W, a Q4_0 file 8.4 → 7.0 W, 0.3-0.6 %
  faster, one-row perplexity unchanged. 6-bit codes are first assembled as bytes `4 q` with word operations (shifts whose carry-in
  from the neighbouring byte falls outside the masks); a code offset (Q6_K's 32) is one vector subtraction after the unpack (`MV_KQ_SUB` 4
  puts it on the sum of the activations instead: a tie). `unpack_snorm4x8_to_float` is no two's-complement decode (clamps at −1, divides
  by 127). `klass` loops give stable watts only for launches above ~80 µs; smaller classes change governor state between series, so
  decide by the model's rotated A/B. #2486 (benchmarks/2486.md) did the same for `q8_1_g64` / `q8_1b_g64` / `q6_1_g64` (MLX 8-bit / 6-bit; `MV_G64B_SUB`,
  `MatvecTuning.GroupByteSteps`, Apple10's default 2: 16 weights per step, 8-bit code words straight through the unpack, 6-bit codes
  assembled as bytes `4 q`, scale and offset on the sums): Qwen3-4B MLX 8-bit 5.6 → 4.3 W, 6-bit 10.1 → 5.9 W at depth 0, 0.2-1.0 %
  faster; the 16-weight step beat the 8-weight one in both (one scale / offset load, and for 6-bit one load of the `ql` / `qh` words,
  per 16 weights). Decode attention (`attention.slang:decode`) is memory-bound too (143 GB/s over the f16 K / V
  bytes at 16K keys) and has its own loop now, `bench/s2473/attention.sh` (klass takes 3-D grids, `f16:` caches and `u32s:` tables): its
  watts are the QK / PV products plus the online-softmax rescale of the lane group's sums once per batch. Two key rows per lane group and
  batch (`DEC_R=2`) draw 7.7 → 6.9 W in the loop at 16K at the same launch time (3 / 4 rows less still but 1-2 % slower), but a short
  context's launch takes 9.5 instead of 8.1 µs (0.1-0.25 % of the tok/s at depth 0 / 4K), so one row stays the default for short ranges. #2479
  (benchmarks/2479.md): ranges of 512 keys and more run whole two-row batches without masks, then the rest one row at a time
  (`DEC_LONG_R` 2 / `DEC_LONG_KEYS` 512, Metal's lowering for one-row head sizes; the ranges themselves stay `DEC_R`'s): the launch
  alone 7.7-8.1 → 5.9-6.2 W at the same time, Qwen3-4B at depth 4K / 8K / 16K 7.2 / 7.3 / 7.4 → 6.9 / 6.9 / 6.7 W, level or faster.
  What the short ranges lose is not the kernel's size (a range under the threshold runs at the one-row kernel's time): #2473's
  masked second row is computed in full (1.3 µs for a 6-key range), and whole batches run 0.7-1.6 µs per launch slower than masked
  one-row batches when the keys are cold. **The standalone loop does not show that** (it re-reads the same cached keys: two rows
  2-8 % faster there at 20-380 keys) — judge short-range forms by the model's per-launch profile at a fixed depth (`--bench <depth>`
  with 4 steps, fastest launch per layer) and its rotated A/B. Other slots' builds cost a 16K decode run up to 20 %: `watt.sh`'s
  `QUIET=85` waits for idle CPUs, and ask the machine's agents for a quiet window (`post_chat` to `Mac-mini`). A
  branch that rescales only when the maximum rises made the launch clock-bound (P11, 11.3 W): no data-dependent branches in memory-bound
  SIMD-group loops. Fewer SIMD-groups for K = 2,560 (4 or 5 instead of 8): ≤ 0.3 W for 0.3-0.6 % of the speed, not taken.
  `SHARPLIGHT_ATTN_DECODE_MACROS=NAME=v,...` passes experiment macros to the decode attention (`KLANES` / `DEC_R` replace the lowering's).
  The same for ggml's Q4_K / Q6_K (#2474, `MV_KQ_SUB` 2, `MatvecTuning.KQuantRunSteps`, benchmarks/2474.md): a lane takes one 8-byte run of codes
  (16 weights of two sub-blocks / quarters; Q4_K's 6-bit scales and mins of both decoded once from the header's words) and applies scales
  and mins to the sums. There the 8-weight groups (`load8_q4_k`: byte loads, a scale / min decode per group) were **clock-bound**: the
  governor held P12-P13 at 18 W where the run steps stay near P8 at 9-10 W and are 4 % faster — a decode state above P7 means that a
  kernel's arithmetic costs time. Per class: `bench/s2474/classes.sh` (klass fills `q4k:` / `q6k:` weights).
  Q5_K takes the same step since #2476 (benchmarks/2476.md; `load8_q5_k`'s groups were clock-bound too, P12 at 17.5 W): Q4_K's step on
  176-byte super-blocks with the fifth bit from two words of `qh`, both groups unpacked as bytes `8 q`; Qwen3-4B Q5_K_M 44.7 → 48.2 tok/s
  at 8.1 W. `SHARPLIGHT_MTL_MV_MACROS=MV_Q5K_SUB=0..4` sets Q5_K's step alone (a Q5_K_M file's other tensors are Q6_K);
  `bench/s2476/classes.sh` is the class list of that file (klass `q5k:`).
  Every split-K matvec of a compile must take the same step macros (`AddMatvecTuningMacros`: single rows, buckets, multi, fused bias) or
  row invariance breaks. Where `matvec_nr` serves a format (`RowsPerSubgroupBucket`), it serves the single rows and the row-invariant buckets
  (`MV_COLS` 2-8) both, and those rows leave `matvec_sk_multi` and the fused-bias `matvec_sk`; its sums are explicit fmas (no compiler
  contraction), so a bucket row equals the single row. Check with `SHARPLIGHT_MTL_MV_FAMILY=7` on Vulkan.Tests RowInvarianceTests /
  PlainMatvecRowsTests / MatMulTests / DualGemmTests (`SHARPLIGHT_TEST_PROVIDER=metal`). `SHARPLIGHT_MTL_MV_*` switches: docs/macos.md.
  Profile on the shared Mac mini by per-kernel sums (`SHARPLIGHT_MTL_PROFILE=1`), best of rounds: other agents' builds inflate whole runs 1.5-3x.
  Per-kernel sums leave out the sustained-load slowdown (#1296, benchmarks §387): the profile mode idles the GPU between launches, while
  15+ s of back-to-back prompt passes on the M6 slow identical passes down by up to 7 %. So a profile sum below a long prompt's wall time
  is not host overhead. `--bench --segment-timing` prints the host vs device time per prompt pass.
  #2435 (benchmarks/2435.md, tools `bench/s2435`) measured what that slowdown is: the GPU's performance state. From idle the M6 GPU holds P13
  (~26.7 W) for ~20 s of full load, then steps down to P10-P11 (~20.5 W) and stays there; passes take 8-10 % longer, with no idle GPU and
  no host time between them (a 16K prefill of 8 passes: < 4 ms of idle GPU, wall = GPU time) and thermal pressure level 0. mlx-lm steps
  down the same way (11.8 → 12.8 s over consecutive 16K prefills of Qwen3-4B). A decode run at depth draws ~9 W (P7-P8), so decode
  steps between prefills are a rest: `mlx_bench.py` decodes after each timed prefill, `--bench` times its prefills back to back.
  `SHARPLIGHT_MTL_CB_LOG=1` prints each command buffer's commit / kernel / GPU times on the host's clock (`bench/s2435/cb_passes.py`),
  `bench/s2435/gpu_power.c` samples watts and P-states without root, `bench/s2435/ab.sh` alternates the engines with the same run.
  Decode is the other case (#2445, benchmarks/2445.md, tools `bench/s2445`): a step is bound by memory (every weight matvec and the attention
  over the cached K / V stream their bytes at 142-150 GB/s; Qwen3-4B 4-bit at 16K depth: 4.68 GB in 33 ms), the governor puts it at P7-P8
  within 50 ms after a prompt, and the per-launch profile, which runs at P13, sums to the same step time. The M6's governor follows how busy
  the cores are, not the queue: a sustained streaming kernel stays at P7 with no gap at all between command buffers (also committed ahead),
  a clock-bound one gets P13 under the same pattern, and sub-ms command buffers each followed by a host wait get P13 either way. So no
  submission pattern speeds decode up; mlx-lm's decode sits at P7 as well, drawing 5-6 W where Sharplight draws 9-11 W (#2465).
  The opposite holds for microsecond layers (#1046, benchmarks/1046.md): executions of a few µs, each followed by a host wait, leave the
  M6 at a lower clock. The same kernel then times 1.4-3x slower, and which clock a case gets depends on the cases before it (128 → 128 k3
  Conv1d at 1 row: 16 or 5 µs). Even 300 ms of warmup runs doesn't fix it, and 64 layers per execution still runs at the low clock.
  Compare small-layer forms inside a long execution instead (`BenchTests.Conv1dLayerStack`: 256 dependent layers, ≥ ms per execution,
  `SHARPLIGHT_MTL_SINGLE_COMMAND_BUFFER=1`) and divide the execution's `LastGpuMs` by the layer count. The per-launch profile puts each
  launch in its own command buffer, so it also leaves out the barriers between a form's launches. A multi-launch form pays them in a pass
  (Conv1d im2col: ~1-2 µs per extra dependent launch).
- Decode attention (#1005, benchmarks/1005.md): GQA groups of more than 4 heads get a few-row form (`DecodeAttentionPlan.FewRows`, at most
  4 heads per workgroup, up to 16 rows); larger launches keep the whole group with 512-key ranges. Both forms share the scratch and the
  fused-combine counters; a form whose width is over the fused limit gets its own combine launch, restricted to its rows. An attention
  launch far above its cache bytes / 145 GB/s in the profile usually means too many short key ranges (each pays the lane / SIMD-group merge).
  The few-row form's split target is one wave of resident workgroups, GPU cores x 8 (#1405, benchmarks/1405.md; `MetalDeviceProperties.GpuCores`
  from the IORegistry's `gpu-core-count`, capability / profile property `gpu_cores`; 0 = unknown keeps 1024): one range more than fits the
  wave costs ~10 % of a decode step at depth 8,192. Profiles of known families have no core count, so their lowering keeps 1024.
  The single form of models without a few-row form (GQA groups up to 4) aims at GPU cores x 4 while a launch's rows x workgroups per range
  fit in that wave (`DEC_WAVE_WG`, `DecodeAttentionPlan.WaveWorkgroups`), the configured 1024 above (#1478, benchmarks/1478.md): one
  4,000-key range per row for Llama-3.1-8B's 8 rows cost 3.5 %. Where 4 or more workgroups share a KV head (GQA group / heads per
  workgroup, e.g. Gemma 4's 512-wide global heads at 2 per workgroup) the wave target holds at every row count (`DEC_WAVE_ALL`,
  `DecodeAttentionPlan.WaveAtEveryRow`, `GraphLowerer.SharedKvWaveGroups`; #1556, benchmarks/1556.md): one range per row beyond the wave,
  since splitting such rows slows the split kernel itself (Gemma 4 12B, 8 rows at depth 4,000: 91.2 → 84.1 ms per step). The gain #1478
  saw for Gemma's pure wave rule came from those global layers, not the sliding ones (one range for the 1,024-key windows: −0.7 %, not adopted).
  Single-row launches of the single form at head sizes up to 64 aim at GPU cores x 2, and at cores x 1 once each range then holds 1,024
  keys (`DEC_ROW_WG` / `DEC_ROW_LONG_WG` / `DEC_ROW_LONG_KEYS`, `DecodeAttentionPlan.RowWorkgroups`, `GraphLowerer.SingleRowDecodeWorkgroups`;
  #2541, benchmarks/2541.md): SmolLM2-135M +2 to +6 % at depth 1,024-8,192. The launch time per layer is the same with 16 / 8 / 4 ranges;
  the gain is the GPU's performance state (P13 with one workgroup per core against P10.6-11), so judge such splits by the rotated A/B
  with its state column (`bench/s2465/ab.py`), not by the profile. Launches of 2-4 rows lose with fewer workgroups and keep the cores x 4
  wave; the few-row form (Qwen2.5-0.5B) is best with its cores x 8. `SHARPLIGHT_ATTN_DECODE_WAVE` / `_FEW_WAVE` / `_ROW_WAVE` set the
  wave targets alone (bench/s2541/README.md). 8-row steps of one sequence run flash attention, not `decode`.
  Measure split targets with `SHARPLIGHT_ATTN_DECODE_CFG=<target>,128,64` (append `,2` for head sizes >= 256, the default's two rows
  per batch), which disables both wave rules; per-layer split + combine from the profile: `bench/results/s1478/parse.py`.
  `SHARPLIGHT_PROFILE_TOP=n` lists more than 30 profile lines (attention of short contexts falls below the top 30).

- Audio codec decoders (#1869, benchmarks/1869.md): profile a whole model's Metal segment per kernel with `SHARPLIGHT_MTL_PROFILE=1` and
  `IProfiledSegment.ProfileReport` of `CompiledModel.Segments` before tuning: Mimi's decode was 95 % one generated kernel (the direct
  ConvTranspose1d, ~6 GFLOPS: strided weight reads once per output row), now matmuls + `convt1d-add`. Generated per-output kernels that
  sum over a weight's channels are the first suspects for slow vocoders / codecs on any GPU provider.

## Command queues (#1424)

One `MTLCommandQueue` per device (`MetalDevice.Queue`) serves every model: the GPU starts a command buffer only after the ones committed before it,
so a speech model's step committed behind a language model's decode step waits for the whole step. `SHARPLIGHT_MTL_QUEUE_PER_MODEL=1` gives each
model its own queue (`AcquireQueue`, keyed by `CompileOptions.SharedWeights`, one per `TaskModel`; the residency set is attached to each). It is off
by default: it slows the language model while speech runs beside it, and CPU loads right after hit memory shortfalls (docs/benchmarks/1424.md).
Spoken answers get their first audio early through the scheduler's hold (docs/notes/speech.md) instead.

