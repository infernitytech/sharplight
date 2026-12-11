# Vulkan provider

Agent notes moved from CLAUDE.md (#1065). NVIDIA / RADV driver pitfalls (division accuracy, barriers, vector loads, large tables, memory import), Vulkan GEMM / attention variants, timing warm-up. Lowering shared with CUDA: gpu-common.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- NVIDIA Vulkan timings (#629, benchmarks §288): after ~3 s idle (a compile) the GPU is at P3 and the first ~0.2 s of steps run up to 1.7x slower. CUDA ramps
  too, less (#1316, docs/benchmarks/1316.md: P2 at once, SM boost 2,550 → ~2,800 MHz only after a few hundred ms of load, ~9 % on a 6 ms prefill). `--bench` warms up
  both for 1 s (`SHARPLIGHT_BENCH_WARMUP_MS`); other tools need enough warm-up. `SHARPLIGHT_BENCH_STEPS=1` prints the GPU time of every decode step
  and the wall / GPU ms of every timed prefill repeat in run order.
  Per-kernel tables taken while the GPU idles between short graph runs are not comparable across shapes: #1651's "bmm cliff past 31 K
  steps" (58 → 121 µs at K 482 → 498) did not reproduce at P0 (#1687, docs/benchmarks/1687.md: a smooth 32 → 33 µs). Before blaming
  loop unrolling, check `SHARPLIGHT_VK_PIPELINE_STATS=1` (the bmm's binary is 3,584 bytes / 38 registers for every K).
  Short transfer-bound graphs (#1694, docs/benchmarks/1694.md: log-mel passes) never raise an idle NVIDIA Vulkan device out of P5,
  where the SM runs at ~810 MHz and the PCIe link at Gen 2 (Gen 1 at P8). Uploads through the BAR window and downloads then run at ~3 GB/s,
  so a 10 min NeMo extraction takes 35-46 ms instead of 12 ms. A CUDA context holds P2 / Gen 4 while it lives. In a test or benchmark
  that times several cases in one process, only the first is at P0, so compare cases one per process or log
  `nvidia-smi --query-gpu=pstate,pcie.link.gen.current -lms 100`.

- Submission budget (`DeviceInfo.SubmissionBudgetMs`, `SHARPLIGHT_SUBMISSION_BUDGET_MS` / `DeviceOptions.SubmissionBudget`): 250 ms on every
  Vulkan `IntegratedGpu` (NVIDIA DGX Spark GB10, AMD / Intel integrated GPUs on Windows and Linux alike), 0 (no budget, one asynchronous submission
  per run) on discrete GPUs. `VulkanSegment.ExecuteBudgeted` splits a run into submissions of about the budget, each waited on, planned from
  per-launch GPU times:
  - The segment's first run shape (recording key) is measured: one launch, then doubling submissions while the last ran below 1/8 of the budget
    (#2870, docs/benchmarks/2870.md; one submission + fence per launch had cost Nemotron ASR's 2,679-launch encoder 1.6 s per shape here and
    put live transcription on a GB10 15-24 s behind real time).
  - Every later new shape is planned at once from the measured shape it grows least from (`ChooseReference`: a shrinking symbol counts 1; no
    symbol may grow more than 4x or from 0, else it is measured), its launch times x 1.5 x growth² (attention grows with the square of a sequence
    length), then runs as planned and the chunks' wall times rescale the estimates (`Refine`); the plan is re-recorded only if that changes its
    chunking (#2900, docs/benchmarks/2900.md). A new shape so costs one recording (3-8 ms for 1,700-3,300 launches) like on a discrete GPU, not
    a calibration (+18-28 ms here, seconds on the GB10's cores and driver before #2870). `SHARPLIGHT_VK_BUDGET_ESTIMATE=0` measures every shape.
  - A chunk that runs above twice the budget is re-estimated and split again. Plans are LRU-bounded like recordings (256).
  - Why keep 250 ms (checked in #2900): a GPU that drives a display (or shares the desktop's GPU scheduler) freezes the desktop for as long as one
    submission runs, and long ones trip watchdogs (Windows TDR 2 s by default; Linux amdgpu / i915 job timeouts reset the GPU). The engine cannot
    tell a headless GB10 from one with a desktop session, and with plans from estimates the budget now costs only one fence wait per ~250 ms of
    GPU work (runs below 250 ms are one submission, as unbudgeted), so it stays the default; a headless server may set
    `DeviceOptions.SubmissionBudget = TimeSpan.Zero` (or `SHARPLIGHT_SUBMISSION_BUDGET_MS=0`) to submit asynchronously like a discrete GPU.
  - Reproduce integrated-GPU behaviour on a discrete GPU with `SHARPLIGHT_SUBMISSION_BUDGET_MS=250`; `SHARPLIGHT_LOAD_TIMING=1` prints a
    `[load] budget plan` line per new shape (measured: submissions, wall, GPU ms; estimated: reference, factor, chunks) and one per refinement.
    `bench/NewShapeBench` times a new vs a seen input length (speech recognizers, text generators).

- Device code on NVIDIA (#1324, docs/load-times.md): the proprietary driver's VK_KHR_pipeline_binary binaries depend on the capturing
  process's shader disk cache (`~/.cache/nvidia/GLCache`): once it is large the driver adds a 2 MiB `_NVDICT_` dictionary binary to every
  pipeline and other processes reject them all (`VK_PIPELINE_COMPILE_REQUIRED`). The driver workaround `nvidia-pipeline-binaries-not-portable`
  stores the pipeline cache instead; the binary tests of `TwoStagePrecompilationTests` skip there unless `SHARPLIGHT_VK_WORKAROUNDS=0`.
  To reproduce a "new machine", point `__GL_SHADER_DISK_CACHE_PATH` at an empty directory (in-process tests can't: the capturing
  process always has its own dictionary). The device turns the driver's internal cache off where it can and our device code persists
  pipelines (`_driverCacheOff`): 15-20x faster pipeline creation from a stored pipeline cache.

- 64-bit integer division by a constant that is no power of two is a slow routine in NVIDIA's Vulkan compiler (CUDA's NVRTC
  multiplies instead): `fe`'s per-key `kv_row(base, j) / HKV` made encoder attention 2x slower than on CUDA at HKV = 6 / 12 (DINOv2-S / -B,
  ViT-B/16) but not at 16 (#1916, docs/benchmarks/1916.md). Keep 64-bit divisions out of loops (`kv_key(base, j)`: the strided K / V
  row of key j, a hoisted exact division plus j), or divide in 32 bits where the range allows. Same on Apple GPUs (docs/notes/metal.md).

- Vulkan `a / b` is only 2.5-ULP accurate (RADV, RTX 4090; the Blackwell driver happens to be exact). Where an exact
  IEEE quotient matters (index/tie math that must match the CPU), prefer computing it on the host and passing it as
  constants (nearest Resize reads `ResizeNearestTable` index arrays, #67: the `div_rn` residual fma step in
  `spatial.slang` was not enough on the RTX 4090). The integrated RADV / llvmpipe devices are handy for reproducing such driver-precision bugs
  (indices from `vulkaninfo --summary`; they can move: fedora-blackwell lists RTX PRO 6000 0, RADV 1, llvmpipe 2 as of #466).

- Don't bake large tables into kernels as `static const` arrays (macro initializer lists): NVIDIA's Vulkan compiler copies a
  dynamically indexed one into every thread's local memory, and at 16 KB per thread (T5-large's position-bias table) that
  corrupted other models' memory and lost the device (#88). Pass them as `const:` buffers (`NewBuffer(BufferKind.Weight, "const:…", init:)`).
  `SHARPLIGHT_VK_PIPELINE_STATS=1` shows each pipeline's "Local Memory Size" (the NVIDIA driver reports it plus 2^36).

- Data one workgroup writes and another workgroup of the same launch reads (fused combines / reductions): on SPIR-V `DeviceMemoryBarrier`
  and an atomic counter are not enough, plain accesses may read stale L1 lines when the pieces share a cache line (#433: wrong rows in a
  third of `CachedAttentionFewLongRows` runs on an RTX 4090). Use coherent accesses (`storeCoherent` / `loadCoherent<4, MemoryScope.Device>`) and compile the
  kernel with the macro `SL_VULKAN_MEMORY_MODEL=1` (`SlangCompiler.VulkanMemoryModelMacro`, SPIR-V only; a `[require(vk_mem_model)]` does
  not switch Slang's memory model), gated on `LoweringOptions.CrossWorkgroupFences`. Cost in `decode`, Qwen3-0.6B f16 on an RTX 4090, GPU
  ms per step at depth 300 / 3000: 1 row 1.83 -> 1.84 / 2.04 -> 2.09, 4 rows 2.16 / 3.46 -> 3.52, 16 rows unchanged (separate combine: 1.94 / 2.10).
  In kernels use common.slang's `XWG_LOAD` / `XWG_STORE` / `XWG_STORE_MATRIX` (plain without the macro) and `AddCrossWorkgroupMacros` in the
  lowering (#445, benchmarks §250: gemm_kq's K split and the fused split-K GEMMs; +0-2.5 % per Q4_K step of 9-64 rows, the split itself saves 10-16 % on Qwen3-0.6B).
  No scalar `groupshared` flags beside fp8 cooperative-matrix tiles: a 4-byte `uint` made NVIDIA Vulkan compute wrong gemm_fp8 products
  (deterministic, unaffected by coherence; #540, benchmarks §304); splitk.slang's flag is a `uint4`. Same in attention.slang's `fsel`
  (#2659): a `uint fslAny[2]` beside its f16 tiles gave NaN scores on the RTX PRO 6000 (CUDA fine); a `uint4` fixed it. Its rows form
  (#2886) has the same limit on its union bitmap: windows of 1 or 2 words (`uint fsrPre[2]`) gave wrong outputs, 4 words and up are fine
  (`FSR_WORDS` >= 4).

- Vector loads through pointers: Slang emits `*(uint4*)p` to SPIR-V with the element alignment (`Aligned 4`), and NVIDIA's Vulkan
  compiler then splits it into 4-byte loads (CUDA C++ assumes 16). In GEMM fetch paths use `LOAD16A(p)` (common.slang,
  `loadAligned<16>`) or `LOAD_U4_ALIGNED` for addresses that are 16-byte aligned (#160, benchmarks §139: Q4_K gemm_cm2 up to
  -14 % on Vulkan). The effect varies by kernel and format (gemm_cm2's `GEMM_X_ALIGN` / `GEMM_W_ALIGN`), so measure. Stores too:
  `STORE16A(p, v)` (conv_cl's 16-byte items: reduced-precision resnet50 b8 -23 % on Vulkan, #468 §265). Not everywhere: conv_cm's weight loads
  with `LOAD16A` were 3-8 % slower on Vulkan (#575 §313). Generated elementwise kernels (#2889) use `LOAD16AF` / `STORE16A` for their
  `float4` form (checked: the SPIR-V declares `Aligned 16`). Tools:
  `SHARPLIGHT_DUMP_KERNELS=dir` also writes each kernel's `.spv` (`spirv-dis`); `SHARPLIGHT_CUDA_TRACE=1` prints CUDA register
  counts; `BenchTests.MatMulPrefill` runs on both providers (`bench/results/s139/mb.sh`).
  Outside the GEMM fetch paths (#189) the matvecs (`MV`), gemm_kq (`KQ`), the skinny GEMM (`SK`), mmvq (`MQ`) and attention K / V loads
  (`ATT`) have aligned forms (`MV_U4` / `MQ_F4` / ... in common.slang, macro `SL_A16_<family>`). The lowering sets MQ and MV on devices with
  `aligned_vector_loads` (Vulkan on Blackwell and Ada, #517 / #626, benchmarks §287 / §380): Q4_K_M steps of 1-8 rows -3 to -30 %; SK for E4M3
  weights only with `aligned_skinny_loads` (Blackwell; the RTX 4090 loses 0.4-1.8 %), for MXFP4R on both (gpt-oss-20b decode -8 to -9.5 % on the
  RTX 4090, #627). SK loses 2 % on Q8_0, KQ / ATT gain nothing. The MatMulId lowering applies the same (`AlignMatMulLoads`). Stores too (#627,
  [benchmarks/627.md](../benchmarks/627.md)): `CV` (the f32 → f16 / split-f16 activation conversions of data.slang and moe_gather_x16, 8-45 %
  per kernel; set by `AlignConversion` only where x and the copy provably are 16-byte aligned) and `CH` (chunked.slang's 8-byte P stores).
  `SHARPLIGHT_ALIGNED_LOADS=MV,MQ,...` (SPIR-V / Metal only) replaces that choice, `0` turns all off.
  Check with `AlignedLoadKernelCodeTests` (no device). New such loads must be provably 16-byte aligned
  (common.slang lists what guarantees each): a wrong declaration gives wrong results on NVIDIA Vulkan. CUDA reading the address as a vector is not enough,
  check for lowering gates on `AlignedVectorAccess` (int-dot matvecs at K % 64 != 0 run on Vulkan only, `MQ_X4`).
  Vulkan device indices are not stable (fedora-blackwell's NVIDIA card was index 0 in #517, the RADV iGPU 1): pin with `VK_DRIVER_FILES`, check the `device:` line.

- Grouped MoE gemm_cm2 (Vulkan, #66, benchmarks §142): the dual gate / up launch stores the down projection's expert-sorted f16 rows
  itself (`MOE_Y16`, as CUDA's `NM_Y16`; `MoeSortedStore.Producer` covers gemm_cm2 and the native GEMM, `SHARPLIGHT_MOE_SORTED_STORE_CM2=0`
  for the old f32 store + gather). Its 128-row tile is at 255 registers: check `SHARPLIGHT_VK_PIPELINE_STATS=1` (local memory = spill)
  after touching it; extra per-thread state (scale staging, more prefetch sets) measured slower (§142.4).

- Vulkan prefill q / k / v groups with biases (bf16 / f16, #202, benchmarks §209) run one unsplit `MULTI` gemm_cm2 from a wave of tiles
  (`EmitMultiGemmDense`, `SHARPLIGHT_MULTI_GEMM_DENSE_MIN_ROWS=0` off); without biases it gained nothing in wall time: profiled launches don't
  overlap, real ones do, so A/B with `--bench`, not `SHARPLIGHT_VK_PROFILE`. A MoE block's slot sum is folded into the residual Add + RmsNorm
  that reads it (`FindSlotSumReaders`, both providers, bit-identical, `SHARPLIGHT_NO_SLOT_SUM_FOLD=1` off). MXFP4 on `gemm_nv2` is 2x slower.

- Vulkan `fe` at head size 512 (Gemma 4's global layers; FE_REG + FE_DS = 2): q8_0 and f8e4m3_b32 caches run it too (rows converted to the f16 tile,
  `SHARPLIGHT_ATTN_FE_Q8=0` for the old `fa` / per-(head, query) kernels; #198, benchmarks §146; f8e4m3_b32 since #1325, §387 — before, FP8 caches at
  512 fell to the per-(head, query) kernel and Gemma 4 E4B prefill collapsed with context). `QuantizedKvFlashPrefillTests` pins the choice. Every 512-wide form sits at 255 registers
  on NVIDIA Vulkan (192 for the query fragments and output accumulators), so changes that add live state or branch around the
  coopmat accumulators spill: 32-key tiles (`SHARPLIGHT_ATTN_FE_WIDE_KEYS=32`, K / V sharing one 48 KiB buffer) were ~5 % slower, a
  skipped rescale 1.4-5.6x slower. Cooperative-matrix-2 attention (`fc2`, `SHARPLIGHT_ATTN_CM2=1`, #208, benchmarks §149) works (paged
  caches too: one clipped tensor load per page; clip coordinates are matrix coordinates and move the slice origin) but is 3.3x (f16) /
  4.0x (q8_0) slower than `fe` on driver 610.57: even without its softmax, the driver's workgroup-scope loads and products cost 2.5x `fe`.
  Re-measure on new NVIDIA drivers before building on workgroup-scope matrices.

- Causal prompt attention on `fe` at long contexts (#1332, docs/benchmarks/1332.md): grids of few waves lose their last one when every block
  reads nearly the same keys (head size 256: 255 registers + 48.6 KB shared = 2 workgroups per SM; Qwen3.8-27B's 2,048-row pass is 768
  workgroups on 376 slots of the RTX PRO 6000). `FE_KCHUNK` (`CausalKeyRanges`) splits a block's keys into ranges of ~4,096 from n_past on
  the device (at most 4; `SHARPLIGHT_ATTN_FE_KCHUNK=0` off), and `combine` with `FE_KCHUNK` merges only the split blocks' rows. Since
  #1362 the batch decoder's runs (contiguous or paged caches; grid z = runs x ranges) and the `fe` half of mixed steps (`MIX_RUN`) split
  alike; their `combine` finds each row's block in the seq / runs tables (the mixed form skips rows of runs shorter than `MIX_RUN`), so a
  prompt's rows sum alike in the session, prompt-only and mixed steps. The partial scratch is ranges x step rows x heads x (DV + 2) f32. Check occupancy with `SHARPLIGHT_VK_PIPELINE_STATS=1` before reading a
  long-context gap as a kernel-speed gap: llama.cpp's FA (`GGML_VK_PERF_LOGGER=1`) was slower than `fe` at depth 0.

- Bidirectional (encoder) attention on `fe` (#1693, docs/benchmarks/1693.md, CUDA and Vulkan alike): 64-query blocks with 32-key tiles
  (`EncoderTiles`; f32 K / V tiles in registers made 128 x 64 one workgroup per SM), and key ranges + `combine` only while the blocks
  leave compute units idle, at least 256 keys per range. At 197-257 keys the combine cost as much as the attention. Skipping the MMAs
  of padded key fragments / row groups was slower (branches around the products). `SHARPLIGHT_ATTN_FE_ENCODER_TILES=0` restores the old form.
  The remaining gap to TensorRT's fused MHA (1.45-1.7x on the RTX 5090) is the f32 Q / K / V reads.
- Causal prefill on `fe` (#1713, docs/benchmarks/1713.md): 64 x 32 too over f16 caches (Vulkan) and f32 caches on CUDA (`CausalTiles`;
  at head size 128 both shapes sit at 255 registers, so 128 x 64 runs one 256-thread workgroup per SM and 64 x 32 runs two). Vulkan f32
  caches keep 128 x 64 (no shape won across lengths). Under strict precision f32 caches run `FA_SPLIT` in 64-row blocks regardless, and
  `SHARPLIGHT_FE_MACROS` reaches the causal `fe` of prompt steps, not the flash half of mixed steps. `SHARPLIGHT_ATTN_FE_CAUSAL_TILES=0` restores 128 x 64.
- Encoder K / V as f16 rows (#1705, docs/benchmarks/1705.md, CUDA and Vulkan): under single f16 products a fused Q / K / V projection
  whose every reader is `Attention` (through `Slice` + `Reshape` views, queries before keys / values) gets a `KvHalfCopy`
  (`GraphLowerer.AttentionKvHalf.cs`): gemm_cm2's staged split-f16 store and `splitk_reduce` write columns `Y_HALF_C0`.. as f16 rows
  (`Y_HALF` 1, or 2 = without their f32 rows once every reader took the copy; checked after lowering through `KvHalfCopy.HalfOnly`),
  matvec steps convert their rows in a launch of their own, and `PlanAttention` swaps K / V for strided f16 views (`KV_F16`,
  `StridedKvReadable` takes f16). The copy rounds as `fe`'s own f32 tile conversion, so the scores are bit-identical. Lane-per-element
  half stores in the staged store cost more than they saved (+3 µs on a 58 µs GEMM): lane pairs swap halves and store 32-bit words.
  `SHARPLIGHT_ATTN_KV_F16_COPY=0` disables it. QDQ encoders (#1940, benchmarks/1940.md): the k / v members of the Slang int8 GEMM's
  sliced store (`MM_EPI_YSPLIT`, below) get one `KvHalfCopy` each (`SlicedMemberKvHalfCopy`); the store and its `splitk_reduce` write them
  as f16 (`MM_EPI_YSPLIT_H` member bits, Params `yh0..yh2` after `y2`; `MM_EPI_YSPLIT_HO` = without their f32 rows, a second variant per
  launch chosen by `MmqEpilogueCode.HalfOnly`), the members' own launches (unserved steps) convert, and `KvHalfViews` takes K and V
  from separate copies. f32 K / V made `fe` ~1.5x slower on Vulkan (DINOv2-L QDQ 336 px 30.7 vs 20.5 µs), much less on CUDA.
- Encoder attention output as the o projection's split rows (#1712, docs/benchmarks/1712.md, CUDA and Vulkan): `PlanAttentionSplitOutput`
  (`GraphLowerer.AttentionSplitOut.cs`) gives bidirectional `fe` on the register softmax (FE_DS 1, no key ranges, DV % 32 == 0, no runs) a
  second launch with `O_SPLIT` (attention.slang; `Params.ys` is one more pointer, hence its own launch, as #1276's FP4 rows) whose epilogue
  writes `split_blocks`' rows (block-scaled with `O_SPLIT_HALVES` 1, block-split with 2) in gemm_cm2's `Y_SPLIT` mapping and rounding; the
  rows go into `_splitCopies`, so the o projection reads them with `X_BLOCKS`. The f32 launch's variants are gated off at those steps; once
  every reader takes the rows (`ReadersUseCopyFrom`, deferred) `O_SPLIT` 2 skips the f32 rows. Only where fe is selected exactly at
  `FlashRowsWhen` (the launch holds the few-row `main` forms, fe and the scalar kernel: no decode / mixed / fm / native forms) and the output
  lies in the arena (not a segment output). `SHARPLIGHT_ATTN_SPLIT_OUT=0` disables it.
- Encoder queries from the same f16 copy (#1720, docs/benchmarks/1720.md, CUDA and Vulkan): when the query columns start on a 16-column
  boundary the `KvHalfCopy` starts there (`Column0`; `KvColumn0` is the first K / V column) and `fe` reads its queries from it (`Q_F16`:
  staged as they are, `QS0` / `QS1` the copy's strides; not with `FA_SPLIT`). The query pointer differs, so `QueryHalfForms`
  (`GraphLowerer.AttentionQueryHalfCopy.cs`) moves fe — and the `O_SPLIT` / `O_Q8` forms, rebuilt through `AttentionSplitStore.FormsFor` —
  into launches of their own at fe's steps (label "f16 q"), under the same "fe exactly at `FlashRowsWhen`" rule. The store's third form
  (`Y_HALF` 2 with `Y_HALF_F32` = `Y_HALF_C0`) skips every f32 column at the steps where all query readers take the copy
  (`KvHalfCopy.QueryHalfOnly`, deferred); otherwise `Y_HALF_F32` = `KvColumn0` keeps the query columns' f32 rows. The matvec steps'
  conversion converts the query columns too (fe runs from 5 rows). `SHARPLIGHT_ATTN_Q_F16_COPY=0` disables it.

- NVIDIA Vulkan (610.57): after a refused host-memory import the next large `vkAllocateMemory` calls fail although memory is free, until a small one
  succeeds (#488, `MemoryAllocator.ClearRefusedImport`, `HostMemoryImportTests`). File mappings on btrfs are refused on fedora-blackwell, so an
  out-of-memory right after a load starts streaming is not necessarily the planner: read the heap figures in the exception.

- A submit-and-wait (`VulkanDevice.Immediate`, `SubmitAndWait`) costs ~0.7 ms of fixed latency on the RTX 4090 even for a 4 KB copy (#1496,
  docs/benchmarks/1425.md); in a per-step path submit on the device's one queue without waiting and let barriers order it (as
  `VulkanSegment.TryCopyInputFrom`). With resizable BAR, `MemoryUsage.Upload` staging is device-local video memory (the RTX 4090 offers all
  24 GB), so a copy into the upload staging is as fast as one into a device buffer.
- gemm_cm2's part-filled tile form (`GEMM_SKIP` and its deeper K split, #791) is CUDA-only (#1761, benchmarks/1761.md): on NVIDIA Vulkan
  it made a step whose last 128-row tile holds a few rows cost more than the whole tile (Qwen3.8-27B Q4_K_M, 4 decode + 128 prompt rows
  171 → 118 ms). Steps still pay a whole tile for rows past a 128-row edge (68 / 132 rows), so chunk sizes that fill tiles run cheaper.
- Int8 GEMM token tiles (`mmq.slang` `gemm_mmq`, #1739, benchmarks/1739.md): for K ≤ 1,024 (encoders) `MmqTileRowsFor` weighs 64 vs
  128-row tiles with `MmqTileCost` (waves of workgroups on `GemmWaveTiles` compute units x (fixed + K steps of the split's slice), fitted on
  the RTX 4090); fp8 and longer K keep 64 rows only up to 64. The split probe in `EmitQuantizedGemm` still covers every (height, split):
  both heights' tile counts, so the pick, are constant within each 64-row interval. Benchmark the 4090 with `--runs 3000`: OnnxBench's
  default 30 runs of a ~1 ms model never leave idle clocks (P8) and read ~4x slow.
- Int8 GEMM integer form (#1704, benchmarks/1704.md): `gemm_mmq` with `MQ_INTEGER` chains int32 MMAs over all of K for Q8_0 weights with
  `WeightInfo.UnitBlockScales` (QuantizedProducts' derived codes; the fact is not stored in packages) times integer codes
  (`GraphLowerer.MmqIntegerProduct`), on 64-column tiles (`MmqLayout(tileRows, integer)`), and applies the elementwise group after the product
  in its store (`MmqEpilogueSource`, `MM_EPI` with `MM_EPI_SCALARS` push constants instead of literals; SPIR-V only). Since #1746
  (benchmarks/1746.md) also: up to six tensors (`MaxNativeMmqEpilogueArgs`, Params e0..e5; DINOv2's layer scale), K-split launches (the
  `splitk_reduce` of the same generated source, `MmqReduceEpilogueKernel`), and products sliced into q / k / v members
  (`FindSlicedProductEpilogues` on SPIR-V, `MmqSlicedEpilogueSource`, `MM_EPI_YSPLIT`: per-member functions `mm_epi{i}` and the generated
  `MM_EPI_SPLIT_FUNCTION` dispatcher expanded after Params in mm_epi.slang; members start at multiples of the 64-column tile). The generated
  source no longer ends with the kernel include: `MmqEpilogueKernel` appends `mmq.slang`, the reduction `matmul.slang`. All `gemm_mmq` launches store column pairs as 8-byte stores (`MQ_Y_PAIRS`) on NVIDIA's 2x4 accumulator layout: the scalar
  stores were a third of the integer GEMM's time.
- Int8 GEMM split-row store (#1747, benchmarks/1747.md): when an f32-weights split-f16 GEMM reads the store epilogue's output (a QDQ file's
  unquantized MLP down projection after the GELU), `gemm_mmq` also writes it as block-split / block-scaled rows (`Y_SPLIT` 1 = with the f32
  rows, 2 = without, `Y_SPLIT_PARTS`; `MQ_YS` puts the `ys` pointer in Params for every variant of the launch) in gemm_cm2's `Y_SPLIT` mapping
  and rounding, so the reader takes `X_BLOCKS` and no `split_rows` runs (`GraphLowerer.MmqSplitStore.cs`, registered in `_splitCopies` like
  attention's `O_SPLIT`). Needs `MatrixMmaLayout` (the quad of lanes holding a block row) and even `MQ_FN`. `SHARPLIGHT_MMQ_SPLIT_STORE=0` off.
- Int8 implicit-GEMM conv on Vulkan (#1723, docs/benchmarks/1723.md, `conv_int8.slang`): the CUDA int8 conv's planning (`GraphLowerer.ConvInt8.cs`,
  docs/notes/cuda.md "Int8 implicit-GEMM conv") on SPIR-V devices with `MatrixInt8`, `SubgroupOps` and 32-lane subgroups (`ConvInt8Vulkan`:
  the int8-input producers `TryLowerElementwiseInt8` join 4 lanes by shuffles), O a multiple of 4. Same tensors, macros, kernel parameters and
  tiles (`ChooseConvInt8`; 2 x 2 fragments of 16x16x32 per subgroup), same "int8 out" / codes epilogues (generated Slang from `OpExpr`), same
  separate group launch for split batches (measured 5 µs better at ResNet-18 b1 here too). K steps of 64 values: register prefetch + two
  shared buffers, one barrier per step (2-3 steps in flight measured no faster on the RTX 4090 and spilled at 128x64). The store goes through
  shared memory as [BN][BM] int32 (pixels fast for y's f32 stores; codes [BM][BN] for 16-byte y8 stores). K split: fused (`splitk.slang`'s
  `splitk_arrive`, whole tiles [split][tiles][BN·BM] with `XWG_STORE` / `XWG_LOAD`), at least 12 steps per split (6 was slower: the hand-off
  costs more than on CUDA), none without `CrossWorkgroupFences`. `round_even` (math_ext.slang) is GLSL.std.450 `RoundEven` on SPIR-V: the
  floor / fmod formula cost ~4 µs per conv epilogue (ResNet-18 b8 0.405 → 0.344 ms).
