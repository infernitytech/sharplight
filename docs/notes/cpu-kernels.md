# CPU kernels

Agent notes moved from CLAUDE.md (#1065). CPU instruction-set tiers (`SHARPLIGHT_CPU_ISA`) and quantized matmuls on the CPU. NativeAOT instruction-set rules: native-aot.md here and docs/native-aot.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- CPU tiers: `SHARPLIGHT_CPU_ISA=scalar|v128|avx2|avx512|...` caps the kernels' tier (`CpuIsa`; `avx512` is AVX-512 *without* VNNI, the Zen 4 / 5
  default is `avx512vnni`, and the tiers' int-dot products round differently: check the CPU device's `isa` / `isa_detected` capabilities, the CLI's
  "capped by" note or `--trace`'s `devices` before calling a logit difference nondeterministic, #897); on these Zen hosts v128
  still has FMA3 and VEX encoding. To emulate a real pre-AVX x86 (unfused mul + add), run with `DOTNET_EnableAVX=0`.
  Run Sharplight.Cpu.Tests under `v128` and `scalar` too when changing CPU kernels.
  Native tiers above the managed ones (#2036): the native CPU library (`native/sharplight_cpu`) adds units .NET 11 cannot reach — SME on Apple
  M4+ (`SmeInt8`) and AMX-INT8 / AMX-BF16 on Intel Xeon 4th gen+ (Sapphire Rapids, Emerald / Granite Rapids; Linux, `AmxGemm`). They are
  not `SHARPLIGHT_CPU_ISA` tiers (the ISA cap does not turn them off; their own toggles do) and only `DynamicInt8MatMulOp` uses them so far.
  Open: AVX-512 VNNI / BF16 dots on EPYC Zen 4 / 5 are already the managed `avx512vnni` tier; SVE2 / i8mm (Graviton, Grace) are separate items.
  Paired-row kernels must sum each row exactly as their single-row form (`Simd.Dot4x2` = two `Dot4`s, `SimdDotTests`): callers pair rows and run an odd
  one alone, so a mismatch makes a row's product depend on its place in the pass (#916: split MoE banks were 1 ulp off on AVX-512 / NEON only).
  Helpers called per element / vector from an `AggressiveOptimization` kernel need `AggressiveInlining` (no PGO there, so the inliner skips
  mid-sized ones), else they are calls, into tier-0 code for a process's first few dozen runs (#884, §301.2). One `AggressiveOptimization` method with a loop per vector width (512 / 256 / 128) can also run out of the
  inline budget on the later loops: on Arm64 the 128-bit `EluOp.Apply` stayed a call into tier-0 code, Elu ~2.4x slower (#1441, benchmarks/1441.md);
  give each width its own method (`LaneUnaryLoops.Run128`, `UnaryVectorLoops.Sigmoid128`: 6.6 -> 1.5 ms per 3M floats, #1443) and check the loop with
  `DOTNET_JitDisasm='<method>'` (no `blr` in it). `tools/jit-call-audit.py` lists every optimized `Sharplight.Cpu` method that still calls vector helpers
  out of line (run Sharplight.Cpu.Tests with `DOTNET_TieredCompilation=0`; recipe in the script; clean on the M6 since #1443, benchmarks/1443.md).
  Per-ISA helpers a kernel calls (`Simd.DotNeon`, `Gemm.K6x16Neon`, ...) are `AggressiveOptimization` too: the JIT does not always inline them,
  and on their own they would start at tier 0, where every `Vector128` operation is a call (#1443). A kind with an x86 vector loop but no NEON loop falls to the scalar tail on Arm64
  (Gelu's double erf: 175 ms vs 0.8 ms per 3M floats, #1446); NEON transcendental loops end in a padded 4-lane tail (`SiluTail`, `Gelu`, `Erf`) so a
  value's bits don't depend on its position (GEMM epilogues run them per tile row). `System.Numerics.Complex` is
  `Complex<double>` in .NET 11 and its `*` is never inlined: write the product out (`FftPlan.Mul`). `DOTNET_JitDisasmSummary=1
  DOTNET_JitStdOutFile=f` lists what runs at tier 0; `DOTNET_TieredCompilation=0` shows whether a short benchmark is warm-up bound.
  `IFloatLanes.Max` is the IEEE form (`Vector256.Max`: NaN / signed-zero handling, several instructions); hot max loops use
  `MaxNative` (one `maxps`; channels-last pooling, #65 / benchmarks §153).
  Decode attention (T ≤ 2, #369 §194) splits by key range over all KV heads (`AttentionOp.Positions.cs`: contiguous `[hkv, d]` position
  rows, four positions per `Dot4x2` / `Axpy4`, one range per thread, parallel merge; `SHARPLIGHT_CPU_ATTENTION_BY_HEAD=1` = the old
  per-KV-head tasks). The single-op micro bench keeps K / V in L2 / L3; time decode attention as a model sees it (DRAM) with
  `BenchTests.AttentionThroughputLayers` (28 layers' caches).
  Tiled attention (#303, §171): prompt passes over an f16 cache convert the visible K / V rows to f32 once per pass
  (`SHARPLIGHT_CPU_NO_ATTENTION_CONVERT=1` = per task, as before); NEON runs by-lane `fmla` score / PV kernels (`AttentionOp.Neon.cs`;
  `SHARPLIGHT_CPU_ATTENTION_LANE_FMA=0` off, `=emulate` with `SHARPLIGHT_CPU_ISA=v128` runs them on x86). Bit-identical either way. On by default for every case: on
  N2 / M1 they win at T = 512 (1.3-1.8x over `=0`) and in the encoder, and tie at T = 1 (#337 table in §171).
  In `IFloatLanes` kernels write `TL.FmaBroadcast(a, p, c)`, not `TL.Fma(a, TL.Broadcast(*p), c)`: only the former folds the load into
  the FMA (`vfmadd231ps …{1to16}`); the struct broadcast costs a `vbroadcastss` per FMA (~30 % of the tiled attention kernels, #305 §176).
  At 512 bits its tasks hold up to two lane groups (32 query rows, `TwoLaneGroups`: 1.1-1.3x on Zen 5, #331 §237; 1.02-1.06x on Zen 4, §237.1; `SHARPLIGHT_CPU_ATTENTION_LANE_GROUPS=1|2`).
  Op timings of < 100 µs move ±6 % with the JIT's code placement alone; compare several process forms before believing a small-case difference.
  Softmax probabilities use `VectorExp.ExpNonPositive` (arguments ≤ 0, ≤ 3e-7 relative, about half of `Exp`'s instructions); so does SiLU
  (`UnaryVectorLoops.SiluV`: e = e^-|x|, x / (1 + e) or x e / (1 + e); #376 §193.1, ~1.9x the old `Exp` form). The SiLU op, the MoE gated
  activation and the GEMM epilogue all go through `SiluV` and must stay bit-equal: change the three loops (`Silu`, `SiluTail`, `SiluRows`) together.

- CPU quantized matmuls: with `DeviceFeatures.IntDot` (8-bit activations) `MatMulOp` runs the int-dot rows below
  `MatMulOp.IntGemmMinRows` (16 on x86, 5 on the `sdot` tile, #351 §188; `SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS`) rows and the integer GEMM (`IntGemm/`, #80, benchmarks §150: quantized activation tiles x decoded
  u8 weight panels, VNNI / pmaddubsw tiles on x86 avx512vnni .. v128, a 4x8 `sdot` tile on Arm64 `neondot` (#293, signed codes; check it on x86 with
  `SHARPLIGHT_CPU_ISA=v128 SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT=1`, an SSSE3 emulation; on CI it runs 2-2.3x the f32 GEMM's prefill, §182, and macos.yml's `int-gemm-sweep` notices time it by rows; symmetric formats store centered codes so their chunks have no offsets, Q6_K sums int32 sub-block scales per 32 values: `IntGemmChunkLayout`, `IntGemm.LayoutOf`, #343)) from there; without int-dot, on `neon` / scalar and with
  `SHARPLIGHT_CPU_INT_GEMM=0` prompt-sized matmuls take the f32 GEMM (dequantized weight panels; from `IntDotGemmMinRows` = 32 rows with int-dot). `MatMulIdOp` (MoE experts) runs
  experts with ≥ 8 items on the same integer GEMM (#224, benchmarks §162; `SHARPLIGHT_CPU_INT_GEMM_MOE_MIN_ITEMS`, `MoeIntGemmTests`: bit for bit
  equal to a plain MatMul of the expert's rows), fewer on the int-dot rows (grid formats 5-15 items on the f32 path). Both MoE paths take the rows quantized once per token (`QuantizeItems`; GEMM tiles via `IntGemm.PackQuantized`); `PackB` decodes 4 rows and interleaves them with 4x4 int32 transposes (#290, `IntGemmTests.PackBMatchesScalarInterleave` pins its bytes, `PanelPackVersusTiles` times it; benchmarks §169), full Q8_0 / Q4_K panels skip the scratch and pack straight from the blocks (`IntGemm.PackDirect.cs`, #321 §178; `SHARPLIGHT_CPU_INT_GEMM_DIRECT_PACK=0` off); the MoE GEMM threshold is 8 items on every tile (#309, §174; `MoeIntGemmTests.ItemThreshold` times both paths per item count). The GEMMs' fused epilogues run per stored tile through `OutputEpilogue.ApplyTile` (SiLU as one loop over the tile, `UnaryVectorLoops.SiluRows`, bit-identical to the per-row form; #368 §193: per-row dispatch made the gate projection 1.41x the up on Arm64; 1.06-1.10 after #376, the rest is SiLU's own arithmetic, §193.2). `IntGemmTests.MicroKernel` (`SHARPLIGHT_BENCH=1`) times the tile; random bytes in its float areas are denormals. `SHARPLIGHT_CPU_PROFILE=1`
  prints separate decode (T=1) and prefill (T>1) op tables; `=min` prints per-op minima (in an LLM `--bench` these are decode-step times).
  Decode-sized rows use `IntDot.FusedDot` (decode in registers, no scratch row) where `HasFusedDot`: AVX2 grid formats / MXFP4 / Q4_K / Q6_K;
  Arm64 `neon` / `neondot` Q8_0 / Q4_0 / Q5_0 / Q4_K / Q6_K (#302, `IntDot.FusedNeon.cs`) and Q4_1 / Q5_1 / Q5_K / IQ4_NL / IQ4_XS (#328,
  `IntDot.FusedNeonExt.cs`: 32-value formats through `ISdotBlock32`, mins from the activation group sums; MLX group-64 `Q4_1_G64` (#2353, `DotQ4_1G64Sdot`: two `Q4_1SdotBlock` runs per 64-value block under the head's scale / offset, bit for bit q4_1's dot of the same values, `IntDotSdotTests.Q4_1G64MatchesQ4_1`), IQ4 codebook by `IntDot.Lookup16` = `tbl`; generic over `IIntDotSdotOps`; on x86 run them with
  `SHARPLIGHT_CPU_ISA=v128 SHARPLIGHT_CPU_INT_DOT_EMULATE_SDOT=1`, and `IntDotSdotTests` calls the SSSE3 emulation directly; Q5_0's fifth bit comes from the register form `Q5SpreadCompare` on the `sdot`
  forms and the 2 KiB offset table `Q5SpreadTable` on `neon` (#326 / #342 §181.1: each the faster one there on the N2 and the M1);
  Q5_1's by the same rule (#348 §184.2: `neondot` cmtst 1.06-1.08x on the M1 in three runs, 0.90-1.04x on the N2; #396 had it on the table from N2 data alone); `SHARPLIGHT_CPU_Q5_SPREAD=table|cmtst` forces one
  for both (one- and two-row dots alike)).
  `IntDot.FusedDot2` (two rows per activation pass, bit-identical to two `FusedDot`s; AVX2 Q4_K / Q6_K, every sdot format) drives
  `MatMulOp`'s decode rows in pairs on the sdot tiers only (#327 §183: off on AVX2, where the 8-thread decode is memory bound and the
  lm_head was slower; on Arm64 only the `IntDot.PrefersFusedDot2` formats, i.e. not `neon`-tier Q5_0 / Q5_1 nor Q5_1 on the table spread, slower in pairs on the N2, #344 §183.1; Q5_1 with the cmtst spread (`neondot` default) pairs again, N2 1.02-1.06x / M1 1.16-1.21x, #350 / #550 §184.4; decode tok/s gains nothing from pairs on the N2, unresolved on the noisy M1 VM, #349 §183.2; `SHARPLIGHT_CPU_INT_DOT_ROW_PAIRS=0/1` overrides) and `MatMulIdOp`'s single MoE items at K ≤ 512 (`PrefersFusedDot2` formats).
  The generic `v128` tier without SSSE3 (WebAssembly; no .NET 11 x86 host, whose baseline is x86-64-v2 and which ignores
  `DOTNET_EnableSSSE3=0`) runs the same sdot kernels on `IntDotSdotV128` (#2124: even / odd bytes sign-extended by shifts, `PackedSimd.Dot`
  / SSE2 `pmaddwd`; `IntDotSdotTests` form `v128`), with `Vec128.FusedMultiplyAdd` instead of `Vector128.FusedMultiplyAdd` in those kernels
  (f64x2 on WebAssembly, correctly rounded: `Vec128FmaTests`) and int-dot rows only up to 4 rows (`MatMulOp.IntDotMaxRows`,
  `SHARPLIGHT_CPU_INT_DOT_MAX_ROWS`). On Mono WebAssembly AOT use `PackedSimd` for shifts and FMAs in hot loops (benchmarks/2124.md).
  `SHARPLIGHT_CPU_INT_DOT_EXCLUDE=<regex>` keeps f32 activations for matmuls whose weight name matches, for bisecting int-dot drift.
  Int-dot logits drift about 0.09 RMS from f32 on Raon-1-mini, which is less than llama.cpp CPU's own q8_K drift (0.115; #125). A CPU-only flip at a
  margin below ~0.3 is a near tie, not a bug. To compare runtimes on one history, the CLI `--trace` takes `SHARPLIGHT_TRACE_IDS=<id,...>`
  (teacher forcing) and `SHARPLIGHT_TRACE_LOGITS=<file>` (raw f32 logits of every step); `tools/parity/step_logits.py` compares them with
  `llamacpp_greedy.c`'s logits JSON.

- Dynamic int8 products (#1714, benchmarks/1714.md; onnx.md "Dynamic int8 files"): `DynamicInt8MatMulOp` packs f32 rows straight into integer GEMM
  tiles as DynamicQuantizeLinear codes u - 128 (`IntGemm.PackDynamic`, activation scale 1, exact group sums) against Q8_0 weights of block scale 1
  and adds (128 - z') · Σw per column; it needs `IntGemm.ExactProducts` (VNNI / Arm64 `sdot`): `pmaddubsw` pairs saturate on -128 · -128 and the
  SSSE3 `sdot` emulation negates -128, so those tiers keep the decomposed graph. Whole-tensor Reduce max / min: `MinMaxOp` (parallel; a max and a
  min of one tensor in one pass) — `ReduceOp` gives a reduction to one value a single thread.
  Static int8 QDQ products (#1794, benchmarks/1794.md) run on the same op: `MatMul(Clip(Round(Div(x, s)), -128, 127), W₈)` (what Core
  `QuantizedProducts` leaves) is planned by `PlanStaticInt8` (no zero point, offset 128, `FixedShift` 128: no correction term), so the codes
  are computed while packing (exact, activation scale 1) instead of three f32 passes plus `MatMulOp`'s per-block requantization of the f32
  codes (which was not exact). The store also takes the file's output QDQ: `Mul(Clip(Round(Div(v, q)), lo, hi), q)` after the column
  scale (`RequantChain`; per Slice of a merged q / k / v product, `SliceRequants` when the scale covers the whole product, or `SliceScales`
  with `requant`), then bias / residual / activation. Unlike the dynamic form it runs on **every** integer tile: without
  `IntGemm.ExactProducts` the code -128 is packed as -127 (`PackDynamic`'s `lowCounts`) and `CorrectLowCodes` subtracts that code's weight
  column from the sums afterwards (rows with one are scanned again; ViT-B/16 has ≤ 8 such rows of 1,576 per product). Bit-equal to the
  graph without integer dots (`StaticInt8MatMulTests`). Fake-quant chains no product absorbs (`Clip(Round(Div(x, s)))[ · d]`, e.g. the
  patch embedding's) run as one `FakeQuantOp` pass. `SHARPLIGHT_CPU_STATIC_INT8=0` / `SHARPLIGHT_CPU_FAKE_QUANT=0` off. Not covered: clip bounds
  other than [-128, 127], codes reaching the product through views (patch rows).
  Whole-chunk sums (#1802, benchmarks/1802.md): weight block scales and activation scale are all 1 there, so the op's tile sums each `KC`
  (512) chunk in int32 and converts once (`IntGemm.Panels.WholeChunk`: `Groups = 1`, `Group = kc`, the weight chunk's first group's
  multipliers / offsets; activation tiles packed by `PackDynamic` with group `KC` carry one scale / sum per chunk) — the generic kernels
  run unchanged. Exact: |u · q| ≤ 255 · 128 over 512 values stays below 2^24 even as a float. ~1.2x per product on Zen 3 `pmaddubsw`;
  `IntGemmWholeChunkTests` pins the extremes. `SHARPLIGHT_CPU_INT8_WHOLE_CHUNK=0` off.

- Accelerate GEMM on Apple silicon (#1764, benchmarks/1764.md): on macOS with `hw.optional.arm.FEAT_SME` (M4 and later) `MatMulOp`'s f32 GEMM
  path calls Accelerate's `cblas_sgemm` (`AppleBlas`, `MatMulOp.Accelerate.cs`; LibraryImport of the system framework, AOT-safe) instead of the
  NEON tile: one call on the calling thread runs on the SME unit at ~1.4-1.6 TF/s (the NEON GEMM on all 12 M6 cores: ~0.6). f32 weights take it
  from `AccelerateF32MinRows` (32) rows and are read in place there; 8-31 rows stay on the NEON GEMM with its prepacked copy (Accelerate runs on
  1-2 threads and loses while the product streams the weight; §1764.4). Other formats take it from `GemmMinRows` (8) and are decoded to an f32
  copy once when static and ≤ `PrepackMaxBytes`, else 8 MB row chunks per run. **Memory**: that f32 copy stays allocated, so every static
  f16 / bf16 matrix under 64 MB costs 3x its size after the first GEMM-sized run (an f32 weight that runs both small and large products keeps
  the NEON packed copy, 2x). Two concurrent calls per product by default (column halves). The epilogue is a parallel pass afterwards. Outputs are bit-identical to the NEON GEMM (both sum in-order FMA chains over K;
  `AppleBlasTests` pins it and row-count invariance). `SHARPLIGHT_CPU_ACCELERATE=0|1` off / on for any macOS (M1-M3 AMX: unmeasured),
  `SHARPLIGHT_CPU_ACCELERATE_SPLIT=n` concurrent calls per product (default 2), `SHARPLIGHT_CPU_ACCELERATE_MIN_ROWS=n` the f32 threshold. ORT 1.32's CPU EP on the M6 runs KleidiAI SME kernels
  (`kai_run_*_sme` under `ArmKleidiAI::MlasGemmBatch`, macOS `sample`), not Accelerate. Accelerate's sgemm is single-threaded (user time =
  wall time); two concurrent calls add ~10-30 %, more add nothing.
  `BatchMatMulOp`, `ChannelsLastConvOp`, `ConvOp` (NCHW) and `Conv1dOp` (im2col GEMM path) take Accelerate too (#1796, benchmarks/1796.md;
  `*.Accelerate.cs`, shared call splitting in `AppleBlasProduct`). Bit-identical to their NEON paths (`AcceleratedProductsTests` compiles each
  case with and without): cblas with beta = 1 continues each output's FMA chain from the value in C, so the convs fill C with the bias and
  accumulate (the NEON tiles start their chains at the bias), and Conv1d adds its bias afterwards as its NEON path does. Pitfalls found:
  (1) Accelerate takes another, not in-order kernel for calls under 16 rows or columns or tiny ones; `AppleBlas.InOrder` (m, n ≥ 16,
  m·n·k ≥ 32768) gates every call, and blocks / chunks are split evenly (`AppleBlasProduct.EvenBlock`) so no remainder block falls below it.
  (2) cblas **exits the process** (`cblas_xerbla`) on a leading dimension below the row length, so overlapping im2col rows (Conv1d stride
  < kernel) cannot be read in place; `AppleBlas.Gemm` checks and throws. (3) alpha is applied to the finished sum, so `BatchMatMulOp` takes
  Accelerate only for alpha 1 or a power of two (its NEON path scales A first). (4) Two concurrent calls only beat the NEON tiles on all
  cores for wide products: convs take Accelerate where `AppleBlas.Pays` (≥ 32 outputs and K · outputs ≥ 8192); 16-output convs and 1x1
  64 -> 64 lost up to 1.8x per conv in YOLO26n. Channels-last convs run as a pipeline of 8 MB blocks (GEMM of block s beside the im2col gather
  of s + 1 and the epilogue of s - 1); 2 MB blocks were 1.3x slower. NCHW convs read in place (1x1) run one whole (image, group) product per
  call; splitting one such product by columns was 3x slower. **Memory**: those convs keep a dense f32 weight copy beside the NEON packed one
  (2x conv weights). Still on NEON: Winograd (x86 only), depthwise convs.
  Prompt attention (#1887, benchmarks/1887.md, `AttentionOp.Accelerate.cs`): tiled attention passes (`InitTiled`'s plain cases minus DeBERTa /
  T5 position biases) of ≥ `AccelerateMinRows` (128) query rows per sequence run per (sequence, query head, block of ≤ 256 rows) task:
  S = scale · Q·Kᵀ (cblas, K read in place; f16 caches through the tiled pass's f32 copy), a two-pass softmax per row over its visible keys
  (mask, causal / window / packed spans, sinks; `ExpNonPositive`), O = P·V into the output rows, then each row × 1 / sum. Each task runs its
  two calls and its softmax on one thread; the softmax (~0.4 ns per score on one M6 core) costs as much as the two SME calls, so the SME unit
  only stays busy with several tasks at once: one thread per two tasks (up to all) beat 2 / 6 / 12 fixed threads or tied at every measured
  shape (2 threads lost to the tiled kernel everywhere). Profile name `Attention.accelerate`. Not bit-identical to the tiled kernel (online
  vs two-pass softmax; `AcceleratedAttentionTests` checks both against the reference). Scratch: a grow-only 4 MB score block
  (`ThreadScratch.Worker`) per thread that runs tasks. Toggles `SHARPLIGHT_CPU_ACCELERATE_ATTENTION=0|1`, `_MIN_ROWS=n`, `_CALLS=n`.
  64-128 rows tie the tiled kernel; decode (≤ 2 rows) stays on the row kernel. Packed spans: tasks split at the sequence boundaries (rows
  sharing one first key row) so each block scores its own sequence's keys only, and the pass takes the path only when sequences of
  ≥ `AccelerateMinRows` cover ≥ 3/4 of its rows; packed batches of short sequences stay tiled (a per-batch threshold scoring the union of
  a block's key ranges made them 2.4-3.2x slower, benchmarks/1887.md §1887.1b).
  Integer GEMM beside Accelerate (#1795, benchmarks/1795.md, `MatMulOp.Hybrid.cs`): integer-GEMM products (Q8_0 / qdq, Q4_0, K-quants) of static
  weights from `IntGemmAccelerateMinRows` (64) rows give their first `IntGemmAccelerateShare` (40) % of columns to one `cblas_sgemm` call on
  a decoded f32 copy of those weight rows (item 0 of the loop; that thread then claims `sdot` tasks like the others, through an `Interlocked`
  counter), the other cores run the `sdot` tiles on the rest: 1.2-1.5x per product on the M6 (Q8_0 1576x768x3072 3.19 -> 2.16 ms). The share
  is fixed by N, never balanced at run time, so which columns are f32-exact never depends on timing; those columns are more accurate than the
  int8 ones (no activation quantization), the others are bit for bit the plain integer GEMM's (`HybridIntGemmTests`). Below 64 rows the
  product stays on the tiles alone (hybrid slower at 16-48 rows). **Memory**: the copies (4 bytes per value of the share) count against a
  process-wide budget (`IntGemmAccelerateMemoryBytes`, 1 GiB, `SHARPLIGHT_CPU_INT_GEMM_ACCELERATE_MEMORY_MB`); products beyond it run on the
  tiles alone. Measured alternatives (C prototype `bench/arm64/int8_gemm/int8_gemm.c`): i8mm `smmla` is no faster than `sdot` on the M6
  (same MACs per cycle), and .NET 11 exposes neither i8mm nor SME; the managed 4x8 `sdot` tile is at the C 8x8 tile's speed (~2.4 TOP/s for
  Q8_0 on all cores); SME `smopa` reaches ~4 TOP/s on raw int8 but loses most of it to the per-32-value rescaling of Q8_0 (ZA read-outs).
  The whole product on Accelerate (`SHARPLIGHT_CPU_ACCELERATE_INT=1`) ties the tiles at 1,576 rows and loses below.
  `DynamicInt8MatMulOp` (static int8 QDQ and dynamic int8 products) takes the same share (#1812, benchmarks/1812.md,
  `DynamicInt8MatMulOp.Accelerate.cs`; same toggles, budget and 64 rows; 30 % below `SmallRowsBelow` = 1,024 rows, a prefix of the 40 %
  copy: with #1802's whole-chunk tiles 40 % lost to 30 % at 128-788 rows). `IntGemm.PackDynamic(codesF32)` also writes the packed
  activation codes as floats into a [M, K] `ThreadScratch.CallerOperand` buffer, and the weight's first rows are decoded once to their int8
  codes as floats. Unlike `MatMulOp`'s share, its columns are **bit-equal** to the integer tiles': products of the codes are exact in f32,
  and so are their sums below 2^24 (the tiles sum each 512-value chunk in int32, #1802, and add the chunks in f32). `HybridIntGemmTests.Static_int8_share_columns_equal_the_integer_tiles`
  pins this. `Finish` (scale, requantization, bias) and the epilogue of the share's columns run as a parallel pass after the GEMMs. Running
  them as tasks beside the integer tiles measured no faster and stalled. Only on tiers with exact products (no low-code correction).
  **Memory**: the activation scratch is grow-only per calling thread, 4 bytes per value of the largest such product's input (DINOv2-L batch 32,
  8,224 x 1,024: 34 MB; an int8 fc2 with K = 4,096 would take 135 MB), beside the weight copies under the budget.
  ViT-B/16 / DINOv2-L int8-qdq at batch 8 / 32 run 1.06-1.35x faster than without the share; without it, #1794's fused store had only
  matched the old `MatMulOp` + hybrid lowering on the M6. Open: ViT-B/16 batch 1 (197 rows) was slower end to end in 2 of 3 noisy passes.

- Native SME int8 kernel (#1803, benchmarks/1803.md): Sharplight.Cpu's only native dependency, `native/sharplight_cpu` (one C file,
  `libsharplight_cpu.dylib`, osx-arm64 only), because .NET 11 has no SME (or i8mm) intrinsics. `slcpu_sme_gemm_s8`: `svmopa_za32_s8` on four
  16x16 int32 ZA tiles (32x32 outputs per K step of 4), int32 sums over all of K, converted to f32 once; one `__arm_locally_streaming` entry per
  call (all its column panels and row blocks); ~4.4 TOP/s from one thread on the M6. Operands packed [rows / 32][K / 4][32][4] int8: the weight
  prefix once per op (`SmeInt8.PackB`, int8, no f32 copy, not under the hybrid copy budget), the activation codes by `IntGemm.PackDynamic(smeA)`
  while it packs the tiles. Built with `-mcpu=apple-m1+sme` (M1 baseline outside the kernel; never `-march=armv9.2-a`, Apple cores SIGILL on
  non-streaming SVE). The csproj builds it on macOS hosts (`BuildSharplightCpuNative`, Inputs/Outputs, a failed build only prints a message);
  native.yml's macos job builds it for the packages made on Linux (`native-cpu-osx` artifact into `native/sharplight_cpu/out/`); packed as
  `runtimes/osx-arm64/native/`, flat next to the output in osx-arm64 builds / publishes (NativeAOT, the C API package lists it in package.sh).
  `SmeInt8` loads it with `NativeLibrary.TryLoad` + `GetExport` function pointers (no import resolver), checks FEAT_SME, ABI version and 64-byte
  streaming vectors; anything missing = managed kernels. Use: `DynamicInt8MatMulOp.Native.cs` (since #2036; was `.Sme.cs`) replaces the Accelerate share (above) where it is
  available: from 32 rows the first 65 % of the columns (multiple of 32) are one SME call while the other cores run the `sdot` tiles
  (`SHARPLIGHT_CPU_INT8_SME_SHARE` / `_MIN_ROWS` / `_CALLS`; 2 calls and 55-75 % measured, 65 % / 1 call best or tied). Products 1.3-2.4x the
  tiles alone, 1.3-1.7x the Accelerate share (1.1-1.5x end to end). Bit-equal to the tiles while partial sums stay below 2^24 (`SmeInt8Tests`, `NativeInt8ShareTests`). Q8_0 `MatMulOp`
  products with real per-32 scales stay on NEON / Accelerate: per-group ZA read-outs lose SME's advantage (benchmarks/1795.md §1795.1).

- Native AMX kernels (#2036): `native/sharplight_cpu/src/amx.c`, `libsharplight_cpu.so` (linux-x64; the same library name and ABI as the
  SME dylib, each platform builds its one C file). `slcpu_amx_gemm_s8` (`tdpbssd`) / `slcpu_amx_gemm_bf16` (`tdpbf16ps`): tmm0-3 are four
  16x16 accumulators (32x32 outputs), tmm4-5 two A tiles (16 rows x 64 bytes), tmm6-7 two B tiles; per 32-column panel pair every 32-row
  block of A over all of K, int8 sums converted to f32 once. Layouts: A row-major [rows rounded to 32][kp] (kp = K rounded to 64 int8 / 32
  bf16, zero tail; `AmxGemm.PackRowS8` writes one row, so a 32-row block starts at row · kp), B per 16-column panel [kp / 4][16][4] int8 or
  [kp / 2][16][2] bf16 (VNNI quads / pairs: one contiguous 1 KB tile per K step). Linux grants the 8 KB tile state only on request:
  `slcpu_amx_init` = `arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)` once per process (`AmxGemm`'s static constructor; process-wide,
  covers threads started later); `slcpu_amx_features` checks CPUID leaf 7 (AMX-TILE / INT8 / BF16) and the OS-enabled tile state in XCR0.
  Each GEMM call runs `ldtilecfg` on the calling thread and `tilerelease` at the end. Built for `-march=x86-64-v2` with AMX only in
  `target("amx-tile,amx-int8,amx-bf16")` functions, so the library loads on every x64 CPU; gcc 11+ / clang 12+. The csproj builds it on
  Linux x64 hosts (`BuildSharplightCpuNativeLinux`; failure only prints a message), packs `runtimes/linux-x64/native/`, flat in linux-x64
  publishes; the C API package lists it (package.sh). Use: `NativeInt8` picks SME or AMX for `DynamicInt8MatMulOp.Native.cs` (formerly
  `.Sme.cs`); on AMX the share defaults to 100 % of the columns from 16 rows on every participant (column and row slices: each core has
  its own tile unit), `SHARPLIGHT_CPU_AMX=0` / `SHARPLIGHT_CPU_INT8_AMX_SHARE` / `_MIN_ROWS` / `_CALLS`. Bit-equal to the integer tiles like
  SME (`NativeInt8ShareTests`, `AmxGemmTests`). The bf16 GEMM has no caller yet (f32 / bf16 `MatMulOp` GEMMs and Q8_0 on AMX: #2389).
  **No swarm machine has AMX**: correctness is checked under Intel SDE (free download, intel.com "Software Development Emulator"),
  which emulates AMX and the `arch_prctl` permission: `SLCPU_TEST_RUNNER="sde64 -spr --" native/sharplight_cpu/build.sh linux-x64 --test`
  (also `-gnr`). .NET does not run under SDE 10.13 (even a hello-world app hangs in a futex wait at start-up; `DOTNET_EnableWriteXorExecute=0`
  / `DOTNET_TieredCompilation=0` don't help), so the managed side is tested without AMX instead: `slcpu_amx_reference_gemm_s8` is a scalar
  form of the int8 kernel on the same layouts, and `AmxReferenceScope` (tests, via `AmxGemm.UseReferenceKernel`) routes `GemmS8` to it, so
  `AmxGemmTests` (int8) and `NativeInt8ShareTests` run the AMX packing, row / column slices and offsets on every linux-x64 host with the
  library built (`amx_test` checks the reference against the scalar one too). SDE timings mean nothing; speed and the default share /
  calls / min rows are unmeasured until a real Xeon runs `amx_test` and the int8 products (#2388).

- Conv1d fusions (#1439, benchmarks/1439.md): `LowerConv1d` takes an `OutputEpilogue` (residual Add, activation) like Conv / MatMul, and on the im2col GEMM path
  (`Conv1dOp.TakesInputActivation`: static weight, ungrouped, ≥ 8 outputs, zero padding) an input activation planned before lowering
  (`PlanConvInputActivations`): an epilogue-kind unary that only this Conv1d reads and whose own input has other readers or is a Concat (so no producer epilogue
  can take it). Each row block's input rows are activated once into an op-owned scratch before packing. Mimi's graphs put the Elu after the streaming
  state window (`MimiGraph.Conv(..., elu: true)`) so the streaming and windowed forms both fuse.

## Channels-last layout planning (#1922)

`CpuCompiledSegment.ReadersTakeChannelsLast` decides a conv's output layout by following its readers through elementwise ops, channel
slices / concats and Resize to convs, pools and spatial reductions. Every op it follows must really run channels-last in the lowering,
or each region border costs a full-tensor transpose (`Copy ... cl > d`): a fused lowering of a chain the planner sees as separate
elementwise ops (as `FakeQuantOp`, which was dense-only until #1922 and cost 17 copies / 43 ms at b32 on ResNet-18 QDQ) has to take a
whole channels-last input too. `MaxLayoutDepth` (64) is a recursion guard, not a cost limit: a static QDQ CNN has 9 ops between two
convs, and the old limit of 8 kept those convs NCHW by accident (benchmarks/1922.md).

## Fake-quantization in conv epilogues (#1923)

`OutputEpilogue.Tail` (`EpilogueStage`) holds steps after the activation: fake-quantizations (`FakeQuantOp`'s arithmetic, one-element
constant s / d), Adds of computed tensors in the output's layout, scaled Adds (`y + fl(codes · d)`) and activations. Only conv callers ask
for it (`AbsorbEpilogue(..., quantTail: true)`), and every op taking such an epilogue must apply `ApplyTail` after its activation (`Apply` /
`ApplyFrom` / `ApplyTile` do; the channels-last direct, Winograd and depthwise kernels call it per stored tile). An epilogue with a tail takes no
`Shortcut`, and a tail addend pins the output to its own buffer like `Residual` (`HasResidual`). Dequantizing products `Mul(codes, d)` read
only by an Add, whose codes have other readers too, are planned as deferred (`PlanDeferredDequants`) and lowered before their Add unless a
tail took them as a scaled addend; one left over at the end of lowering throws. Bit-identity relies on each step rounding as the separate
op does (no FMA contraction, true division).

Both `FakeQuantOp` and the epilogue stages call `FakeQuantKernel` (#1928), so the arithmetic lives in one place. Its reciprocal path
(`SHARPLIGHT_CPU_FAKE_QUANT_RECIPROCAL=1`, off by default: slower than `vdivps` on Zen 5, benchmarks/1928.md) is bit-identical by the proof in
its class comment; change its thresholds (`FakeQuantKernel.Plan`) only together with that proof and `FakeQuantKernelTests`. The IEEE
`Vector*.Min` / `Max` lower to `vrangeps` + 2× `vfixupimmps` with AVX-512 (and similar sequences elsewhere) — as costly as the division
there; `vminps` / `vmaxps` (`Avx.Min` / `Max`) equal them only for NaN-free values and bounds without the -0 / +0 sign mismatch. With the
bound as the *first* operand (`vminps(hi, vmaxps(lo, k))`) a NaN k propagates like IEEE, and only lo = +0 (fixed by `+ 0`) and hi = -0 differ:
the division loops use that (#1936; ~1.55x in cache, benchmarks/1936.md). Since #1939 the clips are shared (`VectorClip.Choose(lo, hi)` once
per op / call → `ClipKind`, value-type generics `IVectorClip`: `IeeeClip`, `NativeClip`, `NativeZeroClip`, `NoClip` for (-∞, +∞)) and also used
by the channels-last conv micro-kernels' fused activation store (`Kernel8x32<TClip>` ..., K chunks before the last and Winograd take
`NoClip`), the unary Clip / HardSigmoid / HardSwish loops (`ClipLoops`) and the erf clamp; `SHARPLIGHT_CPU_NATIVE_CLIP=0` is the IEEE A/B
everywhere (benchmarks/1939.md). Never swap the operands "because max is commutative" — `VectorClipTests` (structs, loops, every micro-kernel)
and `FakeQuantKernelTests.NativeClipMatchesIeeeClip` catch it. Since #1941 `ChannelsLastDepthwiseOp` stores through `IFloatLanes.Clip<TClip>`
(the lane types map to the `IVectorClip` widths; clip chosen once per op, shown in its profile detail as `clip <kind>`; `DepthwiseClipTests`,
benchmarks/1941.md). Not converted: Elu / Celu
(±0 semantics), and the ONNX Min / Max ops (`BinaryOp`, `ReduceOp`: NaN must propagate from either operand).

## Per-run allocations (#1525)

A warm `CompiledModel.Run` on the CPU allocates ~0 B on the calling thread; `EmbeddingBufferOwnershipTests.Batch_embed_allocates_no_vectors`
(engine floor < 16 KB) and `Serving.Tests/CpuDecodeAllocationTests` (< 4 KB per decode step) guard it. Keep the run path free of LINQ,
capturing lambdas (`CpuParallel.For` bodies built per run allocate a closure + delegate each), `foreach` over `IReadOnlyList<T>` (boxes the
enumerator) and `new long[]` shape arrays. `CpuThreadPool` reuses its jobs: a job may only be `Reset` while it is unpublished and
`Users == 0` (workers `TryEnter` / `Leave`). To find new allocations: an `EventListener` on `Microsoft-Windows-DotNETRuntime` keyword 0x1
(GC) at Verbose aggregates `GCAllocationTick_V4` payloads by `TypeName` over a few hundred warm runs.

