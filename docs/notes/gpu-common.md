# GPU lowering and kernels shared by the providers

Agent notes moved from CLAUDE.md (#1065). Rules that hold for every GPU provider: device order, row invariance (speculative decoding), split-K / split-f16, matrix precision, conv / concat / softmax / TopK lowering, recurrent-state precision, output arenas, token-id checks, the Slang session.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

Note (#1947): BatchBench, SpecBench, `InferenceEngine`, `MultiSequenceDecoder`'s engine-side scheduling and the speculators named below moved to Sharplight Server with the batching engine; their notes now live in the sharplight-server repository (docs/ there). The kernel and graph facts here still apply to the open code.

- Default devices (#407): `GetDevices()` keeps the driver's order (fedora-blackwell's Vulkan lists the RADV iGPU first), so never default to
  `GetDevices()[0]`: `DevicePreference.Order` / `Rank` puts discrete GPUs first. `DevicePool.Open(…, name)`, `SampleRuntime.GetDevice(provider, null)`,
  hosting's `gpu` / provider names / `auto` (`AutoPlacement`) and Studio's `DeviceCatalog` use it. Explicit indices, `provider:index` ids and
  `SHARPLIGHT_VK_DEVICES` keep the provider's order. RADV reports an iGPU's shared memory as device-local (here 32 of 96 GB, all "available"):
  don't rank an iGPU against a discrete GPU by memory.

- Elementwise groups join ops of one output shape only (#2771, `GroupElementwiseChains`): a chain that changes shape through a view (a
  [T, N, H] product reshaped to [T, N·H] for the Add) runs as two kernels, and a Mul + Permute + ReduceSum is three passes over the product.
  Graph builders that want one kernel keep the chain in one shape, e.g. a sum over a small axis as Σ_s Mul(Slice(a, s), Slice(b, s))
  (`HyperConnections.Mix`: 74 + 19 µs → 50 µs per mixer at 2,048 rows). An unweighted row norm read only by the next elementwise group is
  that group's head, not the tail of the group before it (`NormBelongsToNextGroup`): as a tail its output is stored and read back.

- Transposing copies (#1950): `EmitCopy` sends a same-type dense copy of a view whose unit-stride axis is not the destination's innermost axis
  (after dropping size-1 axes and merging axes both sides walk together) to `TryEmitTiledTranspose` — 32 x 32 tiles through shared memory,
  launch `<name>-tiled`, from 64K elements, 2- / 4-byte elements, static shapes. The generic copy reads such views one sector per element
  (ESMFold's [P, P, 128] permutes: 4.7 vs ~1.05 ms per launch at P = 1024). Copies whose innermost axis stays contiguous keep the generic
  (batchable) copy. `SHARPLIGHT_TILED_TRANSPOSE=0` for A/B; `TiledTransposeTests`.

- Unit order and arena (#1273): `GraphLowerer.Schedule` sorts units by dependency level so independent launches share a batch, which
  hoists every independent branch's first steps together. `PrefersGraphOrder` estimates the activation peak of both orders
  (`EstimatePeakActivations`) and keeps graph order (levels still set) when the level order's is above 2x and 256 MiB more
  (`ScheduleMemoryRatio` / `ScheduleMemorySlack`): DiNAT's chunked neighborhood attention gathered all ~20 chunks of a layer at one level
  (OneFormer DiNAT-L 640 px: 18 GB in level order vs 560 MiB, benchmarks §362). A reshape that is a copy (`LowerReshape`'s fallback) is scratch of its input's
  root (`RootScratch`), released with it; it used to stay in the arena for the whole segment (56 GB there). Graph builders that chunk work to
  bound memory can rely on graph order being kept when the chunks' sizes matter; `SHARPLIGHT_NO_SCHEDULE=1` forces graph order for A/B.
  Lowering assumes nothing about level order beyond that: code that emits a launch for several units at the last of them (multi-output
  groups, `MultiGemmGroup`: their members' own launches skip the steps the merged launch serves) must keep those units together in the
  final order — `GatherMultiGemmMembers` moves a group's later members behind its first (#1935: in graph order MusicGen stereo-medium's
  first cross-attention k / v group spanned layers 0 and 1, and layer 0 read them before the merged launch wrote them).

- Lowering cost (#1952, benchmarks/1952.md): a `GraphLowerer` question about "every node reading this value" must not scan `_seg.Nodes`
  per value — on graphs of thousands of nodes (ESMFold's 48-block trunk: 8,016) that made lowering quadratic (seconds per compile). Use
  `ReadersOfRoot(root)` (`GraphLowerer.ReaderIndex.cs`: node inputs by root in segment order, rebuilt when `_root` changes — bump
  `_rootVersion` where `_root` is written) and keep per-unit lookups indexed (`LastUseMap.EndingAt`). Some older scans over `_seg.Nodes`
  remain where they are not hot (attention / conv / bf16-plane planners). `FoldingTrunkLoweringBench` (Embeddings.Tests, explicit) times
  the trunk's lowering on a compile-only CUDA profile without a GPU.

- Reachable row counts (#1742, benchmarks/1742.md): a matmul's batches only have the row counts `GraphLowerer.ReachableRows.cs` lists
  (`RowCountsIn` / `RowsReach` / `EnumerableRowCounts`): a fixed extent one, a lone symbol (1 up to its bound) the multiples of
  `RowsPerLead` (a ViT's 197 tokens per image). Variants are compiled when `Lib` / `Compile` is called, not when selected, so a new
  launch family for a row range must check `RowsReach` before building its variants, and loops that collect tile / K-split configurations
  must iterate the reachable counts (exact) instead of probing every integer (`NativeMmqVariants`, `EmitQuantizedGemm`, `Gemm2Variants`,
  `EmitSplitKMatMul`). LLM rows (tokens, one per lead) reach every count up to the bound, so their variants stay.

- `DeviceInfo.ConcurrentWorkgroups` (#73, benchmarks §210) is derived from compute units x resident threads / 256
  (`DeviceInfo.ConcurrentWorkgroupsOf`; Vulkan NV / AMD core properties, CUDA SM attributes), 64 / 0 by device type only where the
  driver reports neither; discrete GPUs now have a nonzero hint (RTX PRO 4500: 492). Lowering rules meant for small devices must test a
  small bound (`SimtSmallDeviceWorkgroups` = 128), not "hint > 0"; A/B with `SHARPLIGHT_CONCURRENT_WORKGROUPS=0` (old discrete default).
  Conv tiles on large devices: §239 (#427). A/B at b1: warm both arms up and swap their order (a cold compile leaves the GPU in P5: up to 4x slower).

- `MatrixPrecision.Full` (`TaskLoadOptions` / `CompileOptions.MatrixPrecision`; toggle `SHARPLIGHT_MATRIX_PRECISION=full`, #76, benchmarks §208): f16 / bf16 weights keep f32-accurate activations (split-f16
  GEMM with whole weights, `SPLIT_W16`, or the f32 kernels). A new kernel that reads a plain f16 copy of x for a matmul on 16-bit weights
  must gate on `CoopUsable` / `LibraryGemmUsable` / `MoeTensorCoreGemm` or `FullPrecisionWeights(type)` (`SplitHalfGemmTests.FullPrecision*`).
  Matmuls marked `f32_activations` on 16-bit weights (#420, §222) take the same split form (`F32AccurateHalfWeights(n, type)`); CUDA's
  library / native f16 GEMM still serves them from its row threshold by intent (row-ranged f16 copy), `SplitHalfGemmTests.MarkedHalfWeights`;
  Vulkan has no such fallback: the split form at prompt-sized rows, f32 kernels for matvec rows / `SmallCoopGrid` / K not in 32-blocks (Z-Image F16 passes -28..-34 %, §222.1).
  MoE models (#1445, benchmarks/1445.md): `Strict`'s f16-rounded inputs on 16-bit weights are harmless for dense models (KL ~5e-6 vs float32)
  but change ~5 % of the top-k expert choices of a BF16 MoE model, whichever product's input is rounded (router, experts or dense
  projections alike), so KL ends at ~1e-3; the f16 KV cache alone gives ~4e-4 (Full's residual). Float32-grade MoE runs need Full + an f32
  KV cache (3.3x prefill: Full's expert products take `moe_gemm`'s f32 SIMT form). Bisect such gaps with `bench/results/s1445/sim_rounding.py`
  (transformers in exact f32 on one GPU, f16 rounding per product group) before suspecting a kernel.

- conv_cl inputs (#575, benchmarks §313): a value read by conv_cl gets its channels-last 16-bit form (plain `YS_PLAIN`, or the scaled
  form's `YS` + exponents) from its producer's store (conv_cl / conv_cm / conv_dw / pool / Resize, `ScaledOutputFor`), and concatenation parts
  are written into their channel ranges. A staging launch (`conv_cl_stage`) per conv cost reduced precision ~20 % on NVIDIA Vulkan. A new
  producer kernel of such inputs takes the `YS` macros (conv_epilogue.slang / conv_ys.slang); `SHARPLIGHT_CONV_CL_SHARED=0` /
  `SHARPLIGHT_CONV_CL_SCALED_SHARED=0` stage per conv for A/B.
- Time-major sequence convs on the matmul kernels: dense Conv1d as im2col + GEMM (#939 / #985 / #1045 / #1860 row bounds,
  `Conv1dGemmRows`), pointwise SequenceConv2d as transposes around a GEMM (#1420), dense ConvTranspose1d of a constant kernel as a GEMM
  into Z [T, O·K] through the host-transposed [O·K, C] kernel + the `convt1d-add` overlap-add (#1869, benchmarks/1869.md,
  `ConvTranspose1dGemm`; `SHARPLIGHT_CONVT1D_GEMM=0`). The generated direct kernels stay for grouped / small ones only.
- conv_cl tiles (#906, benchmarks/906.md): the plain form shrinks its tile while the grid stays under `TargetWorkgroups` (64 → 32
  pixels, then 2 → 1 subgroup rows) and takes 32-value K steps below a quarter of it, so K splits (the 64-value steps need K >= 512
  to split at all). The scaled form keeps its own rule (FragN / WarpsM whole). `SHARPLIGHT_CONV_CL_TILE` overrides both for sweeps
  (`bench/results/s906/sweep.sh` prints per-launch times side by side); `SHARPLIGHT_CONV_CL_SMALL_TILES=0` restores the old tiles.

- 16-bit recurrent states (`AdapterOptions.RecurrentStateType`, `MatrixPrecision.Reduced` (`--matrix-precision reduced`) → bf16): `GatedDeltaRule`, `SelectiveScan` and
  `Wkv6/7` keep f32 math and round the state after every token (`state16.slang` on the GPU, `RecurrentState16` on the CPU; the
  chunked delta rule and the chunked Mamba-2 SSD scan after every 64-row chunk, #11 / #114, the chunked Wkv7 after every 32-row chunk, #161). Keep that rule in new recurrence kernels: it makes outputs independent of how
  rows are batched, which speculative verification and prefix-cache snapshots rely on.
  Conv windows (#2313): `CausalConv1d` takes an f32, f16 or bf16 window (`STATE_FMT` in recurrent.slang). The windows of language-model
  layers declare the load's type (`RecurrentStates.ConvWindow(..., type)`; #2407, #2455): gated delta rule layers (Qwen35Adapter, GatedDeltaNetAttention,
  ChannelDeltaAttention), Mamba-1 / Mamba-2 / PLaMo-2, ShortConv (LFM2), HybridAdapter's key / value, output and CCA convolutions and the block-residual decoder / gated-sink windows (Inkling 2;
  the per-token-taps form is a one-hot `CausalConv1d` over (K − 1)·C channels, so its lag rows are rounded and the current row is not). Still f32,
  both by measurement: the RWKV token shift (`RwkvTokenShift`: a one-row copy, benchmarks/2407.md) and StripedHyena's short-filter / FIR windows
  (Evo, benchmarks/2455.md: a 128-tap window at 64 rows is −27 % per launch in bf16, but the rounding reaches every prefill row and the tiny
  models' log-likelihood error grows 60-200x; `modal_state` is f32-only anyway). A new language-model layer passes `options.RecurrentStateType` to its `ConvWindow`. The window holds inputs, not
  sums, so the rule is different: every conv kernel rounds each x load to the window type (`x_load` → `state_round`; CPU: `CausalConv1dOp`
  rounds its x taps, widens / narrows the whole state per step). A tap then has the same value from x or from the window, the stores are
  exact, and the outputs equal the f32 conv over pre-rounded inputs (`RecurrentState16Tests.SixteenBitConvWindowEqualsRoundedInputs`).
  Chunked RWKV-7 (`wkv7_chunked.slang`, #161, benchmarks §207): f32 without matrix units, head size 64, three launches (chunk-parallel
  prep, sequential S ← Ac S + Hc scan, chunk-parallel outputs); the intra-chunk matrices take exp(G_t − G_s) per element, so any decay
  is safe without FLA's 16-row sub-chunks. Avoid fully unrolled triangular loops in Slang: a 32-row register-array inverse took
  21 s per compile (now ~1.5 s with runtime outer loops); time `CompileLibrary(...).Code` with `SHARPLIGHT_COMPILATION_CACHE=off`.
  It serves runs from 128 rows (`SHARPLIGHT_WKV_CHUNK=1`: from 64; Vulkan #421, §207.1, CUDA #482, §207.2). Per-launch profiler sums can mispredict such A/Bs
  (7.2b: +37 % kernel time, 1.3 % less prefill time): decide with unprofiled runs in rotated order.
  Operand parts (#1228, benchmarks §356, `GraphLowerer.DeltaChunkParts`): one f16 product where the rule's values come from a `MatMul` /
  `MatMulId` on non-f32 weights (walked up the first inputs: views, the conv1d) unless the precision is `Full`, and at `Reduced`; two parts
  (about 22 bits) for f32 weights, graph inputs (the kernel tests) and the SSD form. Real checkpoints therefore run one part; the strict
  CPU-oracle tests keep two because their q / k / v are graph inputs.
  FLA's split form of the chunked delta rule (stored per-chunk states, chunk-parallel outputs) was measured slower than the
  fused sequential pass on both providers (#115, benchmarks §134; patch in `bench/results/s134/`) — don't redo it without a new idea.
  ONNX `LinearAttention` takes the chunked kernels for every rule (`NO_DELTA` for linear / gated) and grouped query heads (`KV_REP`: one virtual
  head per query head, state carried per query head; #159, §159); only per-key-dim decay stays per-column. `KV_SHARED` (#277, §219) computes
  the k planes, G, the solve and Tb once per key/value head (one prep workgroup per key/value head writes its query heads' P planes;
  `SHARPLIGHT_DELTA_CHUNK_KV_SHARED=0` off). The state pass is latency-bound (time follows the serial products per chunk, not the
  workgroup count), so one state per key/value head with a loop over its query heads would be slower: don't build it without a new idea.
  CUDA loads the chunk kernels' device-memory f16 fragments through a `uint*` (`WORD_FRAGS`; `sl_ld16`'s 4-byte element path: one load per
  word + `movmatrix`; #164, §204; faster for every form and plan on Blackwell too, §240). Keep such choices compile-time: a run-time alignment branch per fragment made the kernel slower. Time it
  with `BenchTests.ChunkedDeltaRule` (both providers).
  The gated delta rule's prep runs `PREP_HPW` value heads of one key head per workgroup (#1108, benchmarks §336: K Kᵀ / Q Kᵀ once, the
  solves side by side, Tb written from the solve's registers; `DeltaChunkPrepHeads`, `SHARPLIGHT_DELTA_CHUNK_PREP_HEADS=1` off).
  Multi-sequence steps without rollback run the token-by-token `delta_rule` (runs below `SHARPLIGHT_DELTA_CHUNK_MIN` rows) and the
  chunked form's unsegmented state pass (the longer runs) side by side (#2895, benchmarks/2895.md): both launches carry one
  `KernelLaunch.DisjointGroup` (they read and write disjoint runs of the same state / output, so `HazardTracker` and the CUDA graph edges
  order them against nothing of each other; everything else orders against both). Keep the two forms' run tests complementary
  (`SEQ_MAX_ROWS` = chunkMin - 1 in recurrent.slang, `CHUNK_MIN` in the chunked kernels), and never put a launch into such a group that
  reads what another member writes (the prep's planes, the segmented SSD pass's scratch). `SHARPLIGHT_DELTA_SIDE_BY_SIDE=0` off.
  CUDA's state pass of the gated delta rule runs in the row form where the batch has enough head-runs (`delta_chunk_rows.cu`, #1116,
  benchmarks §340; `DeltaChunkRowsForm`): 16 state rows per warp in registers as the MMA A operand, K / Q / Tb / P staged once per block of
  4 or 8 warps, the next chunk's V prefetched into L2, the two-part cross products summed per 16 x 16 block in f16 (`DCR_COR16`) on devices with `half_rate_f32_accumulation` (GeForce),
  in f32 elsewhere (faster on the RTX PRO 6000, #1155 §358). Where too few head-runs fill half of the units with four-warp blocks, the
  key-split form takes over (`DCR_KSPLIT=2`, #1543, benchmarks/1543.md): two warps per 16 state rows, each with half of the key columns,
  the partial S Kᵀ / S Qᵀ exchanged through shared memory (in the Q planes when they hold it), O split by output n block, U in both warps.
  `SHARPLIGHT_DELTA_CHUNK_ROWS=0` keeps `delta_chunk_state`, `=2|4|8` forces the row form; `SHARPLIGHT_DELTA_CHUNK_ROWS_SPLIT=0` never takes
  the key split, `=2` always (with the forced warp count, else four). Changes to the chunk algebra or the plane layout of
  `chunked.slang` (qk_off / tp_off, the lo scale, the lower-triangular Tb / P) must be mirrored there; its tests are the 64-value-head cases
  of `ChunkedDeltaRuleTests` (fewer heads take the key split by default; `SHARPLIGHT_DELTA_CHUNK_ROWS_SPLIT=0` sends them to
  `delta_chunk_state`, `=2` runs every case on the key split). Keep its fragment addresses at a lane base plus a
  compile-time offset (`DcrAddr`): per-fragment XOR-swizzled addresses stayed live and made it spill. Check registers / spills with
  `nvcc -arch=sm_89 -cubin -Xptxas -v` on the file with the lowering's macros prepended.
  A gated DeltaNet's token-parallel conv writes the rule's q / k planes itself (#1117, benchmarks §341; `PlanConvQkPlanes` finds a
  `GatedDeltaRule` whose q / k are slices / reshapes of a `CausalConv1d` output, `QK_PLANES` in recurrent.slang: DK-wide workgroups, one head
  each, L2 norm and plane split as `delta_chunk_qk`), and leaves out the f32 q / k rows of runs the chunked form serves when nothing else
  reads them (`QK_F32_ROWS`); `delta_chunk_qk` then runs only where the conv did not (rollback compiles, `SHARPLIGHT_CONV_QK_PLANES=0`).
  Both sum a head's squares per 32-value slice over the subgroup, then the slices in order: keep the two kernels' orders equal, the
  recurrent forms must stay bit-identical (`RecurrentFormInvarianceTests`).
  Steps where no run can reach the chunked rule (`rows - runs + 1 < SHARPLIGHT_DELTA_CHUNK_MIN`, the rule's own test) take a
  `conv1d_tokens` variant without the planes (#1910, benchmarks/1910.md: `QK_ARG` keeps the binding, 128-wide blocks over the batch only).
  Multi-sequence `conv1d_tokens` finds the block's first run with a subgroup search (`conv_runs_of`: each lane tests one start,
  `WaveActiveCountBits`; a binary search under `CONV_SUBGROUP=0`), passes the next TOK entries between lanes and loads every window
  input before any store — a row-by-row walk over the runs (next entry, then its state) cost two dependent loads per one-row decode run.
  Those register windows select each tap's carried value over the KS - 1 state rows (TOK x KS x (KS - 1) unrolled selects): filters
  longer than 16 taps (Evo2's 128-tap HCL convs) take `CONV_STATE_LOADS` instead, a tap loop loading x or the run's state per tap
  (#1955: Slang never finished the KS = 128 window form on CUDA or Vulkan). Keep compile cost in mind for any macro-sized unrolled loop.
  Its plain form (not the planes form) also writes the new states (#1927, benchmarks/1927.md; `STATE_FUSED`, `SHARPLIGHT_CONV1D_STATE_FUSED=0`
  off), so no `conv1d_state` launch: a run ending in its block at its last row from the row's window, the block's last run continuing past
  it by its readers' block (three x loads with the inputs), a run whose first KS - 1 rows cross a block boundary by the second block to
  reach the boundary's counter (`CONV_ARRIVALS` binding, zeroed `const:conv-arrivals`, one counter per boundary and 128-channel group).
  Never read a run's old state outside its first KS - 1 rows' blocks, or write it before they have read it. A last-block loop over all
  runs, or per-run state windows loaded up front, were slower than the second launch.
  bf16 planes at prefill sizes (#1229, benchmarks §367): a `GatedDeltaRule` whose output only a fused head norm reads
  (`RmsNorm+fused[Silu,Mul]`, `_normHeadUnits`), with that group read only by fp8 GEMMs (the norm writes their E4M3 rows; since #1558 also
  f16 GEMMs under Reduced with `SHARPLIGHT_DELTA_OUT_BF16=1`, `NormGroupTakesBf16`), stores its
  output as bf16 from `NormCopyPrefillMinRows` step rows on (`DeltaOutputBf16MinRows`, `O16_MIN`: `out_store` in state16.slang, the
  store in delta_chunk_rows.cu, a kernel variant per store form there, `O16_ALL`). The bf16 values live in the first half of the f32 tensor's bytes (element e = 16-bit word e), so no
  buffer, argument or hazard changes; the norm loads them under the same `p.rows` guard (`RowNormKernelSource.Bf16Inputs`,
  `Bf16NormInputs`). Every writer of the output at such a step must store bf16, in every form (chunked, token by token for short
  batches / runs, rollback), or the forms stop rounding at one point; `CheckBf16Planes` throws when a planned plane got no bf16 reader.
  `SHARPLIGHT_DELTA_OUT_BF16=0` off; `DeltaOutputBf16Tests`, `RecurrentFormInvarianceTests.GatedDeltaRuleIntoFp8GatedNorm`.
  The z gate (#1247, benchmarks §370): a weight matmul whose only reader is a reshape read only inside such a norm group (`GemmOutputBf16MinRows`;
  `Bf16NormInputs` matches views of a plane by root, same bytes, dense) stores bf16 where its GEMM can: the CUDA FP8 GEMMs from 65 rows
  (above their decode form) — gemm_fp8_native.cu's single-matrix tiles (`Y16_MIN` / `Y16_ALL`) and, on tensor copies (Blackwell, #1300,
  benchmarks §386), gemm_fp8_tma.cu's 128-row tiles, stream-K (one store path: the fix-up falls through to the tile epilogue) and the tall
  multi-output form with one threshold per member (`Y16_MIN`, `Y16_MIN_1`, `Y16_MIN_2`; 0 never, 1 every step; `MultiGemmTallPart.Y16Min`,
  `TmaY16Min`), so in the merged [qkv | z] launch z stores bf16 and, under Reduced with a conv reader, qkv too. Both kernels
  store 8-byte words of 4 columns per lane (quad shuffles, in every lane before the per-row test), a 4-byte store per lane made the GEMM slower. Kernels that store
  bf16 go into `_bf16StoreKernels`; `GuardBf16Writers` (in `Emit`) makes every other launch of the matmul writing the plane throw if it
  would run from the plane's rows on — so a new writer path (TMA tiles, stream-K, multi-output forms, split-K) must either
  store bf16 and register its kernel, or the plan must not be made for it. `SHARPLIGHT_GEMM_OUT_BF16=0` off; `GemmOutputBf16Tests`.
  bf16 models (#1301, docs/benchmarks/1301.md): when the norm group feeds f16 GEMMs (an f16 copy, 10 mantissa bits; `NormGroupTakesBf16`) the
  z plane is made only under `MatrixPrecision.Reduced` (`SHARPLIGHT_NORM_GATE_BF16=1` every precision, `=0` never), and only by
  `EmitLibraryGemm` on the hand-written f16 GEMM (`GemmOutputBf16MinRows`, from `LibraryGemmMinRows`): gemm_f16_native.cu's
  prompt tiles store it in one place for every form (tile by tile, stream-K, `H_TMA`, `MULTI` with per-member `Y16_MIN` / `_1` / `_2`, same quad
  shuffle and 8-byte words as the FP8 kernels). cuBLASLt (no native f16 GEMM) never gets the plan. Since #1558 (docs/benchmarks/1558.md) the
  f16 GEMM plans the conv-input and attention-input branches too (both Reduced-only by their own rules, so on bf16 models every CUDA LLM
  with `rope_qkv` gets bf16 q / k / v under Reduced), including its bias epilogue from `NativeBiasGemmMinRows` (`H_BIAS` + `Y16_MIN`,
  `GemmOutputBf16MinRows(p, min, bias, biasOutput)`: the plane is the Add's output; Qwen2 / gpt-oss q / k / v). The delta-rule output takes
  `NormGroupTakesBf16` (f16-copy norm groups under Reduced, every provider) only with `SHARPLIGHT_DELTA_OUT_BF16=1`: it saved no step time
  on the RTX 4090 (CUDA or Vulkan) and only raised the KL.
  The conv's v (#1248, benchmarks §372; `MatrixPrecision.Reduced` only, v feeds the recurrent state): a `GatedDeltaRule` (every form)
  whose v is a view chain of a `CausalConv1d` output read only by the rule's q / k / v first views (`PlanConvValueBf16`) gets v stored
  as bf16 by every conv kernel (`conv_store`: walk and `conv1d_tokens`) from `NormCopyPrefillMinRows` step rows on, and loaded so by
  every rule kernel (`v_load` in state16.slang: `delta_rule`, `delta_chunk_state`; delta_chunk_rows.cu). Layout differs from the planes
  above: per row, in the first half of that row's v bytes (element i of row t at 16-bit word 2 t VS0 + i from v), so the q / k f32
  rows the conv still writes are never overlapped. `conv1d_tokens` and `delta_chunk_rows` have a variant per form (`V16_ALL`); the
  runtime branch cost ~4 us on the state pass. `DeltaValueBf16MinRows` throws when the rule reads another view than the conv wrote.
  `SHARPLIGHT_CONV_V_BF16=0` off; `ConvQkPlanesTests` (reduced cases, `ReducedPrecisionStoresValueAsBf16`),
  `RecurrentFormInvarianceTests.ConvIntoGatedDeltaRuleReduced`.
  The conv input (#1305; `MatrixPrecision.Reduced`, and since #1914 every precision but Full when the writer is the CUDA FP8 GEMM): a weight matmul whose only reader is a `CausalConv1d` reading it as x (the
  value itself, no view; `ConvInputReader`, a branch of `GemmOutputBf16MinRows`) stores bf16 where its GEMM can (same writer rules as
  the z gate: the CUDA FP8 GEMMs from 65 rows), dense word layout as the z gate (element (t, c) = word
  t C + c). Every conv kernel loads x through `x_load` in recurrent.slang (`X16_MIN`; walk with its rollback records, `conv1d_tokens`,
  `conv1d_state` / `conv_in`); `ConvTokenForms` makes one `conv1d_tokens` variant per interval of the V16 / X16 thresholds (`*_ALL`).
  `ConvInputBf16` throws when the conv reads another view than the GEMM wrote (e.g. a `DenseTemp`). `SHARPLIGHT_CONV_IN_BF16=0` off;
  `ConvInputBf16Tests`, `RecurrentFormInvarianceTests.ConvIntoGatedDeltaRuleReduced(projected: true)`, benchmarks §374. Blackwell's in-projection is the
  merged [qkv | z] multi-output `gemm_fp8_tma` launch, whose per-member thresholds store each planned member as bf16 (#1300).
  FP8 writers outside Reduced (#1914, docs/benchmarks/1914.md): `GemmOutputBf16MinRows(..., fp8: true)` (the two calls in
  GraphLowerer.Fp8Gemm.cs) lets the conv-input and attention-input branches plan their planes under Strict / Fast too
  (`Fp8OutputBf16Allowed`: not under Full, the reference setting): E4M3 activations x E4M3 weights already round more than bf16 does, and
  vLLM's FP8 GEMMs write bf16. `SHARPLIGHT_FP8_OUT_BF16=0` restores the Reduced-only rule; `*Fp8OutsideReduced*` cases of
  `AttentionInputBf16Tests` / `ConvInputBf16Tests`. Hybrid DeltaNet models move per-window NLL by ~1 % with any rounding change (KL
  ~2e-2 against f32 for this as for #1247's z gate), so judge such changes by paired PPL over many windows (bench/s1329/paired.py).
  NVFP4 writers (#1963, docs/benchmarks/1963.md): `EmitNativeFp4Gemm` calls `GemmOutputBf16MinRows(..., fp4: true)` for members without an
  epilogue; it plans only the attention-input branch (no conv input, no norm group), by #1914's rule (`Fp4OutputBf16Allowed`,
  `SHARPLIGHT_FP4_OUT_BF16=0` off), from the GEMM's first row (`NativeFp4MinRows`, 1: every step, so rows stay batch-invariant).
  `NativeFp4Bf16Variants` gives the member's launch `Y_BF16` there; the q / k / v `MULTI` launch takes `Y_BF16` (each member in rows of
  its own width) only when every member has the same `Y16Min`, otherwise it is not emitted and the members' own launches serve.
  Attention inputs (#1373, docs/benchmarks/1373.md; CUDA; `MatrixPrecision.Reduced` (FP8 writers: see #1914 above) unless `SHARPLIGHT_QKV_OUT_BF16=1` / `=0`): an FP8
  matmul whose non-view readers are only `rope_qkv` launches (`_ropeQkv`: the absorbed q / k norm or rope, or the value cache write,
  reading a [T, heads, D] view as their x) and plain fused elementwise units (`_fusedUnitOf`, no norm / matmul / conv head; the gated
  attention's Sigmoid · Mul of the gate) stores bf16 from 65 rows (`AttentionInputBf16Readers`, a branch of `GemmOutputBf16MinRows`):
  Qwen3.5 / 3.8's q / k / v group. Same dense word layout. `rope_qkv` loads through `qkv_x` (`Q16_MIN` / `K16_MIN` / `V16_MIN` against
  `p.T`, the rows must start at the plane's first byte); the elementwise kernel through a custom load (`ElementwiseBf16Loads`: `p.n`
  against MinRows x the row's elements, words counted from the plane's start, so slices at an offset work; such launches are not
  batched). The plane lists its expected readers (`Bf16Plane.Readers`); `CheckBf16Planes` throws when one read it as f32 (e.g. a
  `rope_qkv` that fell back to separate launches). PPL on all 145 windows unchanged under Reduced and Strict. `AttentionInputBf16Tests`.
  Query rows as f16 Q · scale (#1571, docs/benchmarks/1571.md; CUDA, every precision, bit-identical; `SHARPLIGHT_ROPE_Q16=0` off): not to
  be confused with `Q16_MIN` (an *input* plane). `rope_qkv`'s warp form stores its query output as f16 words of `y * scale` (`Q_F16`,
  `Q_SCALE_BITS` = the f32 bits of `(float)SCALE`) and `attn_prefill_native.cu`'s `FN_Q16` loads them in place of its own
  `fn_pack(q * FN_SCALE)`. The steps are decided per launch, not by row count: `PlanQueryHalf` (at `LowerRopeQkv`; the query rows' only
  reader is one CachedAttention) registers a `QueryHalfPlane`, and `AddQueryHalfVariants` (the attention's main launch, one slice) adds
  `FN_Q16` twins of the native / tail variants and sets `Active(b)` = "this launch's first matching variant is a native one and the mixed
  step's decode launch does not run". `rope_qkv`'s two f16 variants select on the same `Active`, so a step whose attention takes another
  kernel (decode, `fa` / `fm`, mixed steps) keeps f32 rows. If the attention never takes it, `Active` stays null (no step). `Active` also
  requires the lowering's `_launchCondition` at the time the variants are added (#1926): a lookahead attention lowers its plain launch under
  "no lookahead rows" and the lookahead launch (f32 rows) under the opposite, so a step must never pick the f16 rows from the plain
  launch's variants alone. Any new launch condition around an attention launch keeps this rule. `QueryHalfTests`.
  Narrow sibling products (#1214): `NarrowProductMerging` (Core, run by `CompiledModel.CompilePlaced` before weight splitting) joins
  `MatMul`s of one x over F32 / F16 / BF16 weights of one K, each under 128 rows (a GDN layer's β / α), into one product over the
  concatenated rows plus a `Slice` per member (merged weights cached per source tuple, so prompt / decode compilations share one buffer;
  graph outputs stay apart; `SHARPLIGHT_MERGE_NARROW_PRODUCTS=0` disables). Products are bit-identical on the CPU; a bias Add the CPU fused
  into the product (FMA) is a separate op after the slice. A row norm whose prefill readers are fp8 GEMMs and f16 tensor-core GEMMs at once
  (the GDN pre-norm: fp8 in-projection + 16-bit β / α) writes both the E4M3 rows and the f16 copy and drops its f32 rows when every reader
  takes its copy (`MixedPrefillReaders`, `SHARPLIGHT_NORM_MIXED_COPIES=0`; `MixedNormCopyTests`). Readers that switch to the int8 GEMMs at
  some row count do not mix.
  Norm-written f16 copies of values the norm does not bound (#1147: pass-2 outputs other than `nrm`, e.g. the GDN output norm's
  norm · silu(z)) are row-ranged and prefill-only: the norm stores them unscaled, raises the reader row's flag (`RangeFlags`) from 2^15
  on and stores those values' f32 too; `f16_range_fixup` with `FIXUP_FROM_HALF` follows the norm. Read through a reshape (per-head norms
  → output projection) they are laid out in the readers' rows (`_copyRowGroups`, `SHARPLIGHT_NORM_GROUPED_COPY`; `GroupedNormHalfCopyTests`).
  Complete ranged copies (#2349, `AddCompleteHalfCopyOutputs`, `SHARPLIGHT_NORM_COMPLETE_RANGE`): a norm in the register form (one
  256-thread workgroup per row, at most 32 values per thread, no subgroup rows / wide workgroups) writes an unbounded output's row-ranged
  copy whole: row maximum, scaled values, scale word, the same bytes as `to_f16_ranged`, with no flags and no fix-up. This is used at
  every row count from 2 on when all matmul readers have f16 / bf16 weights and read x in rows of the norm's length (Gemma 4's post-FFN sum
  → per-layer-input gate; `PostNormResidualHalfCopyTests`). Joined rows (per-head norms) keep the flagged form above.
  Elementwise groups without a norm get the same copies (#1148, `ElementwiseRowCopies`): a fused group lowered as a launch of its own
  (never a matmul's separate epilogue under `_launchCondition`, which skips the steps its GEMM serves) whose output fp8 / f16 tensor-core
  GEMMs read at prefill sizes takes the row form, `EmitRowNormKernel` with `RowNormKernelSource.NoNorm` (no first pass, no `nrm`), and writes
  the E4M3 rows / row-ranged f16 copy and skips its f32 rows like a norm (gated attention's attn · sigmoid(gate) → o projection; bf16-plane
  inputs through `ElementwiseBf16Loads(..., rowLength)` → `CustomLoads`; `SHARPLIGHT_ELEMENTWISE_COPY=0`; `ElementwiseCopyTests`).
  Norm-written q8_1 rows (`AddQ8CopyOutput`, `_q8Copies`): the int-dot matvecs' decode rows (up to `NormQ8CopyMaxRows` = 8) and, since #1778,
  the int8 GEMMs' prompt rows from their first row count on (`NormQ8PrefillFrom` = the smallest `Int8GemmMinRows`, and above the CUDA
  1024-thread wide norms' steps, as the FP4 rows: the copy cost 0.6 % at 40-row decode batches; `SHARPLIGHT_NORM_Q8_PREFILL_MIN_ROWS`), so
  the readers' quantize_q8_1 launches between both ranges remain; bytes equal quantize_q8_1's, `SHARPLIGHT_NORM_Q8_PREFILL=0` off. Where every reader takes
  those rows from there, the norm skips the f32 rows (`ReadersUseNormQ8Copy`, `SHARPLIGHT_NORM_Q8_SKIP_ROWS=0` keeps them). Readers of the
  q8_1 rows are kept in their own list (`_normQ8Readers`), not in `_copyReaders`: a reader covering the range through *another* copy of the same
  value (e.g. a Q6_K product on its f16 copy, which converts the steps its copy is not written for from the f32 rows) must not count, or
  the norm drops f32 rows that reader still converts (NaN logits on Qwen3.8-27B Q4_K_M, #1778). `NormQ8PromptCopyTests`.
  `delta_chunk_state` skips the Tb / P tiles above the diagonal, so prep kernels must keep both lower triangular in 16-row tiles; the SSD
  prep shares C Bᵀ across `SSD_HPW` heads (per-batch variants; at least 3/5 of the compute units in workgroups, #556 §308). State plan (#422, §229): 16 columns
  × 8 subgroups while heads × blocks × runs ≤ `ComputeUnits`, else 32 × 8 (`DeltaChunkFitColumns`, per-batch variants); beyond that 32 × 4, and on
  CUDA SSD 64 × 8 below 3072 rows (`DeltaChunkLongRows`, §205; 64 columns exceed Vulkan's 48 KB of shared memory). CUDA splits the state
  into f16 planes from the accumulators' registers (`REG_SPLIT`, mma element layout of `cuda_mma.slang`; Vulkan with `MatrixMmaLayout`, verified by
  the kernel, for two parts from 32 columns: at 16 it is slower on the RTX 4090; from 16 with `narrow_state_register_split`, Blackwell, #556 §308) and
  double-buffers G / dt, so it has no barrier after step 7: anything new that step 1 or the chunk start writes to shared memory must not
  be read by step 7. `ChunkedKernelCodeTests` compiles every chunked form to SPIR-V without a device; `SHARPLIGHT_DELTA_CHUNK_MACROS=NAME=v,...`
  passes experiment macros to the three kernels.
  Segmented SSD pass (#423, benchmarks §224; f32 states, single runs of ≥ 1024 rows, 2048 on Vulkan (#463, §224.1), no snapshots): when heads × column
  blocks leave resident slots idle, `delta_chunk_state` (`SEGS`) runs the run's chunks as 2-4 segments in parallel from zero states,
  `delta_chunk_segpass` folds their end states (S_{s+1} = exp(D_s) S_s + E_s; final state, f16 B planes) and `delta_chunk_segfix` adds
  exp(pre_t) Q_t S_s^T to the later segments' outputs (128 columns of several heads per workgroup sharing the staged C planes; bound
  by the outputs' read-modify-write). Segment count from the wave model in `SsdSegmentsFor`; `SHARPLIGHT_SSD_SEGMENTS=0` off, `=n`
  forced. Not exact against the sequential pass (logits of granite-4.0-h-tiny move by ~0.16 RMS
  on a 4.5k prompt at equal CPU-oracle error), which is why 16-bit states and snapshot rows keep the sequential pass. The delta
  rule cannot segment this way: its state transition is a DK x DK matrix per chunk, not a scalar decay.
  Metal (and MoltenVK) have no `matrix_f16` (only `matrix_f16_8x8`), so `ChunkedDeltaPlan` is null there and every SSD run, ChunkedSsdTests'
  included, takes the token-by-token `ssm_scan`. That kernel applies the decay as `fma(S, ssm_expm1(dt' A), S)` (#783): with small dt' the decay is
  within ~1e-5 of 1, where the Apple GPUs' `exp` is off by a consistent ulp, which the state summed to 24x the CPU's float64 distance. Check scan
  precision against float64 (`ChunkedSsdTests.SequentialScanMatchesFloat64Reference`, `SegmentedScanMatchesFloat64Reference`), not against the
  oracle alone. On NVIDIA (RTX 4090, #1013) the expm1 form holds: GPU / CPU-oracle relative RMS against float64 is 1.00-1.05 on Vulkan and
  1.00-1.003 on CUDA (bound 2x), and `ChunkedSsdTests` / `SsmTests` / `RecurrentFormInvarianceTests` / `RecurrentState16Tests` and the
  Families SSM rollback / snapshot tests pass on both. The CPU oracle (`SelectiveScanOp`) uses the same expm1 form (#1157): its libm-free Cephes exp (#1019) is about an ulp off near 1
  too and put the oracle 5x further from float64 than the CUDA segmented pass. Few-row matmul oracles likewise: the CPU's f32 GEMM (from 8 rows)
  is ~10x further from a float64 product than the CUDA int-dot matvec, so bound few-row comparisons by the outputs' RMS, not by atol alone.

- Split-K variants (#479): a loop that probes row counts for (tile height, split) pairs must visit every tile count of every height, or a row
  count below the compiled maximum has a reduction but no partial GEMM and sums stale scratch. The splits depend on the compute units, so
  it shows on one GPU only; `SplitKVariantTests` lowers for several unit counts without a device. Symptom: `SHARPLIGHT_VK_LIST_LAUNCHES=1` lists
  a `split-k reduce` without its `split-k`.
  Since #791 the gemm_cm2 split also depends on the fill of the last 128-row tile (`Gemm2PartTile`: ≤ 96 rows after whole tiles take a 4x
  deeper split), so `NextSplitProbe` visits 128t + 96 and 128t + 127 too; a new split rule must keep its classes' largest row counts probed.
  Since #1691 that deeper split only holds for batches of at most two whole tiles (`PartTileMaxWholeTiles`), and grids of a wave or more
  count the reduction's cost (`SplitReduceWaveSteps`; not for f32 weights' split-f16 GEMM, where unsplit long K drifts in the MMA
  accumulator). Both depend on the tile count and the last tile's fill only, which the probes visit.
- 16-bit-weight products of fixed-batch encoders (#1691): ONNX activations [B, T, K] have `rowsPerLead` T, and the hand-written f16 GEMM reads
  one row per lead, so `PlanMatMul` views static leading axes as one row axis (16-bit weights, from `NativeBiasGemmMinRows` rows); since #1717 a
  symbolic leading axis too (dynamic-batch ONNX files: x's symbol becomes the expression `T*N`, Shape[0] its bound; launches select per binding,
  `SHARPLIGHT_FLAT_SYMBOLIC_MATMUL_ROWS=0` off). Code that reads `p.X.Symbol` must accept an expression (`Bindings` / `Bound` / `SymbolArg` do). Groups
  folded into f16 / bf16 weight products (`FoldMatMulEpilogues`) go into the split-K reduction, the hand-written GEMM's `H_EPI1` store
  (`GraphLowerer.NativeEpilogue.cs`, from the same rows), unsplit gemm_cm2's store on the f16 copy (#1707, `EmitHalfActivationMatMul`: MM_EPI
  without GEMM_SPLIT undoes the row-ranged copy's `X_RS` row scale before the group, so no `f16_range_unscale` launch is emitted then;
  `SHARPLIGHT_UNSPLIT_GEMM_EPILOGUE=0` off; on CUDA and MatrixMmaLayout Vulkan devices `MM_EPI_DIRECT` (#1745) applies scale + group on the
  accumulator elements and keeps the cooperative-matrix stores, `SHARPLIGHT_UNSPLIT_GEMM_EPILOGUE_DIRECT=0` stages through shared memory instead), Metal's gemm_sg store / its splitk_reduce (#1757, docs/notes/metal.md) or their own launch
  (gemm_nv2, the matvec rows). A gemm_cm2 store that applies a nonlinear group must see unscaled rows. No fold where no launch at prompt sizes
  would apply the group (`SmallMatrixWithoutEpilogue`, #1757): the group's own launch then writes f32 rows where the unfolded group writes
  only the next GEMM's f16 copy, 4-10 % slower end to end.
  Producer-written f16 copies in encoders (#1708): the workgroup LayerNorm writes the row-ranged f16 copy its f16 GEMM readers take (rows.slang
  `LN_F16` / `LN_F16_RS`, complete with scale words since the norm holds the whole row; `LayerNormHalfCopy`, `SHARPLIGHT_LAYERNORM_HALF_COPY=0`
  off), and the `H_EPI1` store / unsplit gemm_cm2 MM_EPI store writes the down projection's copy (`H_EPI_F16` / `MM_EPI_F16`, unscaled + range
  flags + `f16_range_fixup` FIXUP_FROM_HALF; mode 2 drops the f32 rows except the values whose f16 reaches 2^15; `EpilogueHalfCopy`,
  `SHARPLIGHT_EPILOGUE_HALF_COPY=0` off). `QuantizedActivations` shares a producer's copy also with `PlanMatMul`'s flattened [B·T, K] view
  (`FlattenedRowsOf`), which is a new TensorRef, not `Ref(source)`. Kernel variants of one launch that must agree bit for bit (layernorm_wg's
  LN_SPLIT 0 / 1 / 2) need explicit `fma`: NVIDIA Vulkan contracted `r * w + b` differently with the extra copy stores.
  #1748 adds the two remaining encoder conversions: `fe`'s register-softmax epilogue writes the o projection's **plain** f16 input (`O_H16`,
  `PlanAttentionHalfOutput`, through `AttentionSplitStore` like #1712's split rows; static row counts, single f16 products): every output value
  is a convex combination of the V values fe holds as f16, so it lies in f16's range — `ProducerHalfCopy(..., bounded: true)` registers it
  without range scales, flags or fixup. And `splitk_reduce` applying the group writes the copy at the split row counts (`MM_EPI_F16`, one
  2-byte store per value + flags; `ReduceHalfStore`, `SplitReduceWritesHalfCopy`: the plain reduction only, not the fused split-K / slice sums /
  decode GEMMs), followed by its own fixup. Switches: `SHARPLIGHT_ATTN_O_F16_COPY=0`, `SHARPLIGHT_SPLIT_REDUCE_HALF_COPY=0`.
  A producer copy's row predicate must leave out the row counts other launches of the same matmul serve (#1917): the skinny GEMM
  (`gemm_sk`, up to 16 rows), the hand-written K-quant GEMM, Metal's two-tile few-row MMA and the int8 / fp8 / fp4 GEMMs from `belowFrom`
  write no copy, so `EmitMatMulLaunches(..., elsewhere)` passes those rows to `EmitHalfActivationMatMul`. Before, the split-row copy claimed
  DeBERTa-v3-large's 12-row up projection (1024 → 4096 on gemm_sk), and the down projection read stale f16 rows (GLiNER large models wrong
  on CUDA and Vulkan; `EncoderEpilogueGemmTests.SkinnyRowsMlpBlockMatchesCpu`).
- gemm_cm2 part-filled tiles (#791, `GEMM_SKIP`, `SHARPLIGHT_GEMM_SKIP=0` off): batches whose last 128-row tile is part-filled take a
  kernel that interleaves fragment rows over the warp rows (`GEMM_ROW`), runs only live fragments (one instantiation per count, chosen per
  warp) and does not stage dead activation rows; whole-tile batches keep the plain kernel (the dispatch cost ~3 %). Bit-identical:
  `GemmPartTileTests` compares a part-filled batch with the 256-row batch (same tile, same split). Single-product f16 form only (no
  split-f16, expert, dual or 8x8-fragment forms); the multi-output GEMM keeps its own split and plain kernel. CUDA only (#1761: slower than
  the plain kernel on NVIDIA Vulkan).

- Split-f16 weights (#1823, benchmarks/1823.md): gemm_cm2's three-product form on f32 weights reads the f32 weights and splits them while
  staging (`W_F32`, `split16_f32`, bit-identical to `SplitScaleTable.Split`); `SplitWeights(..., onLoad: true)` derives only the row scales
  (`:split-scale`). Before, the host-split hi / lo copy (as large as the f32 weights) was uploaded beside the f32 weights the matvec rows
  read: every f32 checkpoint took 2x its size. Fast precision (`:scaled-f16`, half the bytes), GEMM_FRAG8, gemm_sg (GEMM_TM 2), conv_cm and
  split bmms keep host / per-call copies. `SHARPLIGHT_GEMM_SPLIT_ON_LOAD=0` restores the host copy for A/B.

- Split-f16 activations (#69, benchmarks §211): a LayerNorm whose output feeds a split-f16 GEMM writes the split rows itself
  (`GraphLowerer.SplitCopies.cs`, rows.slang `LN_SPLIT` 1 = also f32, 2 = split only once `ReadersUseCopy` holds; `SHARPLIGHT_NORM_SPLIT_COPY=0`
  off). `SplitReaderCode` mirrors `PlanMatMul`'s split-GEMM conditions: keep them in step when that plan changes. Rows of up to 512 values
  split by `split_rows_narrow` (`SHARPLIGHT_SPLIT_ROWS_NARROW=0` off). Split values must stay bit-identical to `split_rows` of the f32 rows.
  Fused row norms (RmsNorm groups, wide plain norms) do the same for a pass-2 value (#1352: `AddRowNormSplitOutput`, `RowNormKernelSource.SplitOutput`,
  through the shared `qrow` row, so not next to FP8 / q8_1 / FP4 copies; `SHARPLIGHT_ROW_NORM_SPLIT_COPY=0` off).
  Split-f16 GEMMs feeding another split-f16 GEMM (GELU MLPs, #429, benchmarks §303; CUDA C++, and Vulkan on `DeviceFeatures.MatrixMmaLayout`
  devices since #834, §398) write block-split rows (one scale per
  32 values, `ActivationCode.SplitF16Blocks`) from their store / split-K reduction (`Y_SPLIT`, straight from the mma accumulator registers), read with
  `X_BLOCKS` (per-step scales, staged with the x tile); other row counts run `split_blocks`. `SHARPLIGHT_GEMM_SPLIT_COPY=0` off.
  Both address accumulator elements as `acc[i][j][e]` (cuda_mma.slang's element order, which `CuAccF` and NVIDIA's CoopMat share); on SPIR-V
  gemm_cm2 verifies that order once per workgroup through the A tile (`ACC_PROBE`) and stores NaN where it differs.
  Fast precision (#835, §330) does the same with block-scaled hi parts (`ActivationCode.ScaledF16Blocks`, `Y_SPLIT_PARTS 1`); `SHARPLIGHT_GEMM_SCALED_COPY=0`
  off for fast only. Since #1719 (benchmarks/1719.md) that reader runs on one reference scale per row (`XB_ROW_REF`: the largest of the row's
  block scales, read once per tile with 16-byte loads) and multiplies each staged 8-value item by its block scale over the reference (f16, a
  power of two <= 1), so the MMAs accumulate straight into the accumulators and the store multiplies the reference back in: the per-row
  form's precision and nearly its speed. The per-block accumulation (`XB_ACC_ADD`: each block summed from zero, one multiply-add per accumulator
  element and block) stays for the three-product reader and as `SHARPLIGHT_XBLOCKS_ROW_REF=0`. Loading the scales once per 4 blocks and
  shuffling them across the row's lanes was 10-20 % slower (conditional loads in FETCH).
  Split-f16 token tiles (#1747, benchmarks/1747.md): gemm_cm2's split-f16 form takes 64-token tiles at every row count for weights of up to
  16M values (`SplitHalfTile64MaxWeights`; encoders), except the three-product `X_BLOCKS` reader (`MatMulPlan.WideSplitTiles`, decided in
  `PlanMatMul` from `_splitCopies`, so the plan's splits and its launches agree), which keeps the earlier rule (64 up to 256 rows on grids of
  < 160 128-token workgroups). The 128-token split tile runs one 8-warp workgroup per SM. `SHARPLIGHT_SPLIT_TILE64_MAX_WEIGHTS` /
  `_MAX_ROWS` / `_MAX_WORKGROUPS` override the thresholds (A/B).
  Reduced precision (f16 activations) takes the same single-product form for constant f32 weights on `MatrixF16` devices (#905,
  benchmarks/905.md; `ReducedScaledProducts` / `ScaledMatrixProducts`, `SHARPLIGHT_GEMM_REDUCED_SCALED=0` off). Before, it ran gemm_cm2 on f32
  weights converted on load: 3x slower per launch, with a `to_f16_ranged` and `f16_range_unscale` pass and no epilogue fusion. Matmul
  rules that ask "fast?" for the split form must ask `ScaledMatrixProducts`; conv / attention rules keep `FastMatrixProducts`.
  Apple GPUs too (#1457): there reduced precision used to run gemm_sg over f32 weights converted to f16 on load, which loses weights
  below f16's normal range (~1e-7: relative error 0.3). Now gemm_sg `GEMM_SPLIT` + `SPLIT_PARTS 1` on tensor operations (M5 / M6:
  host-scaled hi parts, one matmul2d per K step) and fast precision's gemm_cm2 `GEMM_FRAG8` form without them. Never convert f32
  weights to f16 on load without a row scale.

- GPU concatenation slices (#424, benchmarks §226): 2-D conv outputs may be batch-strided slices of a channel concatenation, so every
  conv store kernel adds `n * Y_GAP` (conv_epilogue.slang) to its y index while residual / split-K workspace indices stay dense; a new
  conv kernel or path in `LowerConv2d` must do the same (`ConvOutputGap(y)`). Conv epilogues also read up to two scalar / per-channel operands (#467, §248: params `e0` / `e1`
  after `res`): a new conv store must apply them through `CONV_EPI_AT(v, r, o)` / `CONV_EPI(v, idx, o)` with its output channel o. Such slices may also be read by the ops in
  `s_stridedReaders` (Conv / Pool / Resize, input 0 through all four strides): adding an op there requires it to honour x's strides.
  Channel concatenations of two parts read only by convs on conv_cm get no launch and no memory (#465, §247,
  `GraphLowerer.ConvConcatInputs.cs`): conv_cm reads channels from `X2_C0` on from `p.x2`. `ConvMatrixReadsParts` must mirror the
  path choice of `LowerConv2d` / `TryLowerConvMatrix` (a conv that leaves conv_cm anyway copies the concatenation into its own scratch
  tensor); `SHARPLIGHT_NO_CONV_CONCAT_INPUTS=1` off. Readers on conv_cl (fast precision's scaled form, reduced precision; #537, §258) stage
  each part into its channel range (`C_OFF`, scaled exponent planes by `CT`), once per concatenation (`_convConcatStaged`, kept until its last reader).
  Contiguous slices also take a Reshape view's source (computed densely in the slice, `_denseConcatSlices`) and a single-reader inner
  Concat (`IsNestableConcat`: its own slices then lie in the outer output; `RootOf` follows the chain), #527 §257: a bidirectional
  ONNX RNN's `Y` (per-step direction concats of reshaped states, `ConcatMany`'s 64-input chunks) needs no copy.
  Strided slices take a Reshape view's source when its producer stores through all output strides (plain elementwise, or
  `s_stridedOutputWriters`: GridSample's `YS_*`; #538 §259, RAFT's lookups); a new op there must honour y's strides. Plain elementwise slices
  need only 16-byte alignment (others 256).
  Concatenations that repeat another one's in-place input at the same slice reuse its buffer when their live ranges follow each other
  (`PlanSharedConcatBuffers`, #565 §262: RAFT's 12 update-block concats write `inp` once). Members stay roots of their own (root-keyed
  caches must not cross them); only the first allocates; `SHARPLIGHT_NO_SHARED_CONCAT_BUFFERS=1` off.
  GEMM-fed concatenation slices (row stride / batch gap in the GEMM stores) were judged not worth building (#462, §244: no surveyed model
  has one that a strided store would fill); `bench/results/s462/matmul_concats.py <model.onnx>...` lists MatMul-fed concats of new models.

- Softmax-weighted sums (#425, benchmarks §228): `FoldSoftmaxWeightedSums` turns Softmax → Mul → Reduce sum over the softmax axis
  (each value read only by the next node; a non-last axis through the translator's Permute pair) into one `softmax_wsum` launch that
  reads the logits through the softmax input's view (`SHARPLIGHT_NO_SOFTMAX_WSUM=1` off); RAFT's mask upsampling 6.4 → 0.24 ms per pass.
  Large bmm grids (≥ 2 x `TargetWorkgroups` 128 x 128 tiles) take 8 x 8 outputs per thread (`SHARPLIGHT_NO_BMM_LARGE_TILES=1` off).
  Single-batch bmms of fixed shape with M·N·K ≥ 2^27 (K % 32 == 0, K ≥ 64; #464, §246) run on the split-f16 GEMM instead: `split_strided`
  (data.slang) splits both operands per call into split_rows' / the host split's row layouts (alpha folded into a's row scales), then
  gemm_cm2 with GEMM_SPLIT (fast precision: SPLIT_PARTS 1). `GraphLowerer.SplitBmm.cs`; `SHARPLIGHT_BMM_SPLIT_F16=0` = the SIMT bmm;
  `BenchTests.Bmm` times both per shape (compare "whole run": the profile serializes the split passes). Above 128 compute units strict
  products with K ≥ 512 over fewer than 240 64x64 tiles stay SIMT (#531, §246.5; `SplitHalfBmmGateTests`), up to 128 units
  those with N ≤ 64, M ≥ 8192 and K ≥ 512 (#637, §246.6: square few-tile ones gain on 82 SMs). Batched (per-head) bmms stay SIMT.
  `ONNXBENCH_PROFILE_TOP=n` makes `OnnxBench --profile` print n kernel rows (default 40).

- GPU TopK (#435, benchmarks §232): k > 16 on a subgroup device with k ≤ 1024 runs `topk_rows_sg` (one 11-bit radix pass; the k-th key's
  bin and those above it, when they fit one item per thread, ranked by (key desc, index asc) through subgroup-sorted lists; else the
  low radix passes and topk_rows' index-ordered collection). Rows are read strided (coalesced): contiguous per-thread chunks thrashed
  L1 once shared memory grew. `SHARPLIGHT_NO_TOPK_SG_ROWS=1` = portable `topk_rows`, `SHARPLIGHT_TOPK_SG_WG` = workgroup A/B; on Metal at most 256 threads (#569: a pipeline's thread limit falls with its registers, 448-576 on the M1),
  on Vulkan at most `LoweringOptions.MaxWorkgroupThreads` (maxComputeWorkGroupInvocations; only 256 is guaranteed, #475): bound any workgroup above 256 by it;
  `bench/results/s232/ptx_bench.cpp` times a dumped kernel's PTX alone. TopK profile rows show `[k of len]`.

- Token ids (#611): the embedding `Gather` kernels read their table unchecked on every provider, so ids are validated once per call at the
  boundaries instead (`TokenEmbeddingRows.Of(graph)`: the smallest weight table the token input gathers directly or through reshapes;
  `InferenceSession` / `MultiSequenceDecoder` / `PackedBatchRunner` check, the engine rejects prompts against `IBatchDecoder.EmbeddingRows`).
  A new entry point that feeds caller ids to a graph must check them too.
  Per-layer tables with fewer rows than the vocabulary (HF Gemma 3n) are gathered with ids mapped to row 0 past them (#614, `PerLayerTokens`),
  so they do not lower the bound.

- Small lookup tables in kernels (#1277, benchmarks §368): never index a local array or a vector by a runtime value (`const int kv[16]`,
  `uint4 kv; kv[n >> 2]`). NVRTC puts such arrays in local memory and rebuilds them on every call, and the Vulkan drivers' dynamic extracts are
  not much better: the IQ4 codebook lookup made IQ4_XS's split-K matvec 130x and IQ4_NL's int-dot matvec 15x slower than Q4_0's. Pack the
  table into words and pick the word with selects (`iq4_bytes`, common.slang), or on CUDA permute bytes (`iq4_pair`: `__byte_perm`, 7 per 8 codes).
  Metal is the opposite (#1299, benchmarks §390): Apple's compiler serves a local array well when a function indexes it once
  (`iq4_value` / `iq4_code`, one lookup per call, under `SL_TARGET_METAL`). The selects, or one array indexed several times in a function,
  made the IQ4_XS f32 matvec 1.8x slower on the M6. Measure each target on its own GPU before sharing such a decoder.
- Output buffers come from a reused arena: a GPU kernel that leaves part of its output unwritten gives a right first run and drifting later
  runs (#111, rank-3 `Gather` tables; now gathered as `[V, prod(rest)]` rows). Tests for such ops should run two steps with different inputs.

- Slang is called through `SlangKernelSession` (raw COM vtables; releases on the worker that owns the global session), not SlangShaderSharp's
  wrappers: those release native objects only in finalizers, and its span `CreateCompositeComponentType` never releases its components'
  references, so each compiled kernel leaked its session (4.2 MB+; #432). `SlangCompilerMemoryTests` checks it. The global sessions (~190 MB each, one per
  compile worker, up to 8) are raw pointers too (`SlangGlobalSession`, created on a job's first `SlangWorkerPool.Session`): a worker idle for
  `SHARPLIGHT_COMPILE_IDLE_MS` (5000; negative = never) releases its session, returns the freed heap to the OS (`NativeHeap.Trim`: glibc `malloc_trim`,
  macOS `malloc_zone_pressure_relief`, Windows `_heapmin`; on Linux without it ~1.1 of 1.5 GB stay resident) and ends (#640: 1.5 GB -> 43 MB
  anonymous on Linux after a load's compiles; macOS, #672, docs/c-api.md "Compile sessions on macOS": a cold Gemma 4 12B Metal load's malloc in use
  1090 -> 20 MiB, footprint 1.96 -> 1.34 GB, 0.83 GB with `MallocSpaceEfficient=1`; a prepare releases them on return, `TrimCompilers`).
  `SlangCompilerMemoryTests` read malloc's live bytes on macOS (`malloc_zone_statistics`), the footprint is only printed there.
  `malloc_trim` does not shrink glibc's per-thread arena tops, which stay resident below the dynamic trim threshold (up to 64 MiB): on NVIDIA Vulkan
  ~450 MiB "free" stayed in 83 arenas after a C API prepare + unload. The C API engine fixes the threshold at 128 KiB (`NativeHeapPolicy`, #681,
  docs/c-api.md "Native heap"; `SHARPLIGHT_MALLOC_TRIM_THRESHOLD`); Studio / the server don't. `mallinfo2` / `malloc_info` tell free from live.
  Compile workers are background threads: a Slang compile still running when the native library's static destructors run at exit
  segfaults (exit 139 after every test passed, #853). `SlangWorkerPool.Shutdown` (ProcessExit hook of `Shared`; Vulkan tests' `DeviceTeardown`
  calls it first) fails queued / later jobs with `OperationCanceledException`, releases no more sessions and waits (30 s) for running ones.

- SPIR-V optimization (#1112): `SlangKernelSession` compiles SPIR-V at optimization level 0, so Slang never runs spirv-opt and never loads
  `slang-glslang` (SPIRV-Tools). Applications leave that library out (`src/Sharplight.Shaders/buildTransitive/Sharplight.Shaders.targets`,
  imported for project references by `Directory.Build.targets`; `SharplightKeepSlangGlslang=true` keeps it; C API packages and the
  CLI / Studio publishes lose 6-10 MB per runtime). Before #1112 Slang 2026.22 opened it as `libslang-glslang-2026.22.so` / `.dylib` on Linux
  and macOS but as `slang-glslang.dll` on Windows (`slang-glslang-compiler.cpp`), and SlangShaderSharp ships the unversioned names, so only
  Windows ran spirv-opt: its SPIR-V differed from every other OS under the same kernel cache keys. Level 0 gives the old Linux / macOS bytes
  (8 kernels compared on macOS, with and without a versioned copy present), so stored code and cache keys stay valid. With spirv-opt (a
  versioned copy and the default level, Mac mini): compile time the same within noise (~0.8 s for the 8 kernels), output 159 -> 190 KB:
  `data.slang:gather` 4312 -> 2964 bytes, `quantize_q8_1` 4644 -> 3892, but `gemm_sk` 18440 -> 37520 and `mmvq` 16648 -> 24916 (unrolled).
  Run-time effect measured in #1137 ([benchmarks/1137.md](../benchmarks/1137.md), RTX 4090 NVIDIA Vulkan and lavapipe): no step faster beyond
  noise, Qwen3-8B Q4_K_M 4-row decode +13.5 % (the unrolled int-dot `mmvq` launches +7-37 %), cold-load pipeline creation ~3x, Slang time
  +20-35 %; smoke tests pass. So it stays off. To re-measure (new Slang / driver): `bench/results/s1137/spirv-opt.patch` + `run.sh`.
  Turning it on would need the optimization level in the kernel cache key (`SlangCompiler` key / `CompilerId`), the versioned file name in
  every package, and the package exclusion removed.
- Batch invariance across sequences (#1453, `CompileOptions.BatchInvariant` / `LlmLoadOptions.BatchInvariant`, toggle `SHARPLIGHT_BATCH_INVARIANT`):
  a serving step's per-step form choices make one sequence's logits depend on the others in the step. Covered: causal multi-sequence
  attention takes its form per run (`PerRunAttention`: the mixed pair at every step, runs < `MixedFlashMinRunRows` on split-K decoding with
  `DEC_INVARIANT_ROWS` = the step's rows, so key ranges follow a row's own keys, merged by `decode_combine` with `MIX_RUN`; longer runs on
  `attn_prefill_native.cu`), CUDA native flash only (the generated flash kernels' causal key ranges would share the scratch); the split
  partials of all rows take `PerRunDecodeScratchBytes` (the split cap follows the step rows). Always on: the 256-thread row norm of rows that
  also take 1024-thread workgroups sums in the wide order (`RowNormKernelSource.ReductionLanes`; `SHARPLIGHT_NORM_INVARIANT=0` off).
  Dense matmuls of 16-bit / Q8_0 / K-quant weights (#1471, `BatchInvariantMatMul`, CUDA): `MatMulPlan.BatchInvariant` = gemm_cm2 on the f16
  copy from one row (`GemmMinRows` 1; no matvec / int-dot / skinny / int8 GEMM / library / native f16 or K-quant decode GEMM / multi-output
  group) with one K split for every row count (`BatchInvariantSplitRows`: the split of 32
  rows; partials reduced in split order). gemm_cm2's per-output sum does not depend on its token tile (one 64-value K block, MMAs chained in
  K order, ranged f16 rows scaled per row). NVFP4 dense is row-invariant in every compile since #1110 where the FP4 MMA serves (Blackwell);
  without it (Ada) only in batch-invariant compiles (gemm_cm2; plain ones switch from the int-dot matvec to a GEMM at 9 rows, #1635).
  Larger batches of such plans sum the same split in one workgroup (#1484, `MatMulPlan.SliceMinRows`, `BatchInvariantSliceRows`): gemm_cm2
  with `GEMM_SLICES` S zeroes its accumulators per K slice (split-K's KS, same GBK), adds each slice into an f32 running total in slice order
  (= `splitk_reduce`'s `((0 + p0) + p1) + ...`) and stores `MM_STORE(total * X_RS inverse)` as the reduction does — no partial scratch, no
  reduce launch, bit-identical (`BatchInvariantSliceTests`). Rule: from the rows whose 32-row tile grid covers half a wave (S <= 4) / a
  wave (S > 4), 48-row tiles once their grid fills a wave; 64-row tiles measured slower, 128-row (4 x 4 fragments per warp) spills.
  Keep the slice form's GBK equal to the split launch's (both 64: `GemmBlockK` 64, K % 64 == 0) or KS and so the arithmetic differ.
  Gate / up pairs (#1584, `LowerBatchInvariantDualMatMul`, `SHARPLIGHT_BATCH_INVARIANT_DUAL=0` off): the dual gemm_cm2 with the group as `epi2`
  — split-K dual (`DUAL` + `SPLITK`: w's partials, then w2's, as two [S][T][N] sets) + `splitk_reduce_dual` below `BatchInvariantDualSliceRows`
  (the single rule on 2 N columns), `DUAL` + `GEMM_SLICES` above, `DUAL_STAGED` when S = 1; X_RS inverse on both sums before `epi2`.
  Bit-identical to two products + the group's launch (`BatchInvariantDualTests`); falls back to those when the plans differ (split, format).
  Block-scaled FP8 (#1472, `BatchInvariantFp8`, `BatchInvariantGemmForms`): the hand-written FP8 GEMM on quantize_fp8's E4M3 rows from one
  row (`Fp8GemmMinRows` / native min 1, gate / up on its dual form from one row, no fused matvec / skinny GEMM): every tile form of
  `gemm_fp8_native.cu` and the tiles of `gemm_fp8_tma.cu` sum an output alike, so tile height / width, tensor copies, dual and multi-output
  agree bit for bit: in the block-scaled UE8M0 mode (`Fp8BlockScaled`, kept under the option since #1507) every block-scaled MMA into one
  running accumulator, then the weight rows' mantissa factors (#1339) after the K loop (`gemm_fp8_native.cu` `F8N_BLOCK_SCALED` via
  `NativeFp8BlockScaledTiles`, only under the option; `gemm_fp8_tma.cu`'s 128- and 256-row `F8N_WIDE` tiles; `BatchInvariantFp8BlockScaledTests`),
  without it (plain mode) a K block's MMAs into a fresh accumulator, then one fma by the two scales. Off under the option:
  `gemm_fp8_decode.cu` (K split across warps), the generated gemm_fp8 + split-K, stream-K (`NativeFp8StreamK`), bf16 output / delta / conv-v stores that start at a row count
  (`GemmOutputBf16MinRows` with storeMin > 1, `DeltaOutputBf16MinRows`, `PlanConvValueBf16`). FP8 weights the native GEMM does not take
  decode on gemm_cm2 (`BatchInvariantMatMul`). Kept under the option since #1648: the residual add in the prompt tiles' store (#1149
  `UseResidualFp8Gemm`, `F8N_RES`: one `__fadd_rn` of the same product, the norm's add for the decode rows; split products add it to the
  slices' total, also in `gemm_fp8_native.cu`, which allows `F8N_RES` with `F8N_SLICES`). Kept since #1697: the dual pair's E4M3 store (`Fp8StoreMinRows`, `QOUT`) and norm-written
  E4M3 copies (`AddFp8CopyOutput`): both code the f32 values the f32 form would store with quantize_fp8's arithmetic (`f8n_qscale` /
  `f8n_e4m3` = `e4m3_group_scale` / `e4m3_code`; a group maximum does not depend on its reduction order, a power-of-two scale's inverse is
  exact), so the prompt rows' copies equal the decode rows' quantize_fp8 bit for bit (`BatchInvariantFp8CopiesTests`; the store from
  1,536 rows under the option, `BatchInvariantFp8StoreMinRows`: its 128-output tile pairs lose at 512-768 rows, benchmarks/1697.md;
  `SHARPLIGHT_BATCH_INVARIANT_FP8_QSTORE=0` / `SHARPLIGHT_BATCH_INVARIANT_FP8_NORM_COPY=0` turn them off under the option). Keep any new
  in-producer E4M3 coding on those helpers' exact arithmetic. Plain compiles (#1779) run the store only at the steps whose tile-pair
  walk takes no costly extra wave (`Fp8StoreServes`: 2 · ceil(P / S) vs ceil(2 P / S) f32-unit waves, P = ceil(rows / 128) · N / 128,
  or 12+ f32 waves), a set that is not one row range: producer-written E4M3 copies carry a `Written` predicate (`_fp8Copies`), the
  readers quantize the other steps (`Fp8StoreWaveRuleCodeTests` checks the two cover complementary steps).
  Their fixed K split (#1508, `BatchInvariantFp8Split`): products whose decode grid (64 weight rows per block) does not fill two waves,
  counting a q / k / v group's siblings (they run side by side on the concurrent lanes), take S equal slices of whole K blocks at every
  row count: up to `BatchInvariantFp8SplitLaunchMaxRows` (16) rows `gemm_fp8_native.cu`'s split launch (`F8N_KS`; the tile's last block
  adds the partials in slice order, arrival counters from `SplitArrivals`), above that every tile form with `F8N_SLICES` (fresh
  accumulators per slice, `__fadd_rn` into a running total): bit-identical (`BatchInvariantFp8SplitTests`). Split launches above 16 rows
  and splits sized per product alone made steps slower (benchmarks/1508.md). At most `BatchInvariantFp8MaxSplit` (4) slices (#1640: on 170 / 188 SMs the two-wave target took o 8 / down 6, slower than 4 / 4). Split products' 128-row prompt tiles run `gemm_fp8_tma.cu` with `F8N_SLICES` (#1640, `NativeFp8TmaSlices`: only with the copy warpgroup `F8N_WG`, the total's 64 extra floats spill the 168-register 9-warp form; also the q / k / v multi-output form, `MultiGemmTallPart.KSplit`; never the 256-row `F8N_WIDE` tiles), else `gemm_fp8_native.cu`'s. Block-scaled split products: each slice from a fresh accumulator, the factors on the total (`F8N_KS`: in the fix-up).
  Dual gate / up pairs (no split) up to `NativeFp8DeepMaxRows` (16) rows: the 32-row decode tile with a deeper cp.async ring
  (`NativeFp8DeepStages`, 4; one block per SM; #1638). Stage counts and tile shapes change only how K blocks are copied, never the sums. The
  tiles copy no activation rows past the batch (an MMA's output rows depend only on their own A rows; those outputs are never stored).
  The row norm's `ReductionLanes` forms add squares with an explicit `fma` (`RowNormKernelSource.SquareSum`): NVRTC contracted
  `s += v * v` differently in the 1024- and 256-thread kernels (`fma(v0, v0, v1 * v1)` vs `fma(v1, v1, v0 * v0)`), last-bit apart — any
  sum that must agree across kernel variants needs explicit fma, not source-level equality.
  Run lengths (#1473): flash attention is per row independent of the query tile and the chunk start, so only the 16-row switch matters;
  the engine reads `IBatchDecoder.MinPromptRunRows` (16 with the option) and keeps every prompt chunk at least that long and leaving
  none or at least that many rows (`InferenceEngine.WholeRunChunk`; a prompt waits for a step with room instead), reuses / attaches at
  most up to that many rows before the prompt's end (`ComputedPromptRows`), and raises the latency-bound floor to two runs. A reused row
  must also have been computed in the form the new prompt computes it alone (KV depends on it): `WithAttentionForm` adds a prefix-cache
  key over the split-K rows (decode rows from the prompt's end; a short prompt's rows from 0) to `EngineSequence.Content`, so block hashes
  and slot reuse (`SameContentUntil`) keep flash and split-K rows apart (a short prompt never reuses a long one's rows, the next chat turn
  reuses the earlier prompt but not its answer). Split-K decoding is run-length invariant (`ShortPrompt_DoesNotDependOnItsRuns`), so short
  prompts may be cut anywhere. Replays of preempted contexts (#1530, `ReplayRunChunk`): the prompt part of a long prompt replays in
  whole runs that end at the prompt's end (never across it), the decoded rows (and a short prompt's) in runs of at most 15 rows (split-K);
  a replay attaches cached blocks only up to a whole run before the prompt's end
  (`ReplayBlockLimit`). Bit-identical logprobs after 16 preemptions: `Generation_DoesNotDependOnPreemption` (were 7e-4 .. 0.3 apart).
  Check with `ServingBatchInvarianceTests` (Families, CUDA; exact, Qwen3-8B-FP4 with bf16 and Q8_0 heads, Qwen3.5-0.8B bf16, Qwen3-8B-FP8
  up to 40 sequences = 2,040-row prompt steps; engine chunking / cache hits: `Generation_DoesNotDependOnChunkingOrCacheHits`,
  `Generation_DoesNotDependOnPreemption` and `ShortPrompt_DoesNotDependOnItsRuns`, also Qwen3-8B-FP8, Qwen2.5-0.5B / Llama-3.1-8B bf16), `BatchInvariantPromptRunTests` (Serving) and `Fp4BatchInvarianceTests` (K = 4096 past the SM count).
- Sharplight.Vulkan.Tests also runs on the CUDA provider with `SHARPLIGHT_TEST_PROVIDER=cuda` (same lowering, NVRTC).
  Speculative (MTP) output equals plain decoding only while row-invariant compiles reproduce the plain single-row
  arithmetic bit for bit. Driver contraction differs per kernel variant and per compiler (NVIDIA Vulkan, RADV and NVRTC
  each differ; #10, benchmarks §123), so after touching matvec / int-dot sums run `*RowInvarianceTests*` on both providers
  and `VerificationRowInvarianceTests` (in sharplight-server's Engine.ModelTests since #1947; build it with `-p:SharplightSource=local` to test
  this checkout — package builds test the pinned engine, #2923). A kernel form that shares work among rows (fsel's rows form, #2886) must
  not serve row-invariant passes: they run it with one row per workgroup (`FSR_SOLO`, `RowInvarianceTests.SparseCachedAttention`). Row-invariant sums must not imitate what one driver makes of the plain
  expression: give plain and row-invariant SPIR-V compiles the same explicit `fma` / `precise` form (mmvq.slang
  `MQ_FMA_CHAIN`, #102). The Families test needs `~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-{Q8_0,Q4_K_M}.gguf` (unsloth/Qwen3-0.6B-GGUF).
  Verification speed: Q8_0 / FP8 verification rows run the f32 split-K matvec at 2-8 columns; on NVIDIA Vulkan that is slow
  unless a workgroup computes several output rows (`InvariantSplitKMatvecRows`, #153, benchmarks §131; check SpecBench k = 1 / 3
  after touching matvec lowering or after driver updates: a slowdown there once went unnoticed for two weeks).
  Projections sharing x (q / k / v) run one `matvec_sk_multi` launch at one row and in the row-invariant 2-row bucket (#156, benchmarks
  §216; `SHARPLIGHT_MULTI_MATVEC_MAX_ROWS`, run `SharedInputMatMul` with it at 8 too); each member keeps its own launch's K split, rows per
  workgroup and fma chain (`MultiMatvecVariant`), which keeps it bit-identical. Judge launch merging by unprofiled steps: timestamps keep
  separate launches from overlapping, so `--profile` sums overstate the gain. Int-dot members (SPIR-V, `MQ_FMA_CHAIN` formats) run as one
  mmvq.slang `mmvq_multi` launch the same way (#470, §158.8: each member's own subgroups per row, packed as row teams; recorded by
  `EmitIntDotMatvec(member:)` in `MultiGemmGroup.IntDotParts`; `SHARPLIGHT_INTDOT_MULTI_MATVEC=0` off): neutral on 8B / 14B steps, a
  little faster on recording-bound small models. `bench/*` projects are not in Sharplight.slnx: build them
  explicitly before an A/B, or it measures stale binaries. The Vulkan index of fedora-blackwell's NVIDIA GPU moves (1 as of #404, 0 on 2026-12-01): read it from `vulkaninfo --summary`, and check the device in each result line.
  q / k / v with a bias row (Qwen2.5, gpt-oss-20b): their single rows' fused-bias launches (`LowerMatMulBias`) are recorded in
  `MultiGemmGroup.BiasMatvecParts` and replaced by the MULTI_BIAS form (`EmitBiasMultiMatvec`, #60, benchmarks §215); under
  `RowInvariantRows` that fused-bias launch uses `MV_FMA_CHAIN` like the buckets (`RowInvarianceTests.SharedInputBiasMatMul`).
  CUDA C++ split-K matvecs (`matvec_sk`, `matvec_sk_multi` members) sum all of a thread's accumulators in one transposed xor butterfly
  (`mv_wave_sums`, `MV_XSUM`, #77, benchmarks §238): bit-identical to Slang's CUDA `WaveActiveSum` per value, 4-row verification steps
  9-12 % faster on Qwen3-8B (27B on the RTX PRO 6000: 6-8 %, #508 §277); `SHARPLIGHT_MV_XSUM=0` off. Their 2-8-row buckets then take 4 output rows per workgroup (dual pairs 2; `InvariantSplitKMatvecRows`, #604 §321): x is re-read per workgroup and no longer fits in L1 at K = 17408 (27B FP8 4-row step -12 %, level with the skinny GEMM; `SHARPLIGHT_CUDA_MV_INVARIANT_ROWS=0` off). What is left of the gap is launch overlap: the plain compile gains 1.25 ms from concurrent launches, the buckets 0.5. A new reduction there must keep each value's pairwise tree (offsets 16 .. 1).
  Vulkan on NVIDIA Blackwell and Ada does the same (feature `subgroup_sum_tree`, #510, benchmarks §283: MTP k = 3 on the 27B +9-10 %) with offsets 1 .. 16, the tree
  NVIDIA and RADV give `WaveActiveSum`, and the explicit `dot8_dual` sum for gate / up pairs (code next to the butterfly changes how the compiler contracts
  the plain one). Byte-identical to `SHARPLIGHT_MV_XSUM=0`; `RowInvarianceTests` checks it per case. Ada has the same tree and contraction
  (#616, §377: PCI ids 2680-28FF, row-invariant 2-4-row steps -3 to -13 %); RADV and Hopper stay off (unchecked). Timing it with BatchBench needs
  `SHARPLIGHT_ROW_INVARIANT_STEPS=0` since #794 (`bench/results/s616/run.sh`), or its non-speculative steps take the plain kernels.
  Plain CUDA compiles use those buckets for block-scaled FP8 too (`PlainMatvecRows`, #509 §280: 2 rows on Blackwell, up to 4 on ≤ 128 SMs, bounded by K; Qwen3-8B-FP8 2 rows -7 %),
  and for f16 / bf16 on Blackwell with ≤ 128 SMs' rows on any SM count (#609 §280.4: 82 SMs, bf16 2-4 rows -2 to -4.5 %, pairs to K = 5120;
  #619 benchmarks/619.md: RTX PRO 6000 188 SMs, -3 to -7 % at 2-4 rows, the 14B's 3-4 rows level to -1 %);
  plain Vulkan compiles on Blackwell (`subgroup_sum_tree` + `aligned_skinny_loads`) put FP8 up to 3 rows there, pairs and any K included (#617, benchmarks/617.md: 2 / 3 rows -8-9 / -4-9 %);
  `SHARPLIGHT_FP8_MATVEC_ROWS=0` / `SHARPLIGHT_HALF_MATVEC_ROWS=0` = the skinny GEMM from 2 rows. A rule there must depend on K only, or matmuls sharing x stop sharing its f16 copy.
  Single-row f32 matvecs of a single matrix (`matvec`, `matvec_sk`, `matvec_sk_multi` members) take the chain on every target, in plain compiles
  too (#443, #284): Blackwell's Vulkan compiler contracts the plain sum differently in `matvec_sk` and `matvec_sk_multi`, and the RTX 4090's Vulkan
  compiler (K < 1024) and NVRTC (also one output row per workgroup) contract it into another sum than the chain of row-invariant compiles.
  `RowInvarianceTests` therefore compares every case with a plain compile (`againstPlain`); keep K < 512 shapes in its cases. Blackwell: §252 (RADV and Vulkan decode: §252.1).
  Q8_0 single rows (#157, benchmarks §158): `CompileOptions` / `TaskLoadOptions.ExactSingleRowActivations` (`bool?`, no env var) — null =
  int-dot matvec on SPIR-V (Vulkan verification rows then run at int-dot speed; RTX PRO 6000, 27B: k = 0 +4 to 7 %, k = 3 +31 to 36 %, §158.6; RTX 4090: one row 2.5 % slower, 4 rows 12-13 % faster, §158.7), f32 matvec on CUDA / Metal (faster there); true / false
  force it (CLI `--exact-q8`, BatchBench / SpecBench `--exact-q8 1|0`). Greedy output of Q8_0 models differs between the two forms.
  Every int-dot format whose single rows run `mmvq` needs its `add_chunk_fma` (explicit chunk sum, accumulation included) in mmvq.slang, and
  its row-invariant rows must stay within `IntDotMaxRows` (#440: Q4_0 / Q5_0 / zero-point formats lacked the former, Q8_0 at 5-8 rows on Vulkan
  the latter); add a new format to `RowInvarianceTests.IntDotCases`. Causal attention keeps up to `InvariantRows`
  rows on the single-row kernel (`SplitRows` / `FlashWhen`, #450, benchmarks §251); flash attention rounds differently.
  Plain causal steps (all runs together) below `FlashRowsFor`'s rows stay on split-K decoding too (#546, §292: 16 x compute units / (3 (2 HKV + HQ)),
  above 8 only; on CUDA only where the hand-written decode kernel runs — since #679 (§294) it also takes the narrow groups the fused-combine `decode` had, `SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1` restores that); `SHARPLIGHT_ATTN_FLASH_ROWS=n` (0 = 8 rows per run, as before)
  for A/Bs; `bench/VerifyStep ... plain <runs>` + `bench/results/s546/run.sh` time such steps.
  Sessions follow the one-run rule (#885): flash from `max(FlashRows, RunFlashRows = 8)` rows, and without flash attention (subgroups other than
  32 lanes: RADV iGPUs' 64, llvmpipe's 8) split-K decoding up to `min(DecodeMaxSequenceRows, sliceRows)` rows as in multi-sequence compiles; before,
  a session's 5-64-row prompt chunks took flash or the per-(head, query) kernel there while the one-slot decoder took `decode`.
  The same holds between a kernel's single-sequence, multi-sequence and rollback compiles: NVRTC contracted `conv1d_tokens`' plain tap sum
  differently in each (#438: session vs decoder prompt logits of the 27B), so recurrent kernels' sums of products need explicit `fma`;
  `RecurrentFormInvarianceTests` compares the forms bit for bit (add new recurrent ops to it). AQLM `codebook_matmul` (1-8 rows per tile) likewise multiplies each
  input group as an explicit `fma` chain (#1290: the RTX 4090's NVRTC fused another product of the plain sum in the 2-row tile than in the 1-row one;
  `AqlmCodebookTests` checks each row against its single-row product). A program compiled with `RowInvariantRows`
  holds two lowerings of each GPU segment (#794, `RowInvariantSteps.Merge`, `KernelProgram.PlainStepLaunches`): the row-invariant one for steps
  binding `WellKnown.RowInvariantStepSymbol` 1 or not at all, the plain one (`GraphLowerer` with `plainRows`) over the same buffers for steps binding 0;
  `MultiSequenceDecoder.Step` binds 1 only when an input is `Speculative`, so its 2-8 row prompt chunks equal a session's (#536 was that limit;
  `SHARPLIGHT_ROW_INVARIANT_STEPS=0` restores it; `VerificationRowInvarianceTests` 516 / 520 / 3 / 6-token cases, `RowInvarianceTests.Check` binds 0 against a plain compile).
  A new lowering that holds launch state across segments' buffers must keep `Merge`'s mapping (weights / constants / states by identity, inputs / outputs / scratch by name). Choices a multi-sequence or row-invariant compile makes for larger steps must
  match the session's (#485): `fa_mqa` splits keys up to `DecodeMaxSequenceRows` rows in single- and multi-sequence compiles alike, and shared f16 activation copies are keyed by the plain compile's first row too (`QuantizedActivations(plainMinRows)`, `Plain(...)`),
  since a shared copy forms multi-output GEMMs, which round differently from separate launches.
- Producer predictions of the readers' activation form (`PrefillCopyCode`, `Int8GemmMinRows`, `Q8ReaderRow`, ...) run before the readers'
  weights are bound: take the type through `ReaderWeightType` (the repack `ChooseRepack` will choose, e.g. Q8_0 → Q8_0R), never the graph
  type, and int8 GEMM readers through `TakesInt8Gemm` (also integer QDQ products); #1702 found every Q8_0 prompt reader mispredicted as f16.
- `Reduce` (spatial.slang `reduce`) puts one workgroup (or one subgroup) on each output. Max / min of at most 16 outputs over at least
  64 Ki values split over 4-256 workgroups per output plus a second `reduce` over the partials (#1716, `ReduceSplit`; exact in any order,
  `SHARPLIGHT_SPLIT_REDUCE=0` off); sum-like modes keep one workgroup (their summation order would change). A whole-tensor max of 1.2 M
  values took ~270 µs on one workgroup. A max and a min of the same value over the same axes (DynamicQuantizeLinear's pair) are one
  lowering unit (#1726, `FoldMinMaxReduces`: the earlier unit absorbs the later one): when they split, `reduce_minmax` reads x once into
  both partial rows and a second `reduce_minmax` (MM_PAIR) writes both outputs (`SHARPLIGHT_MINMAX_REDUCE=0` off).
- Grid limits (#2467): CUDA allows 2^31 - 1 workgroups along x but only 65,535 along y and z (many Vulkan devices too; WebGPU folds its own
  grids, `WgslGridFold`). A kernel with one workgroup per row on y must fold: `Grid.Rows(x, rows)` puts rows past 65,535 into z and the
  kernel reads `FOLDED_ROW(gid)` (attention.slang: `main` without SPLITS, `combine`, `decode_combine`) and returns past its row count.
  Video transformers reach this at default sizes (Wan 1280x720x81: 75,600 rows); `LongRowsAttentionTests` covers 70,000 / 119,056 rows.
  #2472: `fa_mqa` folds its row planes onto x instead (`Grid.DecodeRows`: x = group + plane · `DEC_GROUPS`; z stays the key ranges,
  which a mixed step's decode half also splits at many rows), and the batched flash forms (`fa` / `fe` / `fes` with `SEQ_ROWS`) fold
  their z (sequences × key ranges) onto y (`Grid.Sequences`, unfolded by `SEQ_UNFOLD` at the kernel's start: blocks per sequence are
  a compile-time constant). Still on y unfolded: `main` with SPLITS (few rows, asserted) and `decode` (its rows are bounded by the decode
  row limit or the step's rows; the hand-written CUDA decode kernels have their own grids).
- Sparse attention (a selection input: Qwen4 QSA, `IndexerTopK`; #2659, docs/benchmarks/2659.md): `EmitSelectedAttention`. Passes up to
  `SelectedSplitRows` (at least `SplitRowsOf`, more while the partials fit 16 MB, at most 64) run `main` with SPLITS over the selection's
  entries (whole 128-entry chunks per split, at most 32) and `combine`; longer passes run `fsel` (`SparseFlash`: f16 / quantized caches, or f32
  under reduced precision, CUDA and Vulkan with 16x16 f16 fragments, at most 16 query heads per KV head, no compressed cache / score biases /
  masks / per-row sinks): one workgroup per (row, KV head), the group's heads as fragment rows (padded to 16), 16 gathered keys per tile,
  one pass that rescales the accumulator rows in registers (`FSL_ONEPASS`, CUDA and `MatrixMmaLayout` Vulkan; else a max / sum pass first).
  `fsel` first lists the row's valid entries (0 ≤ s < row position) in shared memory in selection order (`FSL_COMPACT`, #2773; selections
  up to 4,096 entries) and visits only their full tiles: a 256-deep decode row of Qwen4 has 16 full tiles of its 2,048 + 3 entries instead of 129.
  Decode-sized passes past the row-invariant rows (`SplitRowsOf`) take fsel's split form (`FSL_SPLITS`, `SparseFlashSplits`): the listed tiles
  in S contiguous ranges (grid z; the row is gid.y, so no folded grid), each workgroup writing `main`'s SPLITS partial layout for `combine`;
  S = 16 / 8 / 4 / 2 while HKV · rows · S ≤ 768 and a full selection gives each split ≥ 2 tiles (Qwen4: up to 24 / 48 / 96 / 192 rows). 2x
  the workgroups (1,536) or half (384) were slower at 64 rows, and 32- / 64-key tiles too. `SHARPLIGHT_ATTN_FSEL_SPLIT=0` /
  `SHARPLIGHT_ATTN_FSEL_COMPACT=0` restore the #2659 forms.
  Passes past the split forms (prompt chunks) over an IndexerTopK selection run fsel's rows form (`FSL_ROWS`, `SparseFlashRows`, #2886,
  docs/benchmarks/2886.md): one workgroup per (R consecutive rows, KV head), R = 32 / G (Qwen4: 4 rows x 8 heads = two 16-row fragments,
  `FSL_M` 32), over the union of the rows' selections, so each key tile is gathered once for R rows. The union is built per window of
  4,096 positions (`FSR_WORDS` 128 bitmap words per row, OR-ed, popcount prefix per word; tile entry k found by binary search), entries in
  ascending position order with a per-entry row mask that skips the other rows' scores. Positions count once, hence IndexerTopK selections
  only (distinct positions); rows of other sequences in a block are taken in turns. K / V go through registers: a tile's V loads during
  its Q·Kᵀ, the next tile's K during P·V. 16-key tiles (32 / 64 slower; 32 keys at M 32 exceeds 48 KB of static shared memory). Not in
  batch-invariant compiles. Occupancy decides (#2687, docs/benchmarks/2687.md): the form's fslS holds only the tile's scores and stages the
  output 16 dims at a time, and with 128-word windows a Qwen4 workgroup takes 33 KB instead of 42 KB, so three share an SM instead of two
  (fsel −15 to −18 %); keep the form's shared memory there when changing it. `SHARPLIGHT_ATTN_FSEL_ROWS=0|16|32` (0: one workgroup per row), `SHARPLIGHT_ATTN_FSEL_WINDOW_WORDS` (tests;
  not below 4 on NVIDIA Vulkan, docs/notes/vulkan.md).
  Each form computes a row independently of the pass's other rows, but the forms round differently: batch-invariant compiles take unsplit `fsel`
  (else unsplit `main`) for every row count. Compressed attention and the score-bias / per-row-sink plans stay on unsplit `main`.
- IndexerTopK mean groups (Qwen4 QSA; #2660, docs/benchmarks/2660.md): with `BLOCK_KEYS` (`GraphLowerer.IndexerBlockKeys`: raw keys, no
  compressed cache / candidates row, 1 / 2 / 4 / 8 heads, D a multiple of 16 dividing 256, group-aligned slots / pages) `index_block_keys`
  writes each group's normed, rotated mean key once per launch into `indexer-block-keys` (f32, at the group's first cache row / group:
  cache rows / group × D), and `index_scores` is a SIMT tile product (32 rows × 4 heads by 64 groups, 32 channels per stage; a tile with
  rows of several runs takes them one run after another). Before, every (row, group) rebuilt the mean key, its norm and its rotation
  (~3,000 key loads): 351 ms per layer at pp32K. Rows with at most budget / group candidate groups are not scored at all (every form).
  The sums keep the per-row form's order (squares in channel order, dot products in 8-channel partials), yet the selections still
  differ in rare near-ties (FMA contraction): Qwen4-35B-A3B's logits are that sensitive (a 1.2e-7 relative score change in the old form
  gives mean KL 1.1e-2, the new form 5.7e-3; PPL unchanged). `SHARPLIGHT_INDEXER_BLOCK_KEYS=0` keeps the per-row form.
  `index_block_keys`' grid has one row per run (`BK_RUNS`: the runs table, the run's last row; #2897). One row per query row launched about
  2.4M empty workgroups for a 2,048-row chunk, 2.5 ms per layer at any depth. Recomputing every complete group per launch costs 4-7 µs at
  6K deep, so no cross-step cache is kept. `SHARPLIGHT_INDEXER_BLOCK_KEYS_RUNS=0` keeps the per-row grid.
  Decode (#2689, docs/benchmarks/2689.md): when every row of a step is alone in its run (a single row; multi-sequence: runs table rows ==
  query rows, `lone` in `LowerIndexerTopK`) `index_scores_row` replaces both launches (`IndexerRowScoreLanes`: subgroup operations, 16
  lanes per group, 8 when D is not a multiple of 128; each lane holds D / lanes channels of the mean key, norm squares and head dots
  summed by xor shuffles, neox partners and the group's rotation angles (POOL_ROPE / 2 / lanes per lane, so no lane computes a sin / cos
  twice) read by shuffles). Mixed steps keep block keys + tiles (no per-row skipping: the row kernel would launch T × groups / 16
  workgroups). The fused read of the f16 keys is DRAM-bound at depth (8 MB per layer at 32K); a persistent f16 block-key cache state
  would cut it 4x (follow-up). `SHARPLIGHT_INDEXER_ROW_SCORES=0` = the #2660 launches.
  `index_select` with subgroup operations and no candidates row (`SELECT_SG`, `IndexerSelectMacros`): workgroup of 256 doubled to 1024
  (Metal 256, `MaxWorkgroupThreads`) while a thread would keep more than 8 keys, keys in registers (`SS_KEYS` ≤ 32, else re-read), the
  exact KG-th key in 11 + 11 + 10-bit radix passes over 2048 double-buffered bins (suffix sums through subgroup prefix sums), groups
  above it / ties at it marked in two shared bitmaps, listed in index order by popcount prefix sums: the same output as `radix_select`'s
  four 8-bit passes over the row in memory (21 → ~10 µs per decode row at 8K groups). What is left is a latency chain (in-kernel
  clock64: ~2-4K cycles per pass and for the listing, not bin contention; 512 threads equal, 256 slower). Keep the score loads
  unconditional (clamped index): loads behind `s < count` ternaries were issued one after another. `SHARPLIGHT_INDEXER_SELECT_SG=0` =
  the portable form.

Per-step symbols and launch conditions (#2849): a symbol that no tensor has but launches read (`_stepSymbols`, e.g. `empty_runs`,
`short_runs`, `short_context`) keys the recorded steps like a dimension; give it a default for unbound use in `Bindings` and a bound in
`CompileOptions.Bound`. `_launchCondition` ANDs a condition into every launch emitted while set; lowering one node twice under opposite
conditions is how a step picks between two whole lowerings (fusions that would change other launches' buffers — attention gate / FP4 /
f16 outputs, prefill copies — step aside while it is set). `short_context` = 1 (bound by sharplight-server's MultiSequenceDecoder for
prompt-bearing steps whose rows all see ≤ `WellKnown.ShortContextRows` positions) runs a sparse attention over an IndexerTopK selection of
at least that budget as dense causal attention and skips the indexer (`GraphLowerer.ShortContextDense`; `SHARPLIGHT_ATTN_SHORT_DENSE=0`).
