# CUDA provider

Agent notes moved from CLAUDE.md (#1065). CUDA C++ / NVRTC kernels (prompt GEMMs, int-dot matvec, attention), cuBLASLt, CUDA-only fusions, device loss. User-facing docs: docs/cuda.md. Lowering shared with Vulkan: gpu-common.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

Note (#1947): BatchBench, SpecBench, `InferenceEngine`, `MultiSequenceDecoder`'s engine-side scheduling and the speculators named below moved to Sharplight Server with the batching engine; their notes now live in the sharplight-server repository (docs/ there). The kernel and graph facts here still apply to the open code.

- Slang's `WaveActiveMax` / `WaveActiveSum` / `WaveActiveMin` on CUDA read the lane count of the active mask at run time and loop. Since
  #2441, common.slang maps the three macros (CUDA, 32-lane warps) to `sl_active_*`: float scalars take `wave_sum_f` / `wave_max_f` /
  `wave_min_f` (five unrolled xor shuffles with a full warp, Slang's path for partial masks; bit-identical: same 16 → 1 order, same `a + b`),
  everything else keeps Slang's operation (int / uint are one `redux.sync`; vectors, half). Writing `WaveActiveSum` in a kernel is fine again.
  Generic parameter names in common.slang must not collide with kernel macros (`N`, `T`, `K`, ... are macros: `SlWT` / `SlWN`). Where it
  shows: MoE router `topk_softmax` -0.6-1.2 µs per launch (benchmarks/2441.md); most other decode hot kernels are native CUDA. Row norms with an E4M3 copy take one thread per quad where 256 threads leave a partial round (2560-value rows: 640,
  `GraphLowerer.RowNormFp8Threads`). Registers instead of the shared row lost: one butterfly per value is 4x the shuffles (benchmarks/2436.md §2436.6).
- Generated elementwise kernels (#2818, docs/benchmarks/2818.md): launches of their own (not launch-batch parts) take four elements of the
  last axis per thread (`VectorElementwiseBody`): `float4` only for f32 tensors of the activation arena (256-byte aligned allocations) that are
  dense along the last axis at 16-byte aligned offsets; weights, segment inputs / outputs, shared arenas and misaligned views go element by
  element, since their buffers' alignment is not known at lowering. Targets (#2889, `VectorElementwiseTarget`): CUDA, HIP, NVIDIA Ada / Blackwell on Vulkan; not Metal / MoltenVK (no gain) nor WGSL. On the HC mixers of Qwen4-35B-A3B, fusing the
  injection with the next stream norm or writing the norm's f16 copy beside its f32 rows lost to L2 effects (the GEMM's conversion then reads
  xn from DRAM) — measure whole steps, not single kernels.
- GDN prompt rows have CUDA kernels of their own (#2312, benchmarks/2312.md). The first is `conv_tokens_native.cu`, the QK-planes form of
  conv1d_tokens (`GraphLowerer.ConvTokensNative`). A lane computes 4 channels × `CTN_TOK` rows. It loads x before the run lookup, and the
  lookup itself is warp-cooperative (ballot, then shuffles). Warps whose taps never reach before their run's first row skip the carried-state
  path. Edge warps load the state per tap: a select over a register array spills to local memory and doubled the multi-sequence time.
  The second is `delta_chunk_prep_native.cu`: mma.sync for KK^T / QK^T, then the triangular solve. It is latency-bound: one wave of
  blocks, so the kernel time is one block's chain. Since #2437 (benchmarks/2437.md, 50 → 29 µs on the 27B) the solve runs on the
  tensor cores by 16-row block rows, in two f16 parts (~22 bits), with -L straight from the KK^T accumulators and Z transposed by
  movmatrix; only each warp's 16 × 16 diagonal inverse is f32 forward substitution (`DCP_SOLVE_MMA=0` via
  `SHARPLIGHT_DELTA_CHUNK_MACROS` gives the #2312 solve back). Keep it at 3 blocks per SM: ≤ 168 registers and ~32 KB of shared memory.
  Spills came from 64-bit store addresses that nvcc hoisted out of the head loop: address rows from one base pointer.
  `delta_chunk_rows.cu` is tensor-bound at two blocks per SM: ~232 mma.m16n8k16 per warp and chunk at ~17 cycles each. At 8 × 256 rows,
  its 768 blocks need 3 waves of 376, and the third wave holds 16 blocks (~15 µs). Below that (2 × 1024, 1 × 2048) one block per SM
  leaves ~40 % of the chunk as exposed latency (#2841).
  Forms must stay bit-identical (RecurrentFormInvarianceTests), so the q / k L2 norm sums in exactly Slang's `WaveActiveSum` order: an xor
  butterfly 16 → 1 over the lanes, then the 32-channel slices summed in order from 0. The kernels need 16-byte-aligned planes and run only
  without rollback / STATE_FUSED. Toggles: `SHARPLIGHT_CONV_TOKENS_NATIVE=0`, `SHARPLIGHT_DELTA_CHUNK_PREP_NATIVE=0`.
- Cross-block steps inside one launch are no cheaper than a launch boundary (#2422, benchmarks/2422.md). On the RTX 4090, in a CUDA graph,
  a grid barrier round (an atomic arrival plus an acquire poll, 40-120 blocks) costs ~0.8 µs, and a second round ~0.6 µs. A second launch costs ~0.9 µs.
  So fusing a whole-row step (a post-norm before the residual add) into a split GEMM's store only saves the next kernel's own work.
  It also needs a co-resident grid (a cooperative launch). Measure the kernel's own cost first (skip its launch: `bench/results/s2422/skip_launches.patch`).
- cuBLASLt library GEMMs (`CudaBlas`, only with `native_gemm_f16` disabled: the hand-written f16 GEMM wins wherever both exist) use a
  32 MB workspace that no launch's `Writes` lists: in a captured graph a barrier batch's library GEMMs run on one stream
  (`CudaSegment.BatchLanes`, #606; a gate / up pair is such a batch), and `LaunchWithEdges` chains them. The workspace is one per sharing scope
  (compiled model) on the device, taken by the segments with library launches (`CudaSegment.AcquireBlasWorkspace`, shared arena, counted in
  `DeviceMemoryBytes`), since segments of different models run side by side (#607, `CudaCodeTests.LibraryGemmsOfTwoModelsRunConcurrently`).

- CUDA f16 prompt GEMM (`gemm_f16_native.cu`, #500, benchmarks §270): tensor copies (`H_TMA`, from 9.0; `SHARPLIGHT_NATIVE_F16_TMA=0` for
  `cp.async`) with a stage released and refilled right after the last `ldmatrix` of its K step (tensor copies alone -4.5 %, with the early release
  -8 % in the prototype), bit-identical to `cp.async` per tile configuration. The tile choice uses its own speeds (`s_nativeF16TmaSpeed`, fitted on the RTX
  PRO 6000, checked on the 82-SM RTX PRO 4500: 1 % off the best there, §270.6). Sweep with three passes (one 0.3 s pass is too noisy at small launches). bf16 prefill is power-cap-limited on the RTX PRO 6000 (300 W, GEMMs at 1.5-1.6 GHz): judge GEMM kernels by sustained ms and energy per launch
  (`bench/s500_gemm`), not one-shot times.
  Its stream-K launches may run on fewer blocks than SMs (#559, §309: about √(K / 64) blocks per tile where the SMs' blocks would get < 8 K steps;
  fixup estimated as 2 + blocks per tile steps; `SHARPLIGHT_STREAM_K_FEWER=0` off). Such a split can sum in gemm_cm2's split-K order, so "native vs
  generated outputs differ" is no proof the native GEMM ran: check the CUDA segment's profile labels (`CudaCodeTests.NativeF16GemmMatchesTheCpu`).
  Per-shape A/B: `BenchTests.MatMulPrefill` with `SHARPLIGHT_TEST_PROVIDER=cuda SHARPLIGHT_BENCH_SHAPES=K,N;...` (`bench/results/s898/sweep.sh`,
  `TYPES=f8e4m3_b128` for FP8; `tab2.py` reads µs from the TFLOP/s column). Checked on 82 SMs (#898, §311): no f16 cell slower. The FP8 tensor-copy
  GEMM (`F8N_SK`) takes the same rule with a fixup of 2 + 2 × blocks per tile (`StreamKCost.FewerFixupPerBlock`; `SHARPLIGHT_STREAM_K_FEWER_FP8=0` off,
  fitted on 82 SMs only, 188 SMs: #903); there it moves narrow long-K products from 64-row tiles to 128-row stream-K tiles (`bench/results/s898/fp8model.py <sms>`).
- 64 x 128 prompt tile (`H_CFG 4`, #2887, docs/benchmarks/2887.md): 2 x 2 warps of 32 x 64, four stages, tensor copies only and single matrices
  (not dual / `H_MIX`; `NativeF16ConfigUsable`), relative speed 0.7 in `s_nativeF16TmaSpeed` (`bench/s2887/fit.py` over `bench/s2887/all.sh`:
  picks 0.5 % off the fastest form on average, was 11 %). It takes narrow / short products whose larger tiles fill few SMs (Qwen4-35B-A3B's
  [2048 → 512] / [2048 → 256] at 1,000 rows 24 / 21 → 17 / 14 µs). `SHARPLIGHT_NATIVE_F16_SMALL_TILE=0` off, `SHARPLIGHT_NATIVE_F16_SPEED4`.
  Two things to know before tuning these GEMMs further on the RTX PRO 6000: (1) sustained at the 300 W cap cuBLASLt (best of 16 heuristic
  candidates, `CUBLAS_ALGOS=16` in `bench/s500_gemm`) gets 250-265 TFLOPS on [2048 → 8192] at 2,048 rows, the same as gemm_f16_native's 128 x 256
  tile, not the ~330 a one-shot profile suggests; it is 10-40 % faster only on the narrow products (64 x 64 tiles, split-K 5-8 for [8192 → 256]).
  (2) Prompt steps run at the cap (Qwen4 1,000-row step: 290 W, 1.74 GHz), so step time follows energy: a kernel made faster by hiding latency
  (low-power phases) moves the step little; compare mJ per launch (`bench_sustained.cu` prints it), not only µs.
- f16 prompt GEMM without tensor copies (Ada / Ampere, #1706, docs/benchmarks/1706.md): the tile choice (`NativeF16Estimate`) counts K steps at
  K-dependent speeds (`NativeF16WaveSpeed`: 64 x 256 is relatively fast at K ≤ 1,024, 128 x 128 at K ≥ 4,096), the store of a wave's outputs
  (`NativeF16StoreStepsPerByte`; the non-persistent blocks of a wave store together, nothing hides it) and the token tile past the last row at
  0.45-0.75 of a whole one (`PartialTileWaves`); `SHARPLIGHT_NATIVE_F16_WAVE_COST=0` restores the old estimate. The TMA estimate is unchanged.
  Products with an `H_EPI1` group compare that estimate with gemm_cm2 + the group's launch per row count (`NativeEpilogueFaster`,
  `SHARPLIGHT_NATIVE_EPILOGUE_CHOICE=0`; #1717: per binding for symbolic rows — `NativeEpilogueRows` feeds the variants' `Serves`, and
  `EmitNativeEpilogueGemm` returns the bindings they serve, which gate gemm_cm2 and the group's own launch): on the RTX 4090 gemm_cm2's 128 x 128 tiles are ~1.2x faster per tile, so the hand-written GEMM wins
  only where the group's launch (wide GELU outputs) costs more than that. Fitted on the 4090 only; LLM prefill (Llama-3.2-1B, Ministral-3B bf16)
  keeps its launches.
- Hyper-connection stream mix in the gate GEMM's store (#2819, benchmarks/2819.md): `FindStreamMixes` (last pass of `FormUnits`) marks a
  matmul-epilogue unit (f16 / bf16 weight, e.g. `up` + Sigmoid of `HyperConnections.Mix`) whose [T, S·H] output is read only by S column-block
  Slices that one plain elementwise group of output [T, H] reads (with column blocks of other [T, S·H] f32 tensors — xn — scalars, rows);
  `LoweringUnit.StreamMix`. At the head, `EmitStreamMixGemm` emits gemm_f16_native's `H_MIX` form (S boxes of stream rows per B tile, each
  thread holds a column's S products, `H_MIX_EPI2` = the generated `sl_mix` over column pairs with float2 loads, all mixes computed before
  the stores); the gate product and the mix group run under `!served` (`_streamMixServed`) for the other rows (decode).
  The group expressions are those of the separate launches (StreamMixGemmCodeTests: within 2e-4 of the output scale of them on CUDA). `SHARPLIGHT_NATIVE_STREAM_MIX=0` off, `SHARPLIGHT_NATIVE_STREAM_MIX_MIN_ROWS`, `SHARPLIGHT_NATIVE_STREAM_MIX_CONFIG` (the estimate's choice, 128 x 256 at 2,048 rows, was the fastest).
- Narrow f16 products at prompt sizes (#1283, benchmarks §371): at most 128 outputs (Qwen3.8's merged β / α [5120 → 96], routers) take the f16
  GEMM's decode form (`H_CFG 2`, 64 x 32 tiles, no K split) past 64 rows where `NativeF16NarrowFaster` estimates it faster than gemm_cm2's
  split-K + `splitk_reduce` (128-column tiles pad them; label `native narrow`; `SHARPLIGHT_NATIVE_F16_NARROW=0|1` off / always). The decode form
  is matrix-rate-bound per SM (one block per SM: its time is flat from 6 to 96 blocks, deeper rings or 8 warps change nothing), so the estimate
  counts whole waves of blocks × K / 64 against the split tiles' steps / SMs + 24; fitted on the 128-SM RTX 4090 only (Blackwell: #1304).
  It sums its K in chunks of 4 steps (`H_KCHUNK`, `SHARPLIGHT_NATIVE_F16_NARROW_KCHUNK`, #1349, docs/benchmarks/1349.md): the MMA's f32 accumulator
  does not round to nearest, so one accumulator over a whole K drifts linearly with K (5-15x split-K's rms error against exact sums). With
  chunks it is at or below split-K's error, and where split-K's K ranges are whole chunks (the [2048 → 128] router, [1024 → 32]) its results
  bit for bit: Qwen3-30B-A3B-NVFP4's PPL at 2,048-row steps is that of 512-row steps again (#1308 / §389 had called the shift noise).
  Router PPL still swings ±0.4 % at 8K tokens with any rounding-level change (§389): judge NVFP4 MoE PPL shifts at 32K tokens. The prompt tiles
  and unsplit gemm_cm2 still sum a whole K per accumulator (up to 2x split-K's error at [2048 → 1024]): #1358.
- PPL checks of hybrid DeltaNet models (Qwen3.5 / 3.8, #1329, §393): any rounding-level change moves each 2,048-token window's NLL by
  1.3-2.1 %, so the 4-window `PplBench --score-from 1024` PPL carries ±0.8 % of noise (switches flip order with the window count). Judge a
  precision switch on all 145 wikitext-2 windows (`bench/s1329/ppl.sh` with `PPL_ARGS="--tokens 1000000"`, ~4 min on the RTX PRO 6000 when the
  host is idle) and `bench/s1329/paired.py` (window-by-window ΔNLL ± standard error), against vLLM's PPL on the same ids (`bench/s1329/vllm_ppl.py`).
  The bf16 planes (#1229 / #1247 / #1300) cost nothing measurable there. The block-scaled FP8 MMA's UE8M0 weight requantization cost ~0.8 %
  on per-channel FP8 checkpoints until #1339 (benchmarks §403): rows whose 128-value blocks share one scale now keep their codes and exact
  f32 scale s (`Fp8PowerOfTwoScales.KeepsRow`), the MMA takes s's exponent field and `gemm_fp8_tma.cu` multiplies each output column by s's
  mantissa once all K blocks are summed (`f8n_residuals`: before F8N_EPI2 / QOUT's maxima / stores, after the stream-K fix-up). Every other
  reader of `F8E4M3_B128G` multiplies by the f32 scales, so it needs nothing; 128 x 128 block checkpoints are requantized as before.
- FP8 prompt GEMM at the power cap (#1341, docs/benchmarks/1341.md, `bench/results/s1341/harness`): as for FP4 (#1340), the 300 W RTX PRO 6000
  Max-Q runs `gemm_fp8_tma.cu` at its cap, and by ablation the tensor copies from L2 take ~half of its energy (down [17408 → 5120] at
  2,048 rows: ~250 mJ, ~120 copies, ~60 MMAs, ~10-20 the f32 stores); the block-scaled MMA costs no more than the plain one. vLLM's
  `cutlass_scaled_mm` runs the same 128 x 128 x 128 tile (2 stages, 4 x 2 warps of 32 x 64, plain E4M3 MMA, bf16 out). `F8N_WIDE`
  (block-scaled + copy warpgroup, single and multi-output forms; not the dual / QOUT form, whose held outputs would not fit) is a 256 x 128
  tile: two 48 KB stages fill the shared memory, so the computing warps read the scales from global memory one K block ahead; 4 x 2 warps
  of 64 x 64. `NativeFp8WideRows`: above 256 rows where its rounds x 1.8 are fewer than the 128-row tile's (batches the stream-K walk
  takes stay on it). Bit for bit the 128-row tile's results; `SHARPLIGHT_NATIVE_FP8_WIDE=0` off. **Ablation pitfall:** ptxas deletes
  `asm volatile` loads and MMAs whose results are dead, so a "no MMA" or "no store" ablation must keep the results live (an XOR of the
  fragments, a store under a condition the compiler cannot fold), or it measures an empty loop (`abl/mkabl.py`).
- FP8 decode tiles and short last waves (#1958, docs/benchmarks/1958.md, `bench/results/s1958/harness`): a block of `gemm_fp8_native.cu`'s
  decode form streams its weight tile at about the same pace whether or not the other SMs are busy, so a last wave of 44 of 170 blocks costs
  65 % of a full one. The dual gate / up pair takes a tail split (`F8N_KSW`, `NativeFp8DualTailSplit`): whole tiles in the full waves, K
  slices of the rest (fix-up by the last slice), in a 1-D grid in that order. Static stream-K over persistent blocks lost (the SMs' shares
  of memory bandwidth differ by up to 15 %, a static split ends on the slowest), and so did persistent blocks with a work counter. Time
  decode GEMMs with "rotating cold" launches (back to back over several weight copies, in a CUDA graph): a single launch after an L2 flush by
  memset runs against dirty-line write-backs and reads 10 µs slower than in the step.
  #2027 (docs/benchmarks/2027.md, `bench/results/s2027`): where the 64-row decode tiles fill one to two waves (SMs < tiles <= 2 SMs) they
  run a two-stage ring, two blocks per SM (`NativeFp8TwoBlockDecode`, `SHARPLIGHT_FP8_DECODE_TWO_BLOCKS=0` off): every block is resident from
  the start. Above two waves the four stages (plus the tail split) stay faster. Copies-only runs show that the MMAs cost Qwen3-8B's gate / up
  only ~1 µs over its copies (67.3 of 68.1 µs at 64 rows). A copy warp with full / empty mbarriers and deeper rings measured no gain: what is left to
  the 62 µs read ceiling is the stream's ramp and tail, not the overlap. The harness's gains shrink in the step, where the previous launch's
  tail hides part of each block's ring fill (programmatic dependent launch).
- FP8 rows 2-8 and row-contiguous weight streams (#2193, docs/benchmarks/2193.md, `bench/results/s2193`): the skinny GEMM's rows of block-scaled
  E4M3 weights run `gemm_fp8_decode.cu` on one 8-token fragment over quantize_fp8's rows (`GraphLowerer.SkinnyFp8.cs`, inside `EmitSkinnyGemm`,
  so the row routing is unchanged; single rows stay on the matvec over f32 x; `SHARPLIGHT_FP8_SKINNY_DECODE=0` off). Its one-fragment launches
  stream the weights through a cp.async ring per warp (`F8D_SMEM`, 2 fragments x split 4 x 2-block stages x 2 stages, `Fp8DecodeStreamed`;
  `SHARPLIGHT_FP8_DECODE_STREAM=0` keeps register loads): each copy instruction reads 256 contiguous bytes of two rows, and the lanes read
  the same fragment words back from shared memory, so the bits do not change. **Read-pattern finding:** copy-only on the RTX PRO 6000, warp
  loads of 64 bytes from each of 8 rows 5 KB apart (the MMA fragment pattern) read at 1.26-1.32 TB/s, 512-byte pieces of one row at
  1.58-1.62 TB/s (`harness/pat.cu`, `pat2.cu`); the real register-loading kernel reached ~1.55 TB/s anyway with K split 8 ways, so the ring
  gains 0-2 % on long rows and ~18 % on narrow ones ([5120 → 1024] 7.4 → 6.1 µs). Single rows: the FP8 matvec already reads ~1.55 TB/s
  at 1 row, so nothing here helps single-stream decode by more than ~2 %.
- Expert-grouped FP8 decode for routed experts (#2767, docs/benchmarks/2767.md, `bench/s2767_moe`): skinny MoE batches (16-row routing
  tiles, up to `Fp8MoeDecodeItemsPerExpert` = 4 items per expert on average) over block-scaled E4M3 experts in the split row layout
  (f8e4m3_b128r: per row K codes then K/128 f32 scales) run `gemm_fp8_decode.cu` with `F8D_MOE` (`GraphLowerer.Fp8Moe.cs`) instead of
  `gemm_sk`: one block per routing tile (grid.y) and group of column tiles (grid.x), the tile's expert / items from moe_route's scratch, the
  items' E4M3 rows (quantize_fp8, per token or per (token, slot)) as the B fragments, the MoE epilogues (`NM_EPI2` gate / up, `NM_EPI1` router
  weights) at the store. gemm_sk decoded the codes to f16 and ran f16 MMAs over gathered f16 rows; this streams each expert's rows once into
  E4M3 MMAs. Off: `SHARPLIGHT_FP8_MOE_DECODE=0`; `SHARPLIGHT_FP8_MOE_DECODE_ITEMS`, `SHARPLIGHT_FP8_MOE_DECODE_CONFIG=rf,ks,rt,depth,ct`.
  **Finding:** short rows (K = 512, Qwen4's down projection) were bound by per-block fixed cost (routing words, x rows, ring fill before the
  first weight byte), not bandwidth: a block walking 4 column tiles took 146 → 117 µs (64 rows) and 120 → 80 µs (16 rows); the long gate / up
  rows lose with it. A plain copy over the same expert chunks reads 1.53-1.65 TB/s; gate / up reaches ~1.6 TB/s, down ~1.36 TB/s. vLLM's
  triton `fused_experts` on the same synthetic routing is level (464 vs 485 µs per layer at 64 rows, uniform). #2351's vLLM profile looked 2.8x
  faster because its `--words` prompts degenerate into repeated words that route into few experts: random-id prompts take vLLM's MoE 87 → 153 µs
  per call — compare MoE kernels only on equal routing (`bench/s2767_moe`, docs/benchmarks/2767.md).
- Expert-grouped int4 decode for routed experts (#2768, docs/benchmarks/2768.md, `bench/s2768_moe`): batches of Q4Z_G32 experts (AWQ /
  compressed-tensors int4 g32 with zero points) between the int-dot matvec and `Q4zMoeDecodeItemsPerExpert` = 4 items per expert are the
  skinny batches (16-row routing tiles, `MoeSkinnyItems`) and run `gemm_q4z_moe_decode.cu` (`GraphLowerer.Q4zMoe.cs`) instead of the grouped
  `gemm_cm2` over gathered f16 rows: one block per routing tile and group of column tiles, each warp's 32 weight rows copied through its own
  cp.async ring (8 whole 20-byte blocks per row and stage, rows padded so the fragment reads are conflict-free), decoded in registers as
  gemm_kq_native's KQ_FMT 61 (`(1024 + q) - (1024 + z)`, one rounding at `* d`) into m16n8k16 f16 MMAs; the B operand is the f16 copy of x
  (`ActivationCode.F16`, per token for gate / up, per item for down; a row-ranged copy's scales via `X_RS`). Each block of 32 values feeds two
  MMAs with K permuted inside the block (nibble masks of one code word, `__byte_perm` pairs of x), since the result does not depend on the
  order. Off: `SHARPLIGHT_Q4Z_MOE_DECODE=0`; `SHARPLIGHT_Q4Z_MOE_DECODE_ITEMS`, `SHARPLIGHT_Q4Z_MOE_DECODE_CONFIG=rf,ks,rt,sg,stages,ct`.
  **Findings:** 2 ring stages of 8 blocks beat deeper / smaller rings (more resident warps); 4-block stages lost ~10 %. The K-split partial
  sums go over the split warps' own rings since #2894 (`Q4D_RED_RING`; before, a static buffer beside the rings, which grew with `Q4D_NT`
  and dropped wider tiles to one block per SM); only where a ring is smaller than a slot is it still static (`Q4zMoeDecodeFits`). Gate / up reads
  ~1.49 TB/s, down ~1.41 TB/s at 64 rows (harness), against ~1.6 TB/s of a plain copy (#2767).
  #2850 (docs/benchmarks/2850.md): the f16 rows of x are read through L1 (`__ldca`; `SHARPLIGHT_Q4Z_MOE_DECODE_X_L1=0` / `Q4D_XCG` 1 goes
  back to `ld.global.cg`): every warp of a routing tile's blocks reads the same 16 rows, so from L2 they cost more than the weights at
  serving routing (~55-65 experts per layer at 64 rows). In the model gate / up 69.7 → 59.6 µs, down 46.5 → 36.9 µs per layer. Loads of a
  previous launch's output through L1 are safe once they all come after `griddepcontrol.wait` (no line of x enters L1 before it); the FP8
  form (`f8d_ldx`, 16-byte int8 rows) gains nothing from it. **The kernel's cost is per routing tile, not per touched expert:** ~0.85 µs
  of gate / up per 16-row tile even when the tile's expert was just read by another tile (E = 16: 38 tiles over 16 experts take 31.9 µs;
  copies alone 20.8). At 8 warps per SM (239 registers, an 11 KB ring per warp) the decode and MMAs, not DRAM, bound a tile once its
  weights hit L2, so experts with more than 16 items pay full price per extra tile. Tried without gain: 2 or 4 routing tiles of one expert
  per block (`NT` 4 / 8: +35-50 % on single-tile experts, registers / dead fragments), x loaded at use instead of double-buffered (107
  registers, but the rings still cap occupancy; +3-5 %), K split 1 instead of 2 (±3 %, sign depends on routing).
  #2894 (docs/benchmarks/2894.md, `bench/s2894`): at serving routing the kernel is bound by the weight stream, not by the per-tile decode.
  The GPU streams 1.59 TB/s (plain reads); the kernel's copies alone take 55-58 µs for 64 experts in every one of 98 launch shapes (1.53 TB/s),
  and duplicate tiles of one expert cost the copies almost nothing from DRAM (skew 2: 60.6 µs, one tile per expert 60.2). Decode + MMA + x add
  ~10 µs on top (skew 2: 70.1 full, 62.5 without decode and MMA); the per-tile cost of #2850 only shows when the touched experts sit in L2
  (E <= 24), and there an L2-warm launch is no faster than a cold one: each warp's stage takes ~2 µs either way (globaltimer traces). Tried
  without gain: a persistent walk with the rings running across work items (static: 68.0-68.7 µs vs 69-70 at skew 2, worse at E = 16 / down;
  with a work queue worse everywhere), an L2 bulk prefetch of the block tile's rows (+10-17 %), the routing words read in parallel. Kept:
  the ring reduction and per-block tile forms, so that 32-row routing tiles (`Q4D_NT` 4, `Q4D_XNT` 1) cost the same as 16-row ones where
  tiles hold at most 16 rows: they save 15-21 % at 16-24 experts but lose 2-6 % (gate / up) around serving routing (skew 1.5-3), so the lowering
  keeps 16-row tiles. Wider tiles than 32 rows lose (wave quantization and at-use loads of x). The FP8 form (`bench/s2767_moe`) behaves alike:
  1.59 TB/s at uniform routing, 1.47 at 64 experts, 1.30 at skew 2.
  #2903 (docs/benchmarks/2903.md): routed Q4Z_G32 experts with integer zero points are compact too (`Q4Z_G32C`, `CompactQ4zReaders` accepts
  [E, N, K] stacks whose every reader is a MatMulId's weight, from K >= `Q4zMoeCompactMinK` = 1,024 (`SHARPLIGHT_Q4Z_MOE_COMPACT_MIN_K`); `SHARPLIGHT_Q4Z_MOE_COMPACT=0` off,
  `GraphLowerer.Q4zMoeCompactOverride` for tests). Qwen4-35B-A3B's down stacks (K = 512: 296-byte rows, two stages per block tile) lost
  2-4 % in the decode GEMM and ~3 % in the int8 MMA GEMM in the model's steps although the harness shows them 4 % faster, so they stay
  stored; its gate / up stacks gain (int-dot dual matvec at 16 rows -11 %) or hold. The kernel's `Q4D_FMT` 161 form stages whole 256-value blocks (`Q4D_SG` 8 / 16): a row's 148-byte stage is only 4-byte aligned,
  so it copies the 16-byte chunks around it into the same 44-word rows and reads at the start's offset in the first chunk. Without more,
  that is 10 chunks per stage as for the stored blocks (the shared chunk fetched twice) and the time did not move; `Q4D_CSHARE` copies a
  chunk two stages share once (the lanes move it from the last slot in shared memory), so a row costs RB / 16 chunks. Copies alone then
  take 4-6 % less, but the kernel is only partly bound by them: harness at E = 256, uniform routing (DRAM-bound) -4-6 %, at skew 2 (few,
  L2-warm experts) level to +3 % (small back-to-back cases up to +11 %) — the decode + MMA + x on top of the copies (#2904) is the same.
  #2904 (docs/benchmarks/2904.md, `bench/s2904/ws.cu`): warp specialization (one producer warp, 4 consumer warps over the whole K with the
  K split summed in-warp for the same bits, persistent grid of 2 blocks per SM) is -6 to -10 % in the harness where experts repeat but
  +6-9 % at skew 1.5 / uniform, and 4-7 % slower on gate / up in the model at 32 / 64 rows: under ~100 KB per SM a consumer has one stage
  of lookahead, so the stream (copies alone 56 µs at skew 2) and the decode (30 µs) overlap only partly. Bulk copies per row (160 bytes)
  were 2.3x slower than 16-byte cp.async. A named barrier with a register id (`bar.sync r, n`) makes ptxas reserve all 16 barriers and
  caps the blocks per SM at one; use immediate ids. A LOP3 with two constants (mask and 0x64006400) gets a MOV per use unless the mask is
  a value ptxas cannot fold (-6 % instructions there, no time change).
- Expert-grouped FP8 prompt GEMM for routed experts (#2772, docs/benchmarks/2772.md, `bench/s2772_moe`): above the FP8 decode GEMM's range
  (`MoeSkinnyItems` ends at `Fp8MoeDecodeItemsPerExpert` = 4 items per expert for these experts) every batch over block-scaled E4M3 experts in
  the split row layout runs `gemm_fp8_native.cu` with `F8N_MOE` (`GraphLowerer.Fp8Moe.cs` `EmitFp8MoePrompt`) instead of the grouped `gemm_cm2`
  over gathered f16 rows: gemm_cm2's routing tiles (32 / 64 / 128 rows, one `F8N_BM` per height, `F8N_STAGES` set by the lowering: 4 up to 64
  rows, 3 at 128), one block per routing tile (grid.y) and 128 weight rows (grid.x), the dense form's E4M3 MMAs and per-K-block promotion over
  the items' quantize_fp8 rows (the same E4M3 rows the decode form reads: one conversion launch for both), the split rows' and the activation
  rows' scales as 4-byte cp.async copies, `F8N_FSKIP` skips fragments past the tile, the MoE epilogues at the store. Off:
  `SHARPLIGHT_FP8_MOE_PROMPT=0` (also restores the skinny range); `SHARPLIGHT_FP8_MOE_PROMPT_FSKIP=0`. **Finding:** the expert stacks are
  too big for the step to be compute-bound: Qwen4-35B-A3B's gate / up experts are 537 MB of E4M3 codes per layer, so a 2,048-token step that
  touches every expert cannot run below ~330 µs at ~1.6 TB/s (the harness: 397 µs with all 256 experts, 165 TFLOPS), and the f32 down
  output (16,384 x 2,048) adds 134 MB of stores. NVFP4's grouped GEMM reads half the bytes, so FP8 cannot reach its per-row cost; compare
  against the DRAM floor, not against NVFP4. Never change `gemm_fp8_native.cu`'s `F8N_STAGES` default: the dense lowering sizes its shared
  memory from `NativeFp8DecodeStages` (a 4-stage default for 32-row dense tiles overflowed it: illegal address in BatchedDecodeRowsTests fp8).
- Q4_K / Q5_K / Q6_K / Q4Z experts at prompt sizes take the expert-grouped int8 MMA GEMM on every GPU with the int8 GEMM (#2772,
  `NativeMmqMoePreferred`): before, only GeForce parts (half-rate f32 accumulation) did. On the full-rate RTX PRO 6000 it still wins
  (Qwen4-35B-A3B 2,048-row prompt step W4A16 123.9 → 101.2 ms, Q4_K_M 135.8 → 115.7 ms); `SHARPLIGHT_NATIVE_MOE_INT8=0` keeps gemm_cm2.
- FP8 single rows decode through the hardware conversion (#2434, docs/benchmarks/2434.md): `load8_fp8` in CUDA C++ turns E4M3 code pairs
  into halves with `cvt.rn.f16x2.e4m3x2` (sm_89+, `FP8_CVT` in quant_fp8.slang; older NVRTC targets fall back to the integer form;
  `SHARPLIGHT_FP8_CVT=0` off) and scales by d instead of 256 d, so every weight is the same product bit for bit. The integer decode's
  ~6 operations per pair were what kept the 1-row matvec below the copy rate: Qwen3.8-27B-FP8 FP8 matvecs 17.3 → 16.75 ms per step,
  step 20.00 → 19.60 ms. The 1-row decode runs at the 300 W cap on the Max-Q, so ALU work per streamed byte costs time there.
- E4M3 rows from the FP8 decode GEMMs (#2348, docs/benchmarks/2348.md, `bench/results/s2348`): the dual gate / up pair's decode forms store the
  down projection's E4M3 rows beside their f32 rows (`F8D_QSTORE` / `F8N_QSTORE`, `GraphLowerer.Fp8DecodeStoreMaxRows`; launch label `e4m3 out
  decode`), so the readers' quantize_fp8 launch goes. A 128-value scale group spans 2-8 decode tiles, so every block counts itself in a
  per-group counter (`fp8_group_store.cu`, prepended to the kernel source; counters `const:fp8-qstore-arrivals`, reset by the completing
  block) and the completing block reads the group's f32 rows back from L2 and quantizes them with quantize_fp8's arithmetic: bit for bit its
  codes and scales (`Fp8DecodeStoreTests`, which compares against the same graph with gate · up as a segment output). Default only on
  `gemm_fp8_decode.cu`'s rows (9-16): its many small blocks per SM hide each block's fence + counter round trip. `gemm_fp8_native.cu`'s
  decode tiles and tail split (`SHARPLIGHT_FP8_DECODE_QSTORE=2`) run one or two blocks per SM in waves, so since #2421 (docs/benchmarks/2421.md)
  their blocks only signal (`f8q_signal`: barrier, one `red.release.gpu`, leave) and a designated block per group, with a higher index than
  every block it waits for, polls and runs the pass (`f8q_wait_pass`): the plain tiles' last tile of the group; in the tail split the last
  wave's split blocks take the groups of whole tiles (in their prologue, while the first copies fly) and the fix-up of a group's last split
  tile the rest. Deadlock-free only because blocks are dispatched in index order — keep every wait pointed at lower block indices. Still
  +0.03 ms per 64-row step on the RTX 4090 (the split groups' pass at the end of the last wave, ~1.9 µs), so the default stays off there.
  The completing block must issue all its row loads before quantizing any (a per-row load loop cost the 64-row pair +6 µs).
- Groups after a Q8_0 LM head (#2102, docs/benchmarks/2102.md; Gemma's logit soft cap `cap · tanh(logits / cap)`): folded for the
  hand-written int8 GEMM's store (`NativeMmqEpilogueWeights`), they are also applied by the Slang int8 GEMM's store on CUDA (`MmqEpilogueSource`
  for block-scaled products, the rows below the hand-written GEMM's: 33-127 on Blackwell; `SHARPLIGHT_MMQ_CUDA_EPILOGUE=0` off) and by
  the skinny GEMM's store over int-dot weights (2-16 rows; `SHARPLIGHT_SKINNY_INTDOT_EPILOGUE=0` off; every provider). Same logits bit
  for bit; the soft cap's own launch over [rows, 262144] was 62 µs at 64 rows on the RTX 5090. Rows no store serves keep the group's launch.
- Narrow f16 decode products (#1960, docs/benchmarks/1960.md): f16 products whose decode-form tiles fill less than half the SMs
  (`UseNativeF16Decode` refuses them; Gemma 4's per-layer-input gate [2560 → 256] and projection [256 → 2560]) run at 9-64 rows on the
  decode form's K-split (`H_DKS`, `GraphLowerer.NativeF16Slices.cs`): 32-column tiles in slices of at least 4 K steps that fit one wave,
  the last block of a tile adds the slices in order and runs the store (row scales, `H_BIAS` or the generated group as `H_EPI1`, the
  split reduction's f16 copy; the copy's range fix-up stays a launch: done in the grid's last block it lost ~0.05 ms per step). Unsplit
  batches (K too short for gemm_cm2 to split) take it too when the product has no epilogue, which also drops their `f16_range_unscale`.
  Fewer K steps per slice lost (more partials for the last block to add); `SHARPLIGHT_NATIVE_F16_DECODE_SLICES=n|0`.
  #2101 (docs/benchmarks/2101.md): products whose tiles do fill half the SMs take the form unsplit (one slice, the decode form's tile width)
  where the decode form leaves them, i.e. unsplit batches and store epilogues other than a bias row. On the RTX 4090 (128 SMs) Gemma 4's
  projection (80 tiles) had run on gemm_cm2 + `f16_range_unscale`. An f32 `H_EPI1` argument that is a row-strided view (one layer's
  per-layer-input slice of the [T, layers · 256] tensor) is read in place at its row stride; the `dense_f32` copy `MatMulEpilogueSource`
  made then runs only for the batches the form leaves (`MatMulEpilogueCode.CopySkips`). Not kept: converting f32 x inside the GEMM
  (each column tile re-reads x as f32, which doubles the L2 traffic). #2423: that unsplit form chains the whole K in the MMA accumulator
  (no `H_KCHUNK`, `NativeF16SliceKChunk`) like the decode / prompt forms and gemm_cm2's deep K blocks, so plain compiles' 17-64-row batches
  stay bit-identical to their prompt batches (`BatchInvariantHeadTests`); only K-split launches (2+ slices) keep 4-step chunks.
- f16 decode form stream-K (#2847, docs/benchmarks/2847.md, harness `bench/s68_f16dec` with `-DH_SK=1 -DSKB=<SMs>`): a decode tile
  streams its weights at about the same pace on one block per SM whether the other SMs are busy or not, so tiles a few past a wave
  (Qwen4-35B-A3B's in_proj, 193 tiles on 188 SMs) cost a whole extra tile time. `NativeF16DecodeStreamK` (rest ≤ SMs / 5) runs `H_SK` on the
  decode form: chain walk, bit-identical results, one cp.async ring across a block's segments (`H_DSK`, `ringLoad`; the prompt form's
  per-segment drain cost the gain). Below one wave stream-K loses, and from ~1.3 waves two blocks per SM balance anyway. x rows past the batch are
  zero-filled (`h_cp16_row`): duplicate copies of row T - 1 had cost 17 / 33-row batches 20-40 %. Copying the decode form's first weight stages
  before the dependent-launch wait gained nothing (#2847.5). Never write the wait instruction's name in a `.cu` file the translator
  should give an entry wait, not even in a comment (`KernelEntriesTakeTheWaitForThePreviousLaunch`): it then treats every variant as waiting
  itself, and the result is NaN logits.
- Producer-written ranged f16 copies (#2056, docs/benchmarks/2056.md): the dual K-quant decode GEMM (`gemm_kq_native.cu` `KQ_Y16`) stores
  the down projection's f16 copy unscaled with range flags (`red.max` of |v| ≥ 2^15) and `f16_range_fixup` completes it. Completing a
  ranged copy in the producer's last-arriving block costs ~2.5 µs per launch even with no flagged row (fence + counter + flag reads after
  every other block: a serial tail, the same without the fence), more than the fixup launch (~1.5 µs). A second producer of the same value
  (the dual gemm_cm2 at prompt steps) joins the first one's copy (`ProducerHalfCopy`, written steps OR-ed).
- Decode attention writes the o projection's plain f16 copy (#2370, docs/benchmarks/2370.md; `GraphLowerer.AttentionDecodeHalf.cs`): over
  f16 caches the output is a convex combination of f16 V values, so the copy is plain f16 (`ProducerHalfCopy(..., bounded: true)`), written by
  `attn_decode_native.cu`'s direct store (`O_H16`) and `decode_combine` (`DC_H16`) in launches of their own (one more pointer), and counted as
  written for every step of up to the decode plan's `MaxRows` rows: the steps of that size that run flash attention instead (prompt chunks of
  a multi-sequence step) convert after the attention (`attention … x→f16`, plain `to_f16`). Stores only at the row counts some reader takes the
  copy (`_copyReaders`, after lowering): a K-quant projection reads q8_1 below its `gemm_kq_native` rows. Not for the generic `decode`, the
  fused combine, per-run (batch-invariant) plans or sliced launches. `SHARPLIGHT_ATTN_DECODE_F16_COPY=0` keeps the projection's conversion.
- CUDA FP4 prompt GEMM (`gemm_fp4_native.cu`, #1106, benchmarks §338): above 64 rows `F4_TMA` (persistent blocks, one copy warp, full / empty
  mbarriers per stage, `SHARPLIGHT_NATIVE_FP4_TMA=0` for `cp.async`), bit-identical. Tensor maps take an optional sixth field `0` for unswizzled
  boxes, `64` for the 64-byte swizzle (`CudaTensorMapSpec.Swizzle`). #1125 (§348): four stages of 128 values of K over the planar FP4 activation
  layout (groups of 128 rows: K-contiguous codes, a 1 KB scale block per 128 values, row scales; `quantize_fp4.cu` writes it, every FP4 form reads
  it) and 96-byte weight boxes over the unchanged blocks (112-byte rows copy at 5.5 TB/s: partial sectors). **Every tensor-copy ring needs
  `fence.proxy.async.shared::cta` after the consumers' last reads of a stage and before its release** — an empty-barrier arrive, or the block
  barrier after which one thread issues the refill (`gemm_f16_native.cu` H_TMA's `release`, #1438) — whatever the stage count: `ldmatrix` reads
  through the generic proxy, the tensor copy writes through the async proxy, and neither barrier orders the two (without it stale K steps were read
  now and then; check a pipeline change with repeated runs at 4,096 rows, `bench/results/s1125/harness`). The race may only show while other
  kernels share the SMs (#1438: the f16 GEMM was bit-stable alone but read the next K step in ~5 % of the dual launches beside Gemma 4 26B-A4B's
  expert-branch row norms, so that model's prompt logits differed run to run): test with launches beside it, as
  `CudaCodeTests.NativeF16TensorCopiesRepeatBitForBitBesideOtherLaunches` (two models on two threads, a chain of RMS norms beside the GEMMs). #1188 (§361): dense NVFP4 weights in the planar
  128-row groups (`WeightRepack.Nvfp4Planar` / `Nvfp4GsPlanar`, types `nvfp4p` / `nvfp4p_gs`, `F4_WP`); every kernel that may read such a weight
  decodes it (FP4 GEMM, `mmvq`, `load8`, `load16h`), so a new NVFP4 reader must handle `FMT_NVFP4P*` too or the weight must fail
  `NativeFp4PlanarWeight` (`bench/results/s1188/harness`: `sweep.sh` = every tile planar vs blocks, `perf.sh`). #1269: `nvfp4p_gs` groups take 128 · (K/2 + K/16 + 4) bytes, not the type's 40 per 64 values (`WeightRepacker.RepackedRowBytes`, buffers sized by `RepackedBytes`, uploads at `WeightCopier.DeviceBytes` offsets); expert / matrix / group strides of a planar weight come from `WeightRepacker.DeviceRowsBytes`, never `type.ByteSize(k) * rows` (kernels: `F4_WGB`, `nvfp4p_group`). #1267 (§375): expert stacks too (N % 128 == 0,
  repacked per expert; every expert kernel addresses the expert's base + local row); `F4_MOE` + `F4_WP` with tensor copies pads the
  activation part of a stage to 512 bytes (`F4_XBYTES`), since the 64-byte swizzle of a TMA box follows the absolute shared-memory address. #1268 (§379): the dense `cp.async` tiles copy two adjacent activation rows' scales per 16-byte `cp.async.ca` (`F4_XS16`; keep `.ca`: `.cg` lost 2 % on the 2-stage dual tiles); the 128 x 128 prompt tile's partial last round costs ~3 % only, because the GEMM runs at the power cap and idle SMs raise the busy ones' clock (2.06 → 2.84 GHz at half the SMs), and stream-K would break bit-identity / row invariance (no wider planar tile fits: 128 x 192 crosses the 128-row groups, 256 x 128 spills). The RTX PRO 6000 Max-Q hits its 300 W cap in these
  GEMMs (SM clock 2.2 → 1.33 GHz): compare kernels there by cold "best" and sustained both, and prefer the 5090 for issue-rate questions. #1340
  (docs/benchmarks/1340.md): there the energy per launch decides, and the tensor copies from L2 are its largest part (down [17408 → 5120]
  at 2,048 rows: 130 mJ, ~55 mJ copies, ~22 mJ MMAs, by ablation, `bench/results/s1340/harness/abl`), so the dense tensor-copy tiles run a
  producer warpgroup (`F4_WG`, setmaxnreg 40 / 232: nine warps put three on one SM sub-partition and ptxas caps every thread at 168
  registers) and above 256 rows a 256 x 128 tile where it takes fewer rounds of the persistent blocks (`NativeFp4WideRows`; 3/4 of the
  copies per output): down 440 → 372 µs sustained, dual gate / up 858 → 828 µs, bit for bit (`SHARPLIGHT_NATIVE_FP4_WG` / `_WIDE`).
  Measure energy with the NVML counter over thousands of back-to-back launches (the harness prints it); NVML's sampled clock and power
  readings are unreliable at kernel scale. #1553 (docs/benchmarks/1553.md, `bench/results/s1553/harness`): the 256 x 128 tile runs 4 x 2
  warps (64 x 64 per warp, as CUTLASS's sm120 cooperative kernel; `F4_QOUT` keeps 2 x 4). `fence.proxy.async` compiles to `MEMBAR.ALL.CTA`
  (it waits for the warp's outstanding stores too): keep it, but after the stage's MMAs. vLLM's CUTLASS kernel has our tile and grid, so
  wave quantization is not the gap; the f32 output is about half of it (bf16 is a format decision, #1554 / #1483). Long prompt steps
  (8,192 rows) run at the 5090's 575 W cap, so in-model A/Bs need several interleaved runs (±3 % per run).
  Compare with FlashInfer's CUTLASS sm120 FP4 GEMM by its tuned tactic (`fi_tactics.py`):
  untuned it runs 128 x 128 x 256, vLLM's warm-up tunes it to 256 x 128 or 128 x 128 x 128 (15-17 % less energy). Copy rules measured on the RTX 5090 (`bench/results/s1106/micro/`): TMA box rows of 16 / 32 / 80 bytes copy at
  1.8 / 3.7 / 4.2 TB/s against 7.3 for 64-, 128- or 160-byte rows on 32-byte boundaries (keep boxes record-wide, never a separate 16-byte
  scale box); `cp.async` of one 16-byte half of each 32-byte sector moves 1.9 TB/s of useful bytes against 7.0 for whole sectors. Without
  performance counters (none on the agent machines), split a kernel's time with ablations: loads only (no MMA), MMA only (stale stages, no
  waits), no stores; the FP4 GEMM at 2,048 rows had loads ≈ compute per stage, with only two 40 KB stages fitting in 99 KB.
- Fused FP4 activation quantization (#1126, benchmarks §352): a row norm whose every reader is the FP4 GEMM writes the FP4 rows itself above the
  wide (1024-thread) norm steps, i.e. rows > SM count (`RowNormKernelSource.Fp4Output`, `fp4_group` in e4m3.slang: quantize_fp4's arithmetic in software; the f32 rows are
  skipped when every reader takes the copy), and the dual gate / up FP4 GEMM stores its down projection's FP4 rows from 65 rows (off #1110-#1476; `F4_QOUT`, then
  `fp4_rescale.cu`; `_fp4Copies`, `SHARPLIGHT_NORM_FP4_COPY=0` / `SHARPLIGHT_FP4_QSTORE_MIN_ROWS=0`). The row maximum spans the GEMM's tiles, so
  each group is coded against its exact scale and the rescale sets gx = max scale / 448: keep the row maximum exact — power-of-two row scales
  with codes against the rounded scales cost 0.6 % PPL. **The CUDA provider loads a `.cu` source's first `.entry` only** (`CudaPtx.Parse`):
  one `extern "C"` kernel per file, or `CompileCuda(..., entryPoint)` silently runs the first one.
  #1209 (§366): a per-row epilogue with shuffles runs row after row (the compiler does not interleave unrolled iterations around
  `shfl.sync` and the SiLU's IEEE division branches): write such epilogues in phases over all the lane's rows (values, shuffles, codes,
  shuffles, stores) — F4_QOUT 591 → 570 µs. FP4 PPL moves ±0.1-0.2 % with tie-breaking alone (the same criterion summed in another order),
  so compare bit-exact replicas when a change should not alter numerics. Wide (1024-thread) decode norms can code FP4 four threads per group
  (`Fp4QuadCoding`, `SHARPLIGHT_NORM_FP4_WIDE_MIN_ROWS`; opt-in: no decode gain measured).
- Attention-gated output (#1480, docs/benchmarks/1480.md): a plain elementwise unit that is exactly `Mul(o, Sigmoid(gate))` over an attention
  output read by nothing else (`FindAttentionGateGroups`; Qwen3.5 / 3.8 `attn_output_gate`) is computed in `attn_prefill_native.cu`'s epilogue
  (`FN_GATE`: gate rows f32 or the q projection's bf16 plane from `G16_MIN` rows; `FN_F8OUT`: the o projection's E4M3 rows, quantize_fp8's
  layout and arithmetic incl. `E4M3_UE8M0` and the dense scale copy `F8_XCAP`) in launches of their own (`attention <name> ·gate` /
  `·gate →fp8`, gate pointer last) at the steps the f32 launch would pick a native variant without a mixed-step decode launch
  (`PlanAttentionGate`); the unit runs at the other steps only (`AttentionGateServed`, `_launchCondition`), followed by quantize_fp8 into the
  rows where the attention did not write them. Not for 16-bit projections (#1148's row form writes their ranged f16 copy as cheaply), batch-
  invariant loads or under a launch condition. The sigmoid is Slang's on CUDA bit for bit (`exp` → `ex2.approx` of x · −log2 e, `rcp.rn`):
  outputs are identical with `SHARPLIGHT_ATTN_GATE=0`. The gate loads come from L2 but sit at the end of every block (on the critical path of
  a < 1-wave causal grid): one-at-a-time loads cost ~9 µs per Qwen3.5-0.8B layer, batches of 8 fragments loaded ahead (`FN_GB`) ~4 µs; an L2
  prefetch at block start gains nothing (the rows are already in L2). Qwen3.8-27B-FP8 on the RTX PRO 6000 (#1862, 2.04-wave grid):
  launch means 313 vs 280 + 40 µs per layer, step -0.4 to -0.9 ms, bit-exact; compare this kernel's means or the step, not its minima
  (the plain launch has a rare fast mode that makes the fused one look slower by minima). No size rule: the fold wins at 0.75 and 2.04 waves.
- Attention-written FP4 rows (#1276, docs/benchmarks/1276.md): from 65 rows the prompt attention (`attn_prefill_native.cu`'s `FN_F4OUT`,
  then `fp4_rescale.cu`) writes the o projection's FP4 rows when every reader of the attention output is the FP4 GEMM (found through the
  `[T, HQ · DV]` reshape: `PrefillCopyCode(..., throughReshapes: true)`). It is a launch of its own (`attention <name> fp4`, the native
  variants' `FN_F4OUT` forms, extra pointer `ys` last) selected exactly where the f32 launch would pick a native variant and no mixed-step
  decode launch writes rows (`PlanAttentionFp4`); every other step from 65 rows runs `quantize_fp4` into the same rows (`attention <name> y→fp4`).
  Codes as `F4_QOUT` (exact scales, rescale) in `f4n_qerr`'s arithmetic (`fn_qerr`, the third copy of that text; #1900), and the attention
  output is in `_fp4ExactRoots` wherever the plan applies, so `y→fp4` and the o projection's own quantize (≤ 64 rows) run `Q4N_EXACT`: the rows
  are batch-invariant and the store runs for batch-invariant loads too (`Fp4BatchInvarianceTests.AttentionWrittenFp4RowsMatchSmallerSteps`,
  a one-key window so the decode and prompt attention forms agree); `SHARPLIGHT_ATTN_FP4_MIN_ROWS=0` turns it off. `FN_F4OUT`
  needs `SL_FAMILY_ARCH` as a *macro* from the lowering: `NvrtcTranslator.FamilySpecific` matches the source text, so a `#define SL_FAMILY_ARCH 1`
  line inside an `#if` in a kernel shared with non-FP4 GPUs would make every variant family-specific. Epilogue stores: whole groups per lane
  (quad transpose of the code pieces) instead of 2-byte pieces.
- NVFP4 batch invariance (#1110, docs/benchmarks/1110.md): dense NVFP4 matmuls run the FP4 GEMM from one row (`NativeFp4TakesAllRows`
  keeps them off the int8 matvec, the dual matvec and the biased single-row matvec). Every FP4 GEMM tile, `quantize_fp4` and the
  norm-written FP4 rows compute a row bit for bit alike, so a request's products don't depend on the batch; keep it so
  (`Fp4BatchInvarianceTests`, CUDA). The dual gate / up's `F4_QOUT` store codes differently from `quantize_fp4` (exact group scales, then
  `fp4_rescale`), so #1110 turned it off; since #1476 (docs/benchmarks/1476.md) it is on from 65 rows and every other step of such a value
  (smaller steps, readers needing the f32 rows) runs `quantize_fp4`'s `Q4N_EXACT` form, the store's arithmetic bit for bit (`_fp4ExactRoots`;
  `f4n_qerr` is the same text in gemm_fp4_native.cu, quantize_fp4.cu and attn_prefill_native.cu (`fn_qerr`, #1900), every rounding explicit: `__fmul_rn` / `fmaf` / `__frcp_rn`, so
  contraction can't differ between them; change all together). Batch-invariance checks of a
  server need `--provider cuda`: the CLI's default provider is Vulkan. What still depends on the step (attention forms, the 1024- vs
  256-thread norms): #1453.
- FP4 decode GEMM tiles (#1176, benchmarks §360): the 9-64-row tiles are bound by **blocks per SM** more than by instructions: #1106's 144-byte
  activation rows let the dual 16-row tile (64 weight rows, 4 stages, 50,176 B) fit two blocks per SM (sm_120: 100 KB per SM, 1 KB reserved
  per block), which cost 2 µs per [4096 → 12288] x 2 layer, while compiling out the persistent scaffolding (1,496 → 872 SASS instructions)
  gained nothing. Sweep tile shapes (`NativeFp4Tile`) in isolation before touching kernel code. The "erratic" stage counts are grid
  waves (#1237, benchmarks §369): a stage that costs a block per SM loses when it adds a wave (dual [4096 → 12288] x 2 = 384 blocks: 3 stages
  = 2 blocks per SM = 340 slots on 170 SMs = two waves). The dense 17-64-row tiles (`NativeFp4DecodeTile`) therefore pick the deepest ring
  (2-4 stages) with the fewest waves from the SM count and shared memory; sweeps: `bench/results/s1237/harness` (planar weights, q / k / v,
  a ring past L2). Rows past T are not copied: a clamped last row read by every block is an L2 hot spot.
- Dense int8 MMA GEMM token tiles (`gemm_mmq_native`, #1718, benchmarks/1718.md): short blocks (K ≤ 1024: encoders) cost mostly a fixed
  part, so the K split hardly helps them; `NativeMmqTileRows` weighs 64 vs 128-row tiles there with `NativeMmqTileCost` (waves x (fixed +
  K steps + split)), which takes 64 rows where the 128-row grid is under a wave (ViT / DINOv2 QDQ at batch 1). Longer K keeps 128 above
  64 rows. One tile function per launch feeds both the variant pick and `NativeMmqSplitOf`, so the split follows the chosen height.
- Q4Z_G128 MoE experts (#1447, benchmarks/1447.md) run `gemm_moe_native.cu` with `NM_FMT` 62 (4-byte `cp.async` copies of the raw
  68-byte blocks, d / z words in a two-slot per-group ring, so `NM_STAGES` ≤ 4). Tile choice differs from MXFP4R (`Q4zMoe`): no
  skinny GEMM below 1 item per expert, 128 weight rows per tile, and 64-row tiles instead of 128 above the decode tiles — the 128 x 256 dual tile takes 255
  registers (one block of 8 warps per SM) and lost to two 64-row blocks at every size on the RTX 4090. Measure tile choices with a
  synthetic block in the profiler (expert shapes, uniform routing) and then on the model: repeating one layer keeps part of the
  experts in the 4090's 72 MB L2, so small-batch times there are optimistic.
  From 32 items per expert (`NativeMmqMoeMinItemsPerExpert`) they run the int8 MMA GEMM's expert-grouped form instead (#1455,
  benchmarks/1455.md): `gemm_mmq_native.cu` `MQN_MOE` (raw ring, 128-row routing tiles, grid x = column tiles and y = routing tiles —
  the other order re-read the down projection's per-item rows once per column tile, 6x slower at 8,192 tokens). x is a q8_1 copy per
  token (`MQN_X_DIV` = S) or per item (1); the gate / up form stores the down projection's q8_1 rows per item (`MQN_Y8`,
  `ProducerQ8Copy`, which `ProducerQ8CopyOf` now matches for per-item readers). The q8_1 rows of x are made before the routing is
  emitted, so whether a batch takes the int8 form (128-row tiles) is fixed when the shared routing is; the f16 gather, the f16 sorted
  store and gemm_cm2 skip its batches (`isInt8`). Standalone A/B with nvcc: `bench/s1455_moe/bench_moe_int8.cu` (against
  `gemm_moe_native`, CPU-checked; Y8 byte-checked). On by default where the int8 GEMM is preferred (GeForce Ada);
  `SHARPLIGHT_NATIVE_MOE_INT8=0|1`, `SHARPLIGHT_NATIVE_MOE_INT8_MIN_ROWS`.
  Q4_K / Q5_K / Q4Z_G32 experts (GGUF K-quant MoE, #1580, benchmarks/1580.md) have no hand-written grouped GEMM, so `MQN_MOE` takes
  batches of gemm_cm2 instead: `NativeMmqMoeFirstItems` is the one rule for both cases (also used by the gate / up form to decide from
  which count it stores the down projection's q8_1 rows); `int8On` (set where the int8 launches are emitted) gates gemm_cm2, the f16
  gather and the sorted store off its batches. Against gemm_cm2 it starts right above the matvec / skinny range
  (`NativeMmqMoeCm2MinItemsPerExpert` = 0: it won from 1.25 items per expert on the RTX 4090). Q6_K experts (the down projection of half
  the Q4_K_M layers) take it too (#1641, benchmarks/1641.md): Q6_K's own raw ring already reads rows through `MQN_XROW` / `mq_wrow`, and its
  2-byte row offsets come from the expert's row addresses, so only the `#error` and the lowering's 16-byte weight check (Q6_K: 2) changed.
  Batched decode (#1642, benchmarks/1642.md): where `MQN_MOE` serves these formats (`NativeMmqMoeReplacesStagedSkinny`) the skinny GEMM's
  staged path is off (`MoeSkinnyItems` 0), so the per-item matvec reaches `IntDotBeforeInt8Items` (#1658, benchmarks/1658.md: 80 items but
  at most 1.25 per expert, at least half the expert count, clamped 16-128 — the decode crossover is ~80-88 items at 64 and 128 experts,
  ~124 at 256) and the int8 GEMM starts right above it; the direct skinny path (MXFP4R, FP8, Q8_0) is unchanged. `SHARPLIGHT_MOE_SKINNY=1`
  restores the staged skinny range for A/Bs, `SHARPLIGHT_MOE_MMVQ_MAX=n` moves the matvec boundary. CLI `--bench N` prefill overstates the
  crossover (Qwen3-30B-A3B ~120 items vs ~84 in BatchBench decode): measure it as decode steps (BatchBench `--cpu-fallback` for models
  slightly larger than the GPU).
- Dense Q4Z_G128 projections at 9-64 rows (#1448, benchmarks/1448.md) run `gemm_kq_native.cu` with `KQ_FMT` 62 (a 256-value step =
  two 68-byte blocks). `NativeKQuantBlockBytes` makes the lowering treat them as a K-quant, so the skinny GEMM stops at 8 rows. The int8 MMA
  `gemm_mmq_native` from 9 rows was tried and barely moved the step: its prompt tiles are slow at decode sizes. Only the CUDA C++ kernel
  takes Q4Z (Vulkan's `gemm_kq.slang` has no Q4Z decode); `SHARPLIGHT_NATIVE_KQ_Q4Z=0`. Also since #1448, `attn_decode_native` at head
  size 128 runs one key range per row from one block per SM when a block takes ≥ 4 query heads (`NativeDecodeOneRangeMinHeads128`; the
  combine launch costs more than the split saves, even at 1,400-4,100 keys on the RTX 4090).
- Streams read once into registers (#1957, benchmarks/1957.md): cache rows that a thread loads and uses only from registers, as
  `attn_decode_native`'s f16 K / V chunks, are read with `ld.global.nc.L1::no_allocate` (`nd_ld16`, plus an L2 fetch of the row).
  Plain `ld.global` allocates L1 lines and leaves ~2-4 % of DRAM bandwidth unused: 1.55 → 1.58 TB/s at 64 rows x 1,792 keys on the
  RTX 5090, where the blocks' span reaches the 1.61 TB/s of a plain read kernel. To find such gaps, time a kernel alone with
  `bench/results/s1957/decode_harness.cu` (macros from `SHARPLIGHT_CUDA_DUMP_SOURCE`) against `read_ceiling.cu`.
- Dense Q4Z_G32 projections (AWQ / compressed-tensors int4 group 32, #1652, benchmarks/1652.md) run `gemm_kq_native.cu` `KQ_FMT` 61 (eight
  20-byte blocks per 256-value step) at 5-32 rows (5-8 replace the int-dot matvec via `KQuantSkinnyFromFiveRows`, which for Q4Z_G32 holds only
  where this GEMM takes those rows), and on Blackwell the int8 MMA GEMM from 33 rows (`NativeQ4zG32MinRows`; `NativeKQuantMaxRowsFor` caps
  the K-quant GEMM's single / multi / dual forms below the int8 GEMM's first row for every format). Its 48- / 64-row tiles lose to the int8
  GEMM (Qwen3.8-27B-AWQ at 64 rows 43.8 vs 40.6 ms per step). Why they do not reach Marlin there: with the MMAs compiled out
  the 64-row kernel still takes ~115 µs for [5120 → 17408] x 2 (vs ~80 at 16 rows): every 64-weight-row block re-reads all activation rows
  through L2 (544 blocks x 655 KB). Tried without gain (bench/s77_kq harness, which now generates Q4Z_G32 / Q4Z_G128 blocks): warps split
  along K inside a block (4x fewer shared-memory A reads), 128-row weight tiles (one stage only fits at 64 token rows; with 128-value
  half steps three fit, but 272 blocks on 188 SMs: 145 vs 133 µs), more stages, split K. Ada: the int8 GEMM from 49 rows since #2361
  (`NativeQ4zG32PreferredMinRows`; 33-48 even, 49-64 22 % faster than the K-quant GEMM's 64-row tiles).
- Q4Z_G32 on the int8 MMA GEMM's raw ring (#2361, docs/benchmarks/2361.md): a 128-value K step is 80 bytes per weight row, and windows
  of 80 bytes per row and copy cut the 32-byte sectors (every odd step starts mid-sector): a copy-only model reads them at ~525 GB/s on
  the RTX 4090 (160-byte windows ~806, 320-byte ~922; `bench/results/s2361/copy_model.cu`), which is where the 33-64-row GEMMs sat.
  `MQN_WPAIR` 2 copies each step pair's 160 contiguous bytes at once (2 activation / 4 weight stages, `NativeMmqRawStages`): 64 rows gate / up
  226 → 176 µs, down 118 → 87, in_proj 97 → 70, bit-identical. Think in copy windows per row, not stages: more stages of 80-byte windows
  did not help. Also for the compact `q4z_g32c` (#2344; a pair = one 148-byte block). There the ring holds block slots (`MQN_WBLK`,
  #2386, docs/benchmarks/2386.md, `NativeMmqBlockSlots`): each row's block is copied once per pair as its 10 16-byte chunks into a
  176-byte slot row (a 44-word stride: conflict-free B words), 2 slots in place of 4 stages, so 128-row tiles take the pair ring too
  (92 KiB). The steps' 6-chunk windows copied 12 chunks per pair and needed 104 KiB on 128-row tiles. A slot's stage reuse is the
  windows', counted in blocks; a range starting at an odd step copies its first block whole. Bit-identical; `MQN_WBLK=0` keeps the
  windows. RTX 4090, `q4z_g32c` with slots against the stored blocks with pairs: 64 rows 3-16 % faster per GEMM, 2,048 rows level
  or ahead. Q4Z_G128 / Q4_K / Q5_K and the MoE form: #2405, below.
- Step-pair copies for Q4_K / Q5_K / Q4Z_G128 and the MoE form (#2405, docs/benchmarks/2405.md): the same `MQN_WPAIR` 2 issue order
  (a pair = one K-quant superblock, 144 / 176 contiguous bytes; two 68-byte Q4Z_G128 blocks), 2 / 4 stages wherever they fit (128-row
  tiles: Q4_K / Q4Z_G128 88 KiB, Q5_K 96 KiB). Q5_K's two high-bit slots are overwritten by superblock sb + 2's copy, so it takes pairs
  with 4 weight stages only (the weights may lead by 2 steps at most; the kernel `#error`s otherwise). RTX 4090: decode-sized tiles
  10-20 % faster (Q4_K 80 rows dual gate / up 107 → 100 µs, down split 4 69 → 60; Q4Z_G128 64 rows 110 → 88), prompt sizes even.
  The expert-grouped form takes pairs for its dual gate / up launch only: the down launch (K = 768, 6 steps) lost 2-5 %.
- K-quant decode GEMM tiles (#2191, docs/benchmarks/2191.md): `gemm_kq_native.cu` takes 64-, 128- or 256-row weight tiles (`KQ_FN` B
  fragments per warp, each A fragment from shared memory feeding 2-4 MMAs). `NativeKQuantTiling` picks the smallest K split, then the
  narrowest tile, whose grid fills half to all of the SMs in one round, then the largest split of that tile still in one round (#2375:
  64-row tiles of a 4096-row matrix are exactly half of the RTX 4090's SMs; split 2 fills them, down 39 → 33 µs with pair copies;
  `SHARPLIGHT_NATIVE_KQ_FILL=0`) (else the 64-row rule before it); multi-output members must be
  multiples of the tile, the dual form keeps its matrices' split. On the RTX PRO 6000 Max-Q the GEMM is held by the 300 W cap, not by
  DRAM: with the math in, the SM clock falls to ~1.1-1.5 GHz (copies alone run at ~1.97 GHz and reach ~1.48 TB/s of a ~1.55 TB/s read
  ceiling, `bench/results/s2191/rd.cu`), and fewer, longer-streaming blocks spend less per byte (Qwen3.8-27B-AWQ 16-row step 19.15 → 18.2 ms;
  in_proj 50 → 40 µs, q / k / v 47 → 36). Removing the MMAs, halving the dequant instructions or 16 warps per block hardly moved the
  math-only time; a stream-K form (`bench/results/s2191/gemm_kq_native_sk.cu`) lost to the wide tiles. Marlin reads 7.5 % fewer bytes
  for group-32 int4 with zero points (4-bit zeros vs Q4Z_G32's f16 z): per byte the wide tiles are level with it, so gate / up and the
  down projection [17408 → 5120] (44 vs 37.6 µs) still lose. `SHARPLIGHT_NATIVE_KQ_COLUMNS=64|128|256` forces the tile. Compare kernel
  variants interleaved (`bench/results/s2191/cmp.sh`): the same binary drifts by several % between runs while the desktop uses the GPU.
- Compact Q4Z_G32 (#2344, docs/benchmarks/2344.md): on the CUDA provider a Q4Z_G32 matrix with integer zero points (`WeightInfo.IntegerZero`)
  that only MatMuls read is uploaded as `ShaderTypes.Q4Z_G32C` (`WeightRepack.Q4zG32Compact`, `GraphLowerer.CompactQ4zWeight`): 148-byte
  blocks of 256 values `{ u8 qs[4][16]; f16 d[8]; u8 z[4]; u8 qs[4][16] }`, 0.578 B/value (Marlin's bytes) instead of 0.625. Every reader
  decodes the same values bit for bit: the int-dot matvec, `gemm_kq_native` `KQ_FMT` 161 (the 10 chunks around a 4-byte aligned block),
  `gemm_mmq_native` `MQN_FMT` 161 (each 128-value half block is one contiguous 84-byte range: the raw ring copies the 6 chunks around it
  into 112-byte rows, conflict-free B words, per-row offsets as Q4Z_G128; and the staged form), `mmq.slang`, `gemm_cm2`'s f16 decode and
  `load8`. Route new Q4Z_G32 decisions through `IsQ4zG32(type)` (both types). A fully row-planar layout (codes, then scales, then zeros of a
  row) and 1024-value chunks were slower than the 20-byte blocks at large K on the RTX 4090 (three streams per row, ~20 % more L2 sector
  requests); the 148-byte blocks keep a step's bytes together. RTX 4090, Qwen3-8B-AWQ as group 32: 16-row decode step −5.3 %, but 64-row
  steps +1.3 % and 2,048-row prompts +0.2-2.4 % (compute-bound launches pay the int8 ring's 6 chunks per step and the decode GEMM's window
  over-read). Since #2361 (int8 GEMM from 49 rows on Ada) and #2386 (block slots on its ring) compact wins or is level at every size
  (docs/benchmarks/2386.md). `SHARPLIGHT_Q4Z_COMPACT=0` keeps the stored blocks.
  RTX PRO 6000 at the 300 W cap (#2382, docs/benchmarks/2382.md, Qwen3.8-27B-AWQ): the decode step 3-5 % faster at 1-32 rows, up to 2 %
  at 64; back-to-back bench_kq launches gain only ~1 % (dual) and down is +1-3 % (the clock sits at ~1.2 GHz there, so the kernel is not
  byte-bound); the dual inside the step gains ~8 % (74.5 vs 81 µs minima, Marlin 72.2 + 1.6). Compare 61 / 161 interleaved with
  `bench/results/s2191/cmp.sh` (a `-DKQ_FMT=` per configuration).
- Int8 MMA GEMM at decode sizes (#1959, docs/benchmarks/1959.md): one block per SM (136+ registers, 59-80 KiB) streams a tile at a
  latency-bound pace, so a second round of blocks costs about a block's time however few tiles it holds (Qwen3-8B-AWQ dual gate / up at
  64 rows, back to back: 170 tiles 46 µs, 180-330 tiles 73-91 µs). `MQN_SK` (`NativeMmqStreamK`: Q4Z, one token tile, no K split,
  SMs < column tiles <= 1.6 SMs; 1.4 before #2404, whose pair ring gains to 1.6 rounds on the RTX PRO 6000) shares all tiles' K steps between one block per SM, head partial continued by the next block
  (bit-identical, F4_SK's handshake; partials in the split scratch, flags in the arrival counters); `MQN_SK=0` in
  `SHARPLIGHT_NATIVE_MMQ_MACROS` keeps whole tiles. Below one round the chained form cannot gain: with fewer steps per block than per
  tile the tail waits for its head's whole piece, so a tile stays one 40-step chain (#2404). `MQN_SK 2` (#2477, `NativeMmqStreamKPieces`,
  64-row tiles; `SHARPLIGHT_NATIVE_MMQ_SK_PIECES=0` off) runs a tile's pieces side by side and the tile's owner (the block with its last
  steps) sums them in K order: not bit-identical to whole tiles (as the K split is not) but deterministic and row-invariant across 33-64
  rows; it also replaces 3- / 4-way K splits (down / out) and serves the q / k / v form (members unsplit; the 27B's in_proj and q / k / v
  are multi-output launches: profiles drop the label's word "multi"). At 64 rows the GEMM is compute-bound per SM, not DRAM-bound (16 rows read the
  same bytes ~30 % faster), so deeper weight rings (`MQN_RWN` 6: 94 KiB) gain nothing. Q4Z 64-row tiles took `MQN_RXN` 3 / `MQN_RWN` 4 until the pair ring (#2361; every step
  commits a group, the top of a step waits `MQN_RPEND` groups); the pair ring's 2 / 4 also wins on Blackwell (#2404: 3 / 4 level in the
  harness, 3 / 5 does not fit 99 KiB for `q4z_g32c`). q / k / v groups whose own splits overflow one round take one common
  split (`NativeMmqGroupSplit`). Time these shapes with `bench/s216_mmq/bench_mmq.cu -DLAYERS=n` (sustained, the model's pace), not
  the L2-flushed launch alone. The 16-row K-quant decode GEMM (`gemm_kq_native`, Q4Z_G128) is insensitive to stages, splits, L2 prefetch,
  weight-ring depth and 2 blocks per SM (all ~41 µs for Qwen3-8B gate / up, 1.31 TB/s), while a copy-only model of its weight stream
  reaches 1.53 TB/s (1.60 with 272-byte steps): the gap is its compute / copy overlap.
- K-quant decode GEMM pair copies (#2055, docs/benchmarks/2055.md): on the RTX 4090 the 16-row `gemm_kq_native` ran exactly as fast as
  a copy of its 160-byte superblock windows (790 GB/s); 272-byte pair windows copy at ~905. `KQ_SS` 2 copies Q4Z weights per superblock
  pair (own 2-stage ring, `KQ_WST` = pair stages; activations per superblock; one commit group per step, `KQ_PEVEN` / `KQ_PODD`); K
  splits of Q4Z with K % 512 == 0 always cut at pairs (`KQ_SU`), so both copy forms sum the same ranges. The lowering takes it where the
  pair ring fits and the grid (tiling restricted to pair-fitting tiles) fills the SMs (`NativeKQuantTiling`, `NativeKQuantPairRing`;
  `SHARPLIGHT_NATIVE_KQ_PAIRS=0`). A deeper pair ring (3) was slower, and so is the pair form on half-filled grids and on blocks of fewer
  than 16 superblocks (`NativeKQuantPairMinSteps`, #2430: o [4096 → 4096] at split 2). The compact `q4z_g32c` (KQ_FMT 161) has the pair
  form too since #2430 (296-byte windows, 4-byte aligned: 20 chunks; `NativeKQuantWindowChunks` sizes the ring like `KQ_WCH`); without it
  the #2191 rule gave its 16-row dual gate / up 256-row tiles, slower than the stored blocks' pairs (docs/benchmarks/2430.md). Note: with one commit
  group per step, a shallow activation ring caps the weight lookahead (the wait for x(s) also waits for every older weight copy).
  Per GPU (#2851, docs/benchmarks/2851.md): the pair form is an RTX 4090 gain. On compute capability 12.x (`KQuantPairsKeepTiling`, RTX PRO
  6000 measured) the tile is the single windows' (one round of 256-row tiles for the dual gate / up, 78 vs 88 µs with 64-row pair tiles on
  Qwen3.8-27B) and only Q4Z_G128 takes pairs where that tile's ring fits them; Q4Z_G32 / Q4Z_G32C pairs are slower there even on the same
  tile (down 43.4 → 46.1 µs). `bench/results/s2851/kq_sweep27.sh` sweeps the 27B / 8B shapes on sm_120.
- NVFP4 MoE experts (#1107, benchmarks §346): every expert product above the matvec range runs `gemm_fp4_native.cu`'s `F4_MOE` form. Its
  single-product epilogue (router weights, expert bias rows) is the `NM_EPI1` / `NM_EPI_FIELDS` CUDA source of `gemm_moe_native.cu`
  (`ExpertSumEpilogueSource(cuda: true)`, `BiasEpilogueCudaSource`), so a new epilogue needs only that one CUDA form. Routing tiles: 16 / 32 / 128
  rows by items per expert (`NativeFp4MoeTileRows`). Choose decode tiles by the free-running step time, not by the serialized profile
  (they disagree there). #1160 (§359): the 16- / 32-row tiles run `F4_MOE` with `F4_TMA` (persistent blocks; weights by tensor
  copies over the stacks as one E x N matrix; the copy warp's lanes gather the routed x rows by `cp.async` and arrive with
  `cp.async.mbarrier.arrive.noinc`, so the full barrier counts 33 arrivals), `SHARPLIGHT_NATIVE_FP4_MOE_TMA=n` = largest tile with them. A routing tile's
  kernel shape comes from `NativeFp4MoeTile`, never from `NativeFp4Tile(rows)` (that gave the 128-row routing tile a 64-row kernel since #1107:
  half its rows were never computed); without tensor copies the 128-row tile uses 4 x 2 warps (0.5-1 % faster than 2 x 4; 2 x 4 was wrong
  on partial tiles until #1274, see the `mma.sync` rule below). The dual gate / up's FP4 row store (`F4_QOUT` with `F4_MOE`, `_fp4ItemCopies`: MinRows counted in items) is off by default
  (`SHARPLIGHT_NATIVE_FP4_MOE_QSTORE=n`; slower and PPL +1 %).
  #1354 (docs/benchmarks/1354.md): the down projection (single product) runs every routing tile with tensor copies (its 128-row tile too;
  `SHARPLIGHT_NATIVE_FP4_MOE_TMA_SINGLE`), the gate / up's 128-row tile stays on `cp.async` (tensor copies +13 % there). The down projection
  stores bf16 per-item rows (`Y_BF16`, element e = 16-bit word e of the f32 tensor) when the slot sum is folded into the residual Add + RmsNorm
  (`SlotSumSource.Bf16Slots` / `Bf16`: the norm group then has a third statement list, chosen per binding; `LowerMatMulId(bf16Store:)`).
  Judge such changes by KL / PPL against a rounding-level baseline (an f32 slot sum in another order moves this model's 4K-token KL as much
  as bf16 rows do), not by 8K-token PPL.
  The serialized profile times the 16-row tile's launches ~15 % slower than they run in the step (nsys with `--cuda-graph-trace=node`).
  A launch runs as a programmatic dependent only when it and the previous one are one wave (`CudaSegment`): big non-persistent grids never are,
  except a multi-wave kernel with an independent prologue (the FP8 GEMMs) after a one-wave kernel (#1973; `SHARPLIGHT_CUDA_PDL_WAVES=0` turns
  that off). One-wave kernels after multi-wave ones and the decode attention after `rope_qkv` measured no gain early (docs/benchmarks/1973.md).
  #1953 (docs/benchmarks/1953.md): at prompt sizes the down projection's partial routing tiles cost by their tile count, not their padded rows —
  a tile's cost is mostly fixed (16 / 64 rows: 64 / 86 % of a full tile), and that fixed part was the epilogue's dependent loads (route words →
  activation scales, `NM_EPI1`'s router weight after each row's volatile store, weight global scales). `F4_EROWS`
  (`SHARPLIGHT_NATIVE_FP4_MOE_EPILOGUE_ROWS`) loads a routing tile's row metadata once and every row's value before the first store; `F4_EWS`
  brings the tile's weight global scales with its last stage (stages 76 bytes per row: `NativeFp4ResidentShared(weightScales)` must match). Tried without gain: mixed / even tile heights, cost-weighted
  block ranges, one copy cursor per ping-pong ring, L2 keep policies for multi-tile experts. Measure kernel ideas with `bench/results/s1426/harness`
  (`bench/results/s1953/harness` adds `ROUTE=balanced` / `TILEH` / `EVEN` / `DISTINCT` routings: the padding-free bound and tile costs).
  #1954 (docs/benchmarks/1954.md): the resident-row store's quad transpose cost more than its stores. `F4_YT` permutes the weight rows of each
  B fragment (`F4_BR` / `F4_JC`), so a lane's accumulators are consecutive columns. Any permutation of a fragment's B rows gives the same
  bits; the price is ldmatrix bank conflicts, since a fragment's rows share swizzle bits (1: 4-way, 2: 2-way; 2 is the default). Generated
  epilogues with per-slot tables also emit `NM_EPI1R` / `NM_EPI_ROW` (`MoeEpilogueWriter.SingleRows`), loaded once per routing tile
  (`F4_EPIROW`). Shared memory (96.4 of 99 KB) leaves no room for a staged TMA store, and three groups or 64 × 64 warp tiles spill.
  Harness: `bench/results/s1954/harness` (`EPIR=1` for the per-row form).
  #2769 (docs/benchmarks/2769.md): at batched decode (16-64 tokens, a few items per expert) the grouped GEMM streams the routed experts'
  weights at 91-95 % of a plain read (~1.6 TB/s on the RTX PRO 6000 Max-Q), so its time is the number of distinct experts times their bytes.
  Compare decode MoE kernels across engines only at the same routing: greedy random-word prompts collapse vLLM's text into repeated words
  (few experts), while BatchBench `--text` routed to ~146 of 256 experts. Harness with routing subsets: `bench/results/s2769/harness`
  (FlashInfer's CUTLASS MoE at the same routings: `bench/results/s2769/flashinfer/fi_moe.py`). The dual form's 16-row tensor-copy tile
  is 16 x 128 (64 outputs per block, `SHARPLIGHT_NATIVE_FP4_MOE_DUAL16_WIDE=0` for 16 x 64); the down projection's 16 x 32 was at its bound.
  #1965 (docs/benchmarks/1965.md): what the harness-vs-balanced gap is. The copy pipeline alone is ~81 µs under both routings (DRAM-bound
  weights); partial routing tiles cost by count because each weight tile's 6 K steps cycle through a 4-stage ring per group, so a tile with
  few products waits on the ring's turnaround (release fence, refill, landing). Anything that shortens that loop helps (`F4_RLOADS`: release
  after the last fragment loads, −2 µs of 113); skipping partial tiles' work (fragments, warps, epilogue rows), row-balanced warp splits, per-step
  resident-row release, cost-weighted ranges and pairing releases did not. The consumer-side `fence.proxy.async` must stay (§348); a
  producer-side one is not a substitute. Harness: `bench/results/s1965/harness` (`ROUTE=shuffled`, `WARM`, `NOREADER`; experiment code in
  `experiments.patch`).

- Slang kernels in their CUDA C++ form (#1711, docs/benchmarks/1711.md): read the SASS, not only the PTX (`SHARPLIGHT_CUDA_DUMP_SOURCE` with
  `SHARPLIGHT_COMPILATION_CACHE=off`, then `ptxas -arch=sm_89` / `cuobjdump -sass`; a pip `nvidia-cuda-nvcc` / triton wheel has them). Things the
  SPIR-V drivers fold but NVVM does not: `WaveGetLaneCount()` (Slang emits `warpSize`; common.slang defines it as `32u` on CUDA, otherwise
  `256 / lanes` is an integer division and loops over per-warp partials have runtime trip counts), the float `WaveActiveSum` / `WaveActiveMax`
  (Slang's `_waveSum` takes the lane count of the active mask at run time and loops; common.slang's `wave_sum_f` / `wave_max_f` / `wave_min_f` /
  `wave_first_lane` are unrolled full-warp shuffles, same order, bit-identical, other masks fall back; since #2441 every float `WaveActive*` uses them)
  and CUDA math library calls that are one instruction in SPIR-V (`fmodf` in `round_even` → `rintf`). With these the row norms run as fast as
  their SPIR-V form (layernorm_wg at 1,576 x 768 rows 5.0 µs, the fused LayerNorm + QDQ codes kernel 8.8 → 5.9 µs back to back).

- Profiles (`--profile`, `CudaSegment.Profile`, `SHARPLIGHT_CUDA_PROFILE=1`; #1721, docs/benchmarks/1721.md): `CudaQueuedProfile` holds the
  segment's stream on a host-mapped word (`cuStreamWaitValue32`), queues up to 120 launches with a one-thread `%globaltimer` stamp kernel
  after each, then releases the stream; a launch's time is the interval between its stamps minus the stamp's own time (17 stamps back to back
  at each chunk's start). So the launches run back to back and per-launch times add up to the chunk's back-to-back GPU time (ViT-B/16 QDQ b8:
  2.955 vs 2.954 ms; Llama-3.2-1B 2,048-row step 29.64 ms profiled vs 29.56 unprofiled), like Vulkan's in-command-buffer timestamps.
  Not events between the launches: an event record stops the front end from preparing the next launch, ~1-3 µs per launch on the RTX 4090
  (same chunk 3.30 ms) — the cost the old profile paid, not the host's launch gap (queued events measured the same as one launch at a
  time). Profiled launches are never programmatic dependents and never side by side, so a step's sum can still exceed its unprofiled
  graph time where those overlap. Profile numbers before #1721 (benchmark docs up to #1711) timed each launch alone (event, launch, event,
  synchronize): small kernels read ~1-3 µs higher (fill 2.0-3.1 → 0.7 µs, `LayerNorm+fused[Div,Round,Clip]` 7.2 → 5.8, `layernorm_wg` 7.2 →
  5.0 µs minima); large kernels about the same (Llama `gemm_f16_native` 852 → 849 µs; the RTX 4090's clocks move them ±5 % between
  processes anyway); `SHARPLIGHT_CUDA_PROFILE_ISOLATED=1` brings that mode back (also used where the
  driver cannot wait on host memory, and with `SHARPLIGHT_CUDA_SYNC`). The timer counts in ~1 µs steps on the RTX 4090, so read per-kernel
  means over many launches, not single minima of sub-µs kernels.

- Kernels against a reference at a power cap (#1340, #1341, #1899; RTX PRO 6000 Max-Q at 300 W): compare energy per launch over several
  seconds of back-to-back launches (NVML energy counter; `bench/results/s1899/fp4/cap.sh`, `fi_cap.py`, `fp8/vllm_scaled_mm.py`), arms
  alternating, not a single profiled step (it reads each kernel at the clock of the moment: vLLM's GEMMs ran 9 % faster in its profiled step
  than held at the cap). Build the harness with the macros the engine really uses: a step with `SHARPLIGHT_COMPILATION_CACHE=off
  SHARPLIGHT_CUDA_DUMP_SOURCE=dir` writes every compiled kernel with its `#define`s (the 27B's o / down carry `F4_RES` / `F8N_RES`, which
  #1340 / #1341's harnesses left out).

- Thread-block clusters on sm_120 (#2909, docs/benchmarks/2909.md): no multicast hardware. `cp.async.bulk{.tensor} ... .multicast::cluster`
  compiles (with a ptxas advisory) but runs emulated at ~7 GB/s for the whole GPU, even with a mask of only the issuing CTA, and CUTLASS's sm120
  builders assert 1x1x1 clusters. DSMEM costs 114-226 pJ per byte against ~20-27 for an L2 byte (thread loads / bulk forwarding, `bench/results/s2909/micro`).
  So on RTX 50xx / RTX PRO Blackwell a GEMM cannot share tile copies between CTAs; the widest tile the register file allows (256 x 128 f32
  accumulators, FP4 / FP8) is the copy floor.

- CUDA C++ kernels (`.cu`): no `#if` between `extern "C"` and the entry's `{`, and no mention (comments included) of the dependent-launch wait
  instruction unless the kernel issues it: `NvrtcTranslator.WaitForPrevious` inserts the wait textually and a kernel without it races the previous
  launch (#500; intermittent, so repeat new CUDA tests ~10 times).
  Reads in dependent kernels: weight streams (codes and scales) through `ld.global.nc.L1::no_allocate` (inline asm, e.g. `f8n_ldw` in
  gemm_fp8_tma.cu, #1381), never `__ldg` / `const __restrict__` (plain `ld.global.nc`); activations and their scales with plain loads (an
  earlier launch may still write them). `BatchedDecodeRowsTests.DependentKernelsReadEarlierOutputsCoherently` checks the PTX (sm_120 profile).
  `mma.sync…f32` does not round its f32 accumulation to nearest (#1349, #1358): a whole K in one accumulator errs ~2.5e-9 · √K of
  Σ|x·w| (3e-7 at K = 17,408), far below the f16 rounding of the activations and without measurable model effect
  (docs/benchmarks/1358.md). Where sums must match split-K or exact sums, chunk K (`H_KCHUNK`, decode / narrow form) or add each MMA
  into the accumulators (`H_KADD`, prompt tiles, `SHARPLIGHT_NATIVE_F16_MMA_ADD=1`; 3-9 % slower); `GemmAccumulationTests` measures it.
  The sm_120 block-scaled MMAs drift the same way (#1361, docs/benchmarks/1361.md: `gemm_fp4_native` ~1e-9 · √K, block-scaled `gemm_fp8_tma`
  ~0.6e-9 · √K on its test inputs); their per-MMA adds (`F4_KADD` / `F8N_KADD`, `SHARPLIGHT_NATIVE_FP4_MMA_ADD=1` / `SHARPLIGHT_FP8_MMA_ADD=1`)
  cost 17-42 % / 8-19 % and move Qwen3-8B NVFP4 / FP8 only as far as any rounding change, so they stay off; `BlockScaledGemmAccumulationTests`
  measures them. Exact-sum tests of FP4 need inputs whose sums exceed 24 bits (many distinct scales), or every partial sum is exact in f32.
  Never branch on a per-lane condition (a row past T / past the routing tile) around code that reads `mma.sync` accumulators, when that is
  their only reader: ptxas may sink the producing MMAs into the branch (with a `WARPSYNC.ALL`), and where lanes split the warp-collective MMA runs
  on half-warps — wrong products only on partial tiles, nondeterministic, hangs with a `printf`, right with `ptxas -O0`, sanitizers clean
  (#1274, §383: `gemm_fp4_native.cu`'s 2 x 4 grouped tile at K = 256). Store through predicated PTX (`f4n_st2` / `f4n_st1`) with a clamped row
  instead, and check `cuobjdump -sass | grep -c MMA` against the expected count. `SHARPLIGHT_DUMP_KERNELS` writes CUDA C++ kernels as `.cu`
  (headers and macros; buildable with nvcc, `bench/results/s1274/harness.cu`) and `.cu.txt` (Slang kernels: the PTX).
  `tools/cuda-mma-sass-audit.py <dump dirs> [--ptx]` builds every dump and flags MMAs inside a forward per-lane branch region that holds a
  global store and no loop (the #1274 shape; it reports #1274's pre-fix kernel, 85 instead of 64 `OMMA`, and nothing else): run it on the dumps of
  the affected tests / a BatchBench run after changing a kernel's tile shapes or stores, or after a toolkit update. #1322 audited all MMA kernels
  (CUDA 13.2, sm_120f; docs/benchmarks/1322.md): none affected. Since #1636 every hand-written MMA kernel stores that way (gemm_f16 / fp8_native /
  fp8_tma / fp8_decode / mmq / kq / moe_native, attn_prefill_native: a per-file `<prefix>_st2` / `_st1` / `_stw2` / `_sth` helper, rows past
  T clamped to the last row for the address and table reads, columns past N clamped for epilogue tables); keep new epilogues the same.
  Wave quantization of persistent prompt GEMMs (#1961, docs/benchmarks/1961.md): `gemm_fp4_native.cu`'s `F4_SK` splits the last
  (tiles mod G) + G tiles' K steps between at most two adjacent blocks; the head stores raw f32 accumulators and release-flags per warp, the
  tail acquires, continues the same MMA chain (bit-identical, row-invariant) and drops the partial with `discard.global.L2` (without it the
  dirty partials go to DRAM). Splits only at 1-9 whole rounds with >= 30 % of the last round idle; `SHARPLIGHT_NATIVE_FP4_SK=0` turns it off.
  A tail waiting on a flag deadlocks if its head never saves: never disable the save alone in an ablation.
  Since #1986 (docs/benchmarks/1986.md) the lowering compiles `F4_SK` only into the variant for row counts that split (`Fp4StreamKSplits`,
  the kernel's condition); unsplit rows take the same tile with `F4_SKARGS` only. The tail compiled in costs 1-23 % where it does not split.
  The wide-tile choice counts a split as 0.4 round (`SHARPLIGHT_NATIVE_FP4_SK_COST`), the dual form's choice whole rounds only.
  Kernel stores through `float2` / `float4` must check the address (rows of an odd width start at odd floats every other row; `gemm_kq_native.cu`'s
  `kq_aligned8`, #1032). Ada's lowering differs from Blackwell's mainly by `native_gemm_int8_preferred` (K-quant 5-8 rows on the int-dot matvec
  instead of `gemm_kq_native` / `gemm_sk`): `SHARPLIGHT_DISABLE_FEATURES=native_gemm_int8_preferred` runs Blackwell's choices on an RTX 4090.

- CUDA-only fusions (`_compiler.CompilesCuda`: `rope_qkv` = query rope + key / value cache writes, `GroupLayerRopes`) make a CUDA-only wrong result
  that Vulkan does not show; `SHARPLIGHT_NO_ROPE_QKV=1` turns that one off. `Schedule` orders a unit only after producers listed *before* it, so a
  merged unit must stand where the last of its members stood (#981: Moonshine projects k before v and q; `FusionTests.KeysWrittenBeforeValuesAndQueries`).
  f8e4m3_b32 and f8e4m3 caches merge too (#1076, #1956 `CACHE_F8 = 2`; warp form only: `RopeWritesCache`); their absorbed key rope falls back to rope + `cache_write_q`
  (`LowerRopeIntoCache`) wherever the merged launch is not taken. The merged bytes equal `cache_write_q`'s: `FusionTests.Fp8CacheFromRopeQkvMatchesCacheWriteQ`
  compares the attention output bit for bit against a graph whose key rows have a second reader (which keeps the launches separate).

- `rope_qkv` also takes a weight-less RmsNorm of the value rows (Gemma 4's `v_norm`, #2349, `NORM_V`, `SHARPLIGHT_ROPE_QKV_VNORM`).
- CUDA device loss (#668, #690): sticky results (`CudaApi.LeavesContextUnusable`) throw `DeviceLostException`; on the RTX PRO 6000 (driver 610.57)
  they poison the GPU for the whole process (no retain / `cuCtxCreate` succeeds again, also after `cuDevicePrimaryCtxReset`), so `CudaDevice`'s
  reopen resets once and then fails with the loss ("restart the process"); devices opened before a reset (`CudaDevice.ContextReset`) throw the
  loss from `Enter` and skip their stale handles on dispose. Inject a loss in a child process only (`CudaDeviceLossGpuTests`,
  `CudaDeviceLossHostingTests`: explicit tests run by a parent test), never in a suite's own process.
  That reopen failure carries `DeviceLostException.RequiresRestart` (#744): `ModelHost.RestartRequired` → `HostStatus.RestartRequired`, 503
  `restart_required` on `/health/live|ready`, `sharplight_restart_required`, optional exit (`restartExitCode`); a new provider whose driver
  cannot recover in-process sets the flag on its open failure.
  End to end on a real GPU (#756): `tools/cuda-poison-hook` (a `DOTNET_STARTUP_HOOKS` assembly) poisons a running `sharplight serve`'s primary context
  when a trigger file appears; README there has the commands and the expected 503s / exit code.

- Int-dot matvec (`mmvq.slang`) at 2-8 rows: CUDA C++ (NVRTC) compiles take one weight row per workgroup, two for single (not
  dual) matmuls at 8 rows and at 4 rows for Q6_K / vocabulary-wide heads (SPIR-V keeps up to four sharing the activation loads; #4,
  benchmarks §137, #217 §218; Ada, #446 §218.4: one at 4 rows, and at 8 rows for Q4_K / Q5_K below 64 Mi weights;
  `SHARPLIGHT_MMVQ_CUDA_ROWS_TABLE=4:1,8:2,d8:1` overrides per bucket). Re-measure both providers after
  touching `IntDotLayout`. On CUDA `dot4` is `__dp4a` itself: Slang's `dot4add_i8packed` unpacks bytes in C++, and NVVM rebuilt
  a dp4a for only ~6 % of them where quads come from nibbles / bit planes (#217: Gemma 4 31B Q4_K_M steps at 3-4 rows -27 %; Q8_0 had them already). Check new int8 kernels' SASS for `IDP`
  (`SHARPLIGHT_DUMP_KERNELS`, then `ptxas -arch=sm_120` + `cuobjdump -sass` on the `.cu.txt` PTX). `SHARPLIGHT_MMVQ_MACROS=NAME=v,...`
  adds experiment macros to the 2-8-row buckets.
  Metal (#800, benchmarks §302): Apple GPUs have no packed int8 dot, and from 4 columns Apple's compiler makes the K-quant kernels 10-30x
  slower per column (Q6_K even with one weight row per workgroup), so Metal compiles stop the matvec at 2 rows for every format except
  Q8_0 (4; `MetalIntDotMaxRows`, `SHARPLIGHT_MMVQ_METAL_MAX_ROWS` / `_Q8_MAX_ROWS`) and the f32 matvec (nearly flat in rows there) takes
  3-8; from 4 columns one weight row per workgroup (`SHARPLIGHT_MMVQ_METAL_ROWS=0` shares). Single rows of every format take the f32 matvec on Metal
  (`ExactSingleRows` as for Q8_0, #816 §312: plain decode 1.5-2.4 % slower), so row-invariant (verification) rows leave the int-dot matvec too
  (Llama-3.1-8B 8 verification rows 278 → 79 ms); `ExactSingleRowActivations = false` / SpecBench `--exact-q8 0` brings back the old form.
  `BatchBench --profile` lists Metal kernels too. Plain (not row-invariant) Metal steps of 3-8 rows (Q4_0: 4-8; Q8_0's int-dot keeps 3-4) run
  `matvec_mma` instead of the f32 matvec (#825, benchmarks §314: 8x8 f32 simdgroup matrices, each weight dequantized once for all rows, llama.cpp
  b12774's `kernel_mul_mv_mma_gen` layout; `GraphLowerer.FewRowMma`, needs `MatrixF16Small` and K % 64 == 0; Llama-3.1-8B 8 rows 78 → 43 ms,
  8-chat serving 80 → 123 tok/s). `SHARPLIGHT_MV_MMA=0` off, `SHARPLIGHT_MV_MMA_MIN_ROWS`, `SHARPLIGHT_MV_MACROS=MM_NSG=n,MM_NT=n`.
  Q4_0's 3-4 rows instead run the f32 split-K single-row kernel with 4 columns (the row-invariant buckets' kernel; #904, §319:
  `GraphLowerer.MetalPlainMatvecRows`, Gemma 4 12B QAT 3 / 4 rows 59.7 / 62.0 → 54.7 / 59.6 ms); `SHARPLIGHT_METAL_MATVEC_ROWS=n` (0: off).
  9-16 rows run `matvec_mma`'s two-tile form (`MM_RT` 2, #907, §320: its own launch beside the matmul's, `GraphLowerer.WideFewRowMmaRows`;
  the GEMM launches, their f16 copy of x and the split-K reduction are gated off those rows through `_launchCondition`, gate / up pairs stay
  one dual launch up to 16). `MatvecMaxRows` stays 8 for every target. `SHARPLIGHT_MV_MMA_MAX_ROWS=8` off, `SHARPLIGHT_MV_MMA2_MACROS` that form's macros.
  Never carry an f32 simdgroup MMA accumulator across K chunks on Apple GPUs: on the M6 it loses ~1e-3 relative from the second chunk on. Start each chunk
  from a zero tile and add its sums in f32 registers (`matvec_mma`, #907 §320; `FewRowsExactActivations` K = 8192 checks it).
  Q4_0 / Q6_K at 9-16 rows run `matvec_mma`'s per-block form (`MM_BLK`, #921, §324, Gemma 4 12B -14 %; 3-8 rows keep f32, Q6_K lost there; half A fragments from the raw quants via the 1024-bias trick, block scale
  once per 32-weight product, llama.cpp's `kernel_mul_mv_mma_blk` layout); Q4_K / Q8_0 have it behind `SHARPLIGHT_MV_MACROS=MM_BLK=1` (Q4_K's
  mins cost more than the form saves), `MM_BLK=0` forces the f32 `load8` form for A/B (`bench/results/s921/ab.sh`). Never reduce across a
  simdgroup with lane shuffles per chunk there: an MMA with an all-ones A sums the B rows far cheaper (Q4_K x sums: 40 % → 0 % overhead).
  Batched decode attention on Metal (#920, §323) is `decode` split-K + a separate `decode_combine` at every row count up to 64 (no flash, no
  fused combine there; at 9 rows only the split count changes). It is linear in rows because every sequence reads its own cache, at 117-129 GB/s
  (depth ~300) / 135-139 GB/s (~1100) against the M6's 143-145 GB/s read peak (`bench/results/s323/bw.swift`): judge its kernels by GB/s, not by row growth.

- CUDA int8 prompt GEMMs (`native_gemm_int8`, set for compute capability 8.9 and 12.x; `gemm_mmq_native.cu`, `GraphLowerer.NativeMmq.cs`;
  #182 / #215, benchmarks §147 / §155): on Ada (`native_gemm_int8_preferred` too) Q4_K / Q5_K / Q6_K / Q8_0 products from 65 rows run on
  int8 `mma.sync` with q8_1 activations; on Blackwell 12.x Q4_K / Q5_K from 65 rows too (256 before the raw ring, #388 §198; #390 §223 had 96 above 128 SMs until #612's tail skip made 65 win there too, #610 benchmarks/610.md; 65 re-checked at 66-96 tokens on 82 SMs, #461 §282), Q8_0
  (matmuls of at least 4096 x 4096) from 128, Q6_K from 1024 (#391 §199; `NativeMmqServes` / `NativeMmqMinRowsFor`) for N ≥ 4096 only
  (#394 §200, `NativeMmqMinColumnsFor`, `SHARPLIGHT_NATIVE_MMQ_Q6K_MIN_N`: narrower Q6_K weights such as attn_v [4096 → 1024] lower as with Q6_K off). Below a format's
  int8 threshold (`MmqMinRowsFor`) its matmuls must lower exactly as with the format off: the dual gate / up writes the down
  projection's q8_1 rows only from that reader's threshold (`Int8GemmMinRows`, `MQN_Y8_ARG` variant below), and the dual gemm_cm2
  serves pairs below their own threshold. So CUDA prompt
  logits on Ada and Blackwell carry 8-bit activation noise (Qwen3-8B Q4_K_M: 0.05-0.09 RMS from the CPU's f32 GEMM, f16 path 0.01-0.02); tests that pin prompt logits tightly on CUDA must
  disable `native_gemm_int8`. A/B: `SHARPLIGHT_NATIVE_MMQ=0` off; `=1` the Ada rules on any GPU from 8.0; `SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,...`
  / `_MIN_ROWS=n` override formats / rows; `SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_DEBUG_NOEPI=1,...` strips kernel parts for timing.
  IQ4_NL / IQ4_XS (#1291, §373; `MQN_FMT` 20 / 23, their common.slang ids) run its staged form with Q4_K's row rules (they were on the
  generic `mmq.slang` before, which still serves them at 33-64 rows): the codebook (`mq_iq4_pair`, 7 `__byte_perm` per 4 code bytes)
  is applied once per weight value while staging, no minimum term. IQ4_XS rows are only 8-byte aligned when K % 512 != 0 (136-byte
  superblocks), so its staging loads 8 bytes at a time; IQ4_NL's 18-byte blocks load as aligned words plus a funnel shift.
  Q4Z_G32 / Q4Z_G128 (#1330, §399; `MQN_FMT` 61 / 62; GPTQ / AWQ / compressed-tensors int4 such as W4A16 checkpoints) take it with
  the Q4_K row rules too (before: gemm_cm2 on f16-decoded weights): codes 0..15 as int8, the zero point as the minimum term
  (m_w = z * d, exact in f32). Q4Z_G32 runs the raw ring (a step's four 20-byte blocks are 80 contiguous, 16-byte aligned bytes per row
  = Q4_K's weight stage; unswizzled 80-byte rows are conflict-free for the B words; one word gives b0 / b1 as low / high nibbles);
  Q4Z_G128 (#1345, benchmarks/1345.md) too: its 68-byte blocks are only 4-byte aligned (rows multiples of 136 bytes), so the ring copies the five
  16-byte chunks around a step's block (as Q6_K's ql chunks) and readers add the block's offset m = (row address + 68 s) & 15 (0 / 4 /
  8 / 12; B words stay aligned); rows of one m are conflict-free, K % 512 == 256 alternates m by 8 (2-way conflicts, measured within
  2 % of Q4_K). The copies read at most 12 bytes past a row's end, inside its last 16-byte chunk. `mmq.slang` takes both too (33-95 rows on Blackwell).
  Weights whose zero points are integer codes (`WeightInfo.IntegerZero`: the GPTQ / AWQ / compressed-tensors / Marlin importers set it;
  HQQ's float zero points do not) take `MQN_ZINT` (#1387, benchmarks/1387.md): B codes are the signed q - z ((q | 0x80) - z ^ 0x80 per
  byte, z from the scale table's second word), so the MMA sums C' = sum q_x (q - z) exactly and the block adds d_x (d C') with no
  minimum-term FFMA (2 instead of 3 per accumulator and block; the epilogue was ~30 % of the kernel's cycles on the RTX PRO 6000).
  Not bit-identical to the minimum-term form (raw and staged forms of one `MQN_ZINT` are); `SHARPLIGHT_NATIVE_MMQ_ZINT=0` off.
  The dual gate / up form writes the down projection's q8_1 rows itself (`MQN_Y8`, `ProducerQ8Copy`; f32 rows only when another node
  reads the product; #216 §187, `SHARPLIGHT_NATIVE_MMQ_DUAL_Q8=0` off). `bench/s216_mmq/bench_mmq.cu` times and checks the kernel
  standalone with nvcc (no dotnet round trip; usage in the file; it prints SM cycles per block, which do not move with the boost clock —
  compare those, µs drift by up to 7 % on the shared host; `bench/results/s189/harness.sh` A/Bs forms). The kernel is latency-bound (IPC ~0.4
  with 8 warps). Q4_K and Q5_K run the raw ring (`MQN_RAW`, #352 §189 / #357 §191: raw blocks by cp.async, weights in 3 stages,
  activations in 2 (`MQN_RXN`), Q5_K's high bits in two superblock slots, B fragments from the nibbles, scale table one step ahead;
  `NativeMmqSharedBytes(tileRows, raw, type)`: 79872 / 88064 B, bit-identical, 11-18 % fewer cycles; 21-30 % on Blackwell sm_120, #358 §197, so no compute-capability gate; harness `SM=120`); an epilogue lagged one B fragment
  behind the MMAs, a per-warp scale table (two steps in flight) and register prefetch of the next K32 block's fragments all measured slower.
  Q6_K runs it too (#378 §196, 98304 B: 2-byte-aligned blocks, so the copies take the 16-byte chunks around ql / qh / scales and readers
  add the block's offset m = (row address + 2 sb) & 15; ql with the activations in 2 stages, qh + scales + d in two superblock slots;
  10-15 % fewer cycles); Q8_0R stays staged but its scales arrive by cp.async two steps ahead (no WRegs). Q8_0 repacks to Q8_0R from
  K % 64 == 0 (#1449; was 128): rows of 17 K / 16 bytes are then only 4-byte aligned (8 at K % 256 == 128), every Q8_0R kernel reads them
  through `Q8R_ALIGN` / `LOAD_U*_ALIGNED` (CUDA faults on a misaligned vector load), and `gemm_mmq_native` copies them in 4 / 8-byte
  cp.async parts (`MQN_Q8A`) with a 64-value last K step (`MQN_KTAIL`: copies stop at the row ends, the MMAs take 2 of 4 blocks). On Ada
  Q8_0R runs it from 33 rows (the generated `mmq.slang` before, 33-64): gpt-oss-20b's q8_0 LM head [2880 → 201088] at 64 rows 1.66 ms
  (`gemm_cm2`, stored blocks) → 0.97 ms, Qwen3-8B Q8_0 decode at 33-64 rows -4..-8 % (benchmarks/1449.md). Since #1689 from 17 rows where K ≥ 4096 or N ≥ 32768 (`NativeQ8Decode`; the bound is on K so q / k / v groups and gate / up pairs start
  at one row count and keep the multi / dual forms): Qwen3-8B Q8_0 decode at 17-32 rows −32 % (benchmarks/1689.md). `bench_mmq.cu -DMQN_FMT=8`
  writes Q8_0R weights; `bench/results/s378/harness.sh` takes `CCBIN` and `@<kernel file>` variants (A/B against main's kernel copy).
  On fedora-ws nvcc 13.3 needs `-ccbin g++-15` (the default gcc 16 is too new). q / k / v groups of one format run as one launch
  (`MQN_MULTI`, `EmitNativeMmqMultiGemm`, #353 §192); each member splits K by `NativeMmqSplitOf` whether or not that form runs (the
  widest its own split, the others filling the SMs together), so it stays bit-identical to the members' own launches
  (`SHARPLIGHT_NATIVE_MMQ_MULTI=0`; `=own`: the members' own splits, as before #353). It gains little end to end: sibling launches
  already overlap on the concurrent lanes (`SHARPLIGHT_CUDA_CONCURRENT=0` shows the gap).
  Part-filled token tiles (#612, §298): the last tile of a batch copies only its live activation rows and runs only the A fragments holding
  them (`MQN_SKIP`; fragments interleave over the two warp rows, `MQN_FROW`; the step loop is instantiated per live fragment count, since a
  run-time test per fragment cost 40 %), so batches above 64 rows take 128-row tiles throughout (bit-identical; Q4_K_M prefill +15 % at 144,
  +23-33 % at 66-80 tokens); full tiles compile `MQN_SKIP=0` (`NativeMmqSkip`). gemm_cm2's own tail (Q6_K down projection at 129-256 rows)
  did not improve with 32 / 64-row tiles (-40 %), deeper K splits (2-5 %) or Q6_K on the int8 GEMM (-9 %).

- CUDA K-quant decode at 5-8 rows runs the skinny GEMM (`gemm_sk`), not the int-dot matvec (`IntDotMaxRows` 4 via
  `KQuantSkinnyFromFiveRows`, #209, benchmarks §148; `SHARPLIGHT_CUDA_KQ_SKINNY=0|1` forces; since #217 the matvec ties it there on Blackwell, §218.3),
  except on Ada (`native_gemm_int8_preferred`), where the matvec beats the skinny GEMM (GPU time -23 to -29 % on 27-31B, #446, §218.4) and so keeps all 8 rows
  unless `gemm_kq_native` takes 5-8 (#601, §276.2: it beats the matvec by 5-15 %). Since #599 (§276)
  `gemm_kq_native` takes those 5-8 rows from the skinny GEMM (`NativeKQuantSkinnyRange`: single matmuls as their own launch, gate / up as the dual
  form from 5 to 64 rows; q / k / v stay separate launches below 9 rows); `SHARPLIGHT_NATIVE_KQ_MIN_ROWS=9` restores the skinny GEMM; also the winner on 188 SMs (#600, §276.1: no SM-count gate). Vulkan keeps the matvec to 8
  rows: tight per-output test bounds there need `Rnd.ExactInt8` activations (random ones: an RMS bound; #620, §276). Its dual gate / up form takes the K split of one member's own launch (not of
  its 2 n-row grid), so it stays bit-identical to the separate launches (#387, `DualGemmTests`).
  `gemm_kq_native` (like `gemm_sk`) multiplies the weights rounded to f16: about 2^-11 / sqrt(3) = 2.8e-4 relative RMS against an f32 oracle, so
  f32-exact test activations do not make its 5-8-row outputs f32-tight (#1161: q6_k [2048 -> 2056] on the RTX PRO 6000 2.9e-4 relative RMS, single
  outputs off by 0.34 at RMS 1.1e3; the int-dot matvec, `SHARPLIGHT_CUDA_KQ_SKINNY=0`, 1.4e-7 / 8e-7). Tests bound such cases by relative RMS
  (`MatMulTests.KQuantF16Weights`).

- CUDA prefill attention (`attn_prefill_native.cu`): single-sequence passes of 16-64 query tiles split the last wave's tiles into key
  ranges (`FN_TAIL`, #59, benchmarks §141; `SHARPLIGHT_ATTN_TAIL=0` off, `=1` forced) where `TailSplitModel` (host replay of the block
  schedule, per SM count / heads / tiles; keep it in step with the kernel's candidates) gains ≥ 5 %, 4 % above head size 128 (#205, §242; checked on 82 SMs, #516 §242.6). The plan depends on the SM count, T and n_past, so split rows
  round differently from the plain grid (deterministic per GPU and shape). `bench/s58_attn/bench_attn.cu` times the kernel alone
  (`-DFN_TAIL=1 -DFN_SLOTS=<SMs>`; `-DMS=1` the paged multi-sequence form of serving steps, `SUS=n` sustained back-to-back launches), and
  `bench/s141_tail_sim.py` models the block scheduler. On GeForce cards (`half_rate_f32_accumulation`) P · V sums 32-key chunks in f16
  (`FN_PV16`, #1548, docs/benchmarks/1548.md; not at `MatrixPrecision.Full`, `SHARPLIGHT_ATTN_PV16=n|0`): the kernel was at 87 % of the
  f32-accumulate MMA peak (258 of 514 TFLOPS f16-accumulate on the RTX 5090), −12-16 %, mean error at the level of an f16 output rounding.
  Q · Kᵀ stays f32-accumulated (scores feed exp). A chunk overflows f16 once values pass ~2,000 (#2456): a block whose accumulators are
  non-finite after the key loop runs it again with the chunks' probabilities times 2^-5 (`keyLoop`, inlined twice; a jump back into one
  copy cost 1.5 %). Don't scale pass 0: attention-sink rows (most probability on a value row near zero) then round in f16 subnormals
  (Qwen3-4B: one row KL 2.5 against f32, docs/benchmarks/2456.md). Compare with FlashInfer by `bench/results/s1548/harness/fi_attn.py` and vLLM's own
  per-kernel step profile (`bench/s54_vllm_decode_profile.py --prefill N`), not by inferring from step totals: at 8,192 rows our kernel
  was already faster than FlashInfer's FP8-KV paged prefill (2.83 vs 3.08 ms per layer in the step). Not by BatchBench's `--profile` sums (sharplight-server since #1947)
  either (#1962, docs/benchmarks/1962.md): profiling stretches an 8,192-row step 250 → 277 ms and its attention launches to a mean 20 %
  above their minimum, so §1944.3's "16 % behind FlashInfer" was the profile. The FP8-KV form kernel against kernel:
  `bench/results/s1962/harness/run.sh` (bench_attn.cu with `FN_KVF8 = 2`, `FN_Q16`, `FN_F4OUT` against FlashInfer's paged prefill as vLLM
  runs it): 6 % ahead at 8,192 x 8,192, 10-17 % at 2,048-row passes over 2K-30K keys. `FN_F8V` (#1962; f8e4m3 rows, 128 key dimensions
  per warp): lane c4 takes the contiguous key dimensions 32 c4 .. + 31 for all K steps (the query fragments the same order), two
  16-byte shared loads per key row instead of eight 32-bit ones, −1-1.5 %.

- Fast-precision convs on CUDA (#434, benchmarks §227): `MatrixPrecision.Fast` convs with f32 constant weights and CG % 8 == 0 run conv_cl's
  `SCALED` form (channels-last f16 items scaled per item by a power of two, exponent bytes in item planes [N][C/8][H][W], per-block rescale
  in the kernel; block within one subgroup by the B item mapping, so tiles need FragN / WarpsM in 1-4). Default on CUDA only
  (`SHARPLIGHT_CONV_CL_SCALED=1` on Vulkan too, e.g. for `ConvChannelsLastScaledTests`' launch checks; up to 37 % slower there at b1, #468 §265; `=0` = conv_cm's scaled form). A scaled conv's input is written once per value
  (#542, §260): a conv_cl producer's store / split-K reduce writes it too (`YS`; `YS_ONLY` skips the f32 output when only scaled convs
  read it), else the first scaled reader stages it for all (`_scaledStaged`); `SHARPLIGHT_CONV_CL_SCALED_SHARED=0|stage|both`. `conv_dw`, `pool`
  and `resize` write it too (#566, §263; #573, §267) in `conv_ys.slang`'s tiles (shared with `conv_splitk_reduce`; a new one-output-per-thread producer can reuse `ys_tile` / `ys_pack`). conv_cm's store writes it
  through its subgroup's `sC` slice (RGB stems, #587, §269; SPLITK > 1: the reduce). The items must stay bit-identical to `conv_cl_stage` (`conv_scaled_item`). Concatenations read only by scaled convs (#567, §264; any part count when at
  most one part's producer cannot write) get one scaled form whose channel ranges the parts' producers write (`_scaledConcatTargets`,
  `ScaledConcatOutputFor`: `YS_PS` / `YS_EN` give the range's layout; a C2f Split's source conv covers its slice parts), other parts are staged
  into it, and a part's own scaled readers read its range (`XE_N`); `SHARPLIGHT_CONV_CL_SCALED_CONCAT=0` off. A new `YS` producer must take
  `ScaledOutputLayout` macros. Consecutive slices from channel 0 that cover only part of their source (PSA / C2PSA's Split, #574, §268) make the
  source write all its channels there, over the following parts' ranges, when `OverlapSlices` finds every scaled read of those channels
  before the overwriting parts (ancestors); its other slices' scaled readers read views (`ScaledConcatTarget.Overlap`). `PlanChannelsLastConcats` still skips scaled readers. A residual Add of two conv outputs becomes the
  store epilogue of the conv only the Add reads (`FoldConvEpilogues`, #573: mobilenetv2's Add(shortcut conv, project conv)), so its output writes `YS` too. The scaled form steps 64 K (`CL_SINGLE`) from 64-value reductions and splits K down to
  128 per part only for outputs of ≤ 3 · 2^16 values (#469, §249; `SHARPLIGHT_CONV_CL_SCALED_TBK=32|64` forces the step). `SHARPLIGHT_CONV_CL_MACROS` passes experiment macros to conv_cl.

- Row norms whose readers take several norm rows as one row through a reshape (#1117, benchmarks §341: the per-head gated RmsNorm before
  a gated DeltaNet's fp8 output projection, 128-value rows read as [T, heads · 128]) write the fp8 GEMM's E4M3 rows as parts of the reader
  row (`RowNormKernelSource.Fp8Output.Group`, `_copyRowGroups`; row-count guards scale by the group) and skip their f32 rows;
  `SHARPLIGHT_NORM_GROUPED_COPY=0` off, `GroupedNormCopyTests` checks it bit for bit against `quantize_fp8`. f16 copies are not grouped
  yet (the gated product is unbounded, so it needs a row-ranged copy). Row norms of short rows take narrower workgroups at prefill sizes
  (`RowNormThreadsFor`: halved from 256 down to 64 while each thread keeps two values; 128-value rows 48 → 37 µs on the RTX 4090).
  On CUDA, rows of up to 256 values (a multiple of 32, of 128 with an E4M3 copy, no q8_1 copy) take one 32-lane subgroup per row, four
  rows per workgroup (#1215, benchmarks §353; `RowNormKernelSource.SubgroupRows`, `SHARPLIGHT_NORM_SUBGROUP_ROWS=0` off / `=n` rows per
  workgroup): subgroup sums only (no shared memory, no barriers), lane l holds values l + 32 j, so each 128-value E4M3 group is four of a
  lane's registers and is quantized there (byte stores, `GroupedNormCopyTests` keeps it bit-identical to `quantize_fp8`). Used at every row
  count, so a row's sums do not depend on the batch; an explicit `SHARPLIGHT_NORM_THREADS` keeps the workgroup-per-row layout.

- Page-locking mapped weights (#1427, benchmarks/1427.md): streamed segments and sparse expert compilations lock the mapped weight files
  read-only (`CudaDevice.TryRegisterHost`), which needs `READ_ONLY_HOST_REGISTER_SUPPORTED`. Driver 610.57 (open module, HMM on;
  fedora-ws and fedora-blackwell) reports 0. Its read-only locks fail with 801, and read-write locks of read-only mappings fail with 1. Driver 595.112
  (RTX 5090) reports 1. `TryRegisterHost` then tries only the read-write lock, which works for writable memory only (#1009). Without
  read-only registration, mapped streamed weights go through the staging uploader on the calling thread and sparse compilations are dropped
  (CPU-only small expert passes; one timing-log line per device). `SHARPLIGHT_CUDA_STAGED_COPIES=1` (`CudaDevice.StagedExpertCopies`)
  keeps them by copying the selected experts through `CudaStagedCopier`: two page-locked slots, filled by `cuLaunchHostFunc` host functions on the
  load threads and copied on the upload stream. It is off by default because split decode measured slower than the CPU alone on the RTX 4090.
  Check a driver with `tools/cuda-host-register-check.py`.
- HMM expert copies (#1432, benchmarks/1432.md): where the device has no read-only registration but reads pageable memory
  (`CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS` = 1, `CudaDevice.PageableMemoryAccess`; driver 610 on fedora-ws / fedora-blackwell), sparse
  compilations keep their expert banks with an empty `_registeredWeights` range and copy the selected experts with `CudaHostGather`: a
  hand-written PTX kernel (ISA 7.0, no NVRTC) that reads the host virtual addresses over PCIe, up to 128 copies per launch on the upload stream,
  no CPU work. It needs the pages mapped for the device first: a GPU fault on pageable memory is serviced by the CPU (0.3 GB/s, every core
  busy), so `RegisterHostRange` maps each bank's experts at load with `cuMemPrefetchAsync` to the device (`CudaDevice.MapForDevice`;
  ~3.3 GB/s, ~2 s for Qwen3.6-35B-A3B's 22 sparse layers). A prefetch of a shared file mapping migrates nothing; `cuMemAdvise(ACCESSED_BY)`
  does not map. Warm gathers ran 13 GB/s (the x8 link's pinned rate) and CPU reads don't unmap the pages. Only ranges the *driver* refused take
  this path (`TryRegisterHost(..., out overBudget)`): anonymous memory would migrate on the prefetch, and the expert cache's slots
  (`CopyDiskChunk`) never go through the gather. Opt-in, `SHARPLIGHT_CUDA_HMM_COPIES=1` (`CudaDevice.HmmExpertCopies`); it takes precedence over
  `SHARPLIGHT_CUDA_STAGED_COPIES`. Off by default because on the RTX 4090's x8 link split decode is only on par with the CPU alone (copying an
  expert over the link costs more than the CPU's product on it; the balance keeps ~0.2 of 8 slots on the GPU) and the device mappings of a
  loaded host's page cache are sometimes dropped (a later gather faults: 9 -> 2 GB/s after 60 s idle in one of two tries). Worth measuring
  where the link is wider (PCIe 5.0 x16). `tools/cuda-hmm-copy-check.py FILE` measures the copy paths on a driver.

- Available memory and driver objects (#1422): `CudaDevice.GetMemoryInfo` adds `ReusableDriverBytes` to the driver's free memory — the
  modules of the kernels the device keeps loaded (cubins), the cuBLASLt handle and the idle part of the driver's stream pool (it keeps a
  destroyed stream's memory for the next stream: 67 segment streams took 36 MiB, the next placement's 70 took 2 MiB). Each is measured as
  the drop of `cuMemGetInfo`'s free memory across its call under `_driverMemoryLock`, which `Allocate` / `Free` also take, and clamped to
  what the object can take. New driver objects a later compilation would create again belong there (create them through the device);
  otherwise every compilation after a model's first sees less available memory and a placement at the edge moves a layer to the
  fallback (Mistral Small 4 119B Q4_K_M: first decoder 53 GPU groups, later ones 52, logits differ). Unmeasured: events, page-locked
  staging mappings (~8 MiB stayed on that model). Debugging a "first run differs" report: compare `Plan.Describe()` of the decoders first.

- Memory-bound passes of long prompt steps (#1554, docs/benchmarks/1554.md): from ~1,000 rows a hidden-4096 f32 plane (16 MB per 1,024 rows)
  stops staying in the 96 MB L2 of the RTX 5090 between launches, so a pass reading a GEMM's f32 output also pays for the write-back of
  that output's dirty lines. The norm, `quantize_fp4` and `rope_qkv` at 8,192 rows run at ~1.7-1.9 TB/s counting that, i.e. at the DRAM
  ceiling: they only get faster by moving fewer bytes (fold a pass into the producer's store, keep values in registers instead of reading
  twice, 16-bit planes: #1483 / #1572 / #1571). No performance counters in the 9031898e6dc8 container (`ncu`: ERR_NVGPUCTRPERM).
- bf16 down input (#1572, docs/benchmarks/1572.md, `GraphLowerer.EmitDualFp4GemmBf16`; under every precision since #1944, owners' decision
  Q83 — but the dense form only runs where the `F4_QOUT` row store of #1476 does not, i.e. with `SHARPLIGHT_FP4_QSTORE_MIN_ROWS=0`): the dense dual
  gate / up FP4 GEMM stores SiLU·mul as bf16 (`Y_BF16` with `DUAL`) into the first half of the f32 value's memory once every reader takes the
  FP4 rows (`ReadersUseCopy`, deferred), and `quantize_fp4` reads it (`Q4N_BF16`). It runs at every row count (`NativeFp4MinRows` 1 only),
  never mixed with f32 steps: a step-dependent precision would break batch invariance. `SHARPLIGHT_FP4_DUAL_BF16` overrides it. FP4 PPL
  needs the whole wikitext-2 text (97 x 3,072 tokens) to resolve 0.1 %: on 16 sequences the same change read +0.67 %, on all of them +0.12 % ± 0.11 %.
  The expert-grouped dual form (#1840, `EmitNativeFp4MoeBf16` / `UseMoeFp4Bf16`): `Y_BF16` with `DUAL` and `F4_MOE` stores item t's row at
  16-bit word t · N, `quantize_fp4` (`Q4N_BF16`) codes the per-item FP4 rows (`_fp4ItemCopies`, MinRows in items = the grouped GEMM's first
  batch, matvec max + 1) at every batch the grouped launches serve; off while the `F4_QOUT` item store is on (`SHARPLIGHT_NATIVE_FP4_MOE_QSTORE`).
- Residual add in the GEMM's store (#1149, docs/benchmarks/1149.md, `GraphLowerer.ResidualGemm.cs`): a `fused[Add]+RmsNorm` whose Add sums a
  weight matmul's product (read nowhere else) and the f32 residual stream takes the matmul as its `MatMulHead` (`FoldResidualMatMuls`, after
  `FoldMatMulEpilogues`; f16 / bf16 weights with `native_gemm_f16`, block-scaled E4M3 with `native_gemm_fp8`, NVFP4 with the FP4 GEMM: `F4_RES`
  of `gemm_fp4_native.cu` from `Fp4ResidualMinRows` = 768 rows, #1554 — below that the planes stay in L2 and the GEMM's residual read costs more). `LowerMatMul(..., residualNorm: true)`
  gives the Add only to the prompt GEMMs (`H_RES` of `gemm_f16_native.cu` from `LibraryGemmMinRows`, `F8N_RES` of the FP8 prompt tiles
  above 64 rows incl. `gemm_fp8_tma.cu` and stream-K; not the decode forms nor the generic skinny / split-K epilogues: at decode sizes the
  residual read cost the GEMM 2-3 µs and the norm saved nothing) and returns the steps none applied it; the norm stays **one** launch with a stored form (`RowNormStoredForm`: reads the Add's output, loads neither operand, skips its
  pass-1 store) for the other steps — never emit a second row-norm launch for the same norm output: its copies (`_fp8Copies`, `_halfCopies`, ...)
  are registered by the first `EmitRowNormKernel` only. Bit-identical (`__fadd_rn`, the same f32 add; `ResidualGemmTests.SwitchChangesNoBit`).
  In-place (y may be res): load a fragment row's residuals before any of its stores, or every load waits behind the previous store (+3x the
  cost); an L2 prefetch of the tile's residual at tile start did not help (f16) or hurt (FP8). `SHARPLIGHT_RESIDUAL_GEMM=0` off.
- bf16 residual stream (#1483, docs/benchmarks/1483.md, `GraphLowerer.ResidualBf16.cs`; default since #1944 per store: FP8 / NVFP4 stores
  under Strict / Fast / Reduced, the f16 / bf16-weight store only under Fast / Reduced (Strict keeps dense BF16 models f32), never under
  `MatrixPrecision.Full` or batch-invariant loads (`ResidualBf16Stream(quantizedWeights)`), `SHARPLIGHT_RESIDUAL_BF16=0` / `=1` forces it): the residual
  stores of #1149 read / write the residual as a bf16 plane (`RES16_IN` / `RES16_OUT` row thresholds in `gemm_f16_native.cu`, `gemm_fp8_native.cu`,
  `gemm_fp8_tma.cu` and, since #1944, the FP4 GEMM's `F4_RES` from its 768 rows; element e = 16-bit word e) from their prompt rows on; the plane's readers (its own norm's stored form, the next residual
  group's store or norm) are a `Bf16Plane.Readers` set that must be empty after lowering. Never let a store read and write overlapping residual planes of different widths (other
  threads' elements). Exactly "round the residual to bf16 after every add" (logits equal an emulation bit for bit); +2-19x KL to Full on
  bf16 models, 0.5-1.2 % of a prompt step on the 4090; wikitext-2 PPL within noise on Qwen3-8B-FP4 / -FP8 (docs/benchmarks/1944.md).
- Int8 implicit-GEMM conv (#1709, docs/benchmarks/1709.md, `conv_int8.cu`, `GraphLowerer.ConvInt8.cs`): convs with the `int8_codes` attribute
  (static int8 QDQ CNNs, `QuantizedProducts`) on `NativeGemmInt8` devices, every matrix precision (exact int32 sums). x is int8 channels-last
  [N][H][W][CP] (CP = C padded to 4 / 8 / a multiple of 16 = the cp.async size), written by the producing int8 conv's store (`CI8_Y8`, staged
  through shared memory for 16-byte stores; `Int8OutputFor`, "int8 out only" skips the f32 y when only int8 convs read it) or staged by the
  first reader (`conv_int8_stage`, ~3 µs at ResNet sizes). #1722: fused elementwise groups write it too (`TryLowerElementwiseInt8`,
  `GraphLowerer.ElementwiseInt8.cs`: one element per thread, 4 lanes per pixel join their codes by two shuffles; the codes' f32 store is
  skipped when only int8 convs read them outside the group), and a group materializing both codes for int8 convs and another value (a
  ResNet stage's first residual block: codes + dequantized residual) becomes the last-scheduled int8 conv's epilogue with `ConvCodes`
  (`CI8_EPI_CODES`: the epilogue returns y and sets the codes CI8_Y8 stores). For batches whose config splits K the conv instead runs alone
  plus the group as its own launch writing the same int8 tensor (`LowerConvInt8WithCodes`, `_launchCondition`): a split's last block
  runs the epilogue for the whole tile, so residual reads + f32 store there cost more than the separate launch. ResNet-18 QDQ has no stage
  launch left. Weights [O][KP] tap-major int8 +
  f32 row scales, derived on upload. Tiles 128x64 / 64x128 (8 warps) or 64x64 (4 warps) with a K split whose last block adds the int32 slices
  (`ChooseConvInt8`, tuned in a harness: the split's partial traffic costs about an idle third of the SMs). Each block starts its K steps at
  its own offset (`CI8_ROTATE`): blocks of one wave otherwise read the same weight lines in lockstep (-5-8 %). Its epilogue is generated CUDA
  (`ConvInt8EpilogueSource`, with the int8 GEMM's `NativeMmqEpilogueHelpers` / `NativeMmqEpilogueExpression`) with any number of scalars (`CI8_EPI_SCALARS`, #1740),
  per-channel vectors and residuals, so the fusion planner gives int8 convs `ConvHead`s beyond `MaxConvEpilogueArgs` (`ConvInt8EpilogueFits`).
  #1724 (docs/benchmarks/1724.md): the gather goes through L1 (`cp.async.ca`; neighbouring taps hit), a step inside one tap (CP a multiple
  of `CI8_BK`) computes its input offset once, three stages, and CUDA takes 128-value K steps where KP % 128 == 0 (`ConvInt8Config.StepK`;
  Vulkan stays at 64): ResNet-18 QDQ b8 0.340 → 0.275 ms on the RTX 4090, bit-identical. Still gather-bound (removing the weight copies
  saves 0.6 of 12.6 µs, removing the gather 3.4; stages, sliced-K warps and copy/MMA interleaving change nothing) with ~3 µs fixed cost
  per launch; next step there: the C = 3 stem (#1790, below). A shared-memory input halo per channel chunk (#1789, docs/benchmarks/1789.md)
  was slower at every batch (its copies sit on the first step's critical path in a ~one-wave grid; even a free halo would save only 2-7 % since the
  128-value steps). Harness: `bench/conv_int8/run.py` (ResNet-18 shapes with `ChooseConvInt8`'s configs, CPU check, output hashes). Vulkan has no int8 conv yet (#1723). `SHARPLIGHT_CONV_INT8=0` / `SHARPLIGHT_CONV_INT8_PRODUCERS=0` off;
  `SHARPLIGHT_CONV_INT8_ELEMENTWISE=0` / `SHARPLIGHT_CONV_INT8_CODES=0` turn off #1722's two parts.
  Max pools of codes (#1735, docs/benchmarks/1735.md): `QuantizedProducts.RewriteMaxPool` turns `MaxPool(codes · s)` into
  `MaxPool(codes) · s` (bit-exact for s > 0 when every window has a tap), and `PlanPoolHeads` (`GraphLowerer.PoolInt8.cs`, after
  `PlanInt8ConvInputs`) folds a max pool whose only reader is a group writing int8-conv codes into that group (`LoweringUnit.PoolHead`, label
  `Pool+fused[...]`: each element's window max computed in `TryLowerElementwiseInt8`'s kernel). A pool of codes an int8 conv produces
  (C % 16 == 0) is registered as one more int8 reader of them (`_int8Pools`), so the conv stores only the int8 channels-last codes and the
  kernel reads those as 32-bit words (warps of a workgroup = the next channel quads of the same 8 pixels, so a pixel's 32-byte run is read
  once per workgroup). ResNet-18 QDQ b32 0.988 → 0.820 ms. `SHARPLIGHT_CONV_INT8_POOL=0` / `SHARPLIGHT_CONV_INT8_POOL_CODES=0` off.
  Stem (#1790, docs/benchmarks/1790.md): the weight copies go through L1 (`CI8_B_CA`; the blocks of an SM read the same weight rows, and
  the stem's `.cg` weight stream was a third of its time), and 128-value K steps need at least 8 64-value steps (`ConvInt8WideMinSteps`:
  fewer cost the second block per SM). ResNet-18 QDQ stem b8 30.5 → 24.3 µs, b32 101 → 77. `SHARPLIGHT_CONV_INT8_B_L1=0` /
  `SHARPLIGHT_CONV_INT8_WIDE_MIN=<steps>` for A/B.
  Stem + max pool in one launch (#1904, docs/benchmarks/1904.md): `PlanConvPools` (after the concat planning, before liveness) moves a folded
  pool over an int8 conv's codes and its group into the conv's store (`LoweringUnit.PoolTail`, `ConvInt8Pool`, `LowerConvInt8Pooled`, label
  `... +pool 3x3 s2 fused[...] 7x8`): `CI8_POOL` tiles are the conv region under a block of pooled pixels (overlap recomputed, rows past it
  dead), the codes go through shared memory, `__vmaxs4` takes the window max and `CI8_POOL_EPI` (the pool group, generated beside `CI8_EPI`
  with shared scalars) stores the pooled f32 / int8 codes. Such stems read the image space-to-depth (`Int8SpaceToDepth`, only for convs in
  `_pooledConvs`: [N][H/2][W/2][4·CP], the conv as stride 1 over 4·CP channels, 16-byte copies; without the fold it is slower in the graph,
  b32 77 → 88 µs). The stem's main loop is gather-bound (~73 µs at b32 with no output at all), not bound by its output.
  ResNet-18 QDQ b32 0.748 → 0.714 ms. `SHARPLIGHT_CONV_INT8_POOL_CONV=0` / `SHARPLIGHT_CONV_INT8_S2D=0` off,
  `SHARPLIGHT_CONV_INT8_POOL_ROWS=128|256` / `_POOL_STAGES` for A/B. The stem is otherwise bound by its QDQ → ReLU → QDQ store epilogue (#1903).
  Residuals from codes (#1924, docs/benchmarks/1924.md, `GraphLowerer.ConvInt8Residual.cs`): a residual operand of an int8 conv's store
  epilogue that is `codes · s` (ResNet's identity shortcuts; `Int8ResidualOf`) is read as the int8 channels-last code
  (`const signed char* e<i>` at `rcl`, the store's [N][HO][WO][O] index) times s with `__fmul_rn` (never contracted into the Add: the
  same rounding as the producer's Mul, so bit-identical). `PlanInt8Residuals` (after `PlanConvPools`) also lets the producer (`+int8 codes
  out` conv or the stem's pooled group) skip the f32 store where only such epilogues read the value (label `int8 codes out only`); a reader
  with codes of its own that splits K at some batch runs its group as a separate launch reading f32, so the producer is then emitted twice
  under launch conditions (`LowerInt8ResidualProducer`). `ExtendInt8Residuals` keeps the codes' channels-last form alive until the last
  residual reader. Label `residual from codes`. ResNet-18 QDQ b32 0.715 → 0.666 ms. `SHARPLIGHT_CONV_INT8_RESIDUAL_CODES=0` off.
  Vulkan's `conv_int8.slang` still reads the f32 residual.
  Pooled codes (#1931, docs/benchmarks/1931.md): with #1929's requantize drop (default) the pool's output is itself the codes layer1's int8
  conv reads (no post-pool QDQ group). `PlanPoolHeads` then folds the pool into its other reader's elementwise group when that is its only
  other reader (`Pool+fused[Mul]`, codes = the window max as it is, `TryLowerElementwiseInt8`'s `codes`), or keeps the pool's unit as an
  `_int8CodePools` entry when the other readers are int8 conv store epilogues (ResNet: the shortcut's `Mul(P, s)` sits in layer1's second
  conv's store): label `Pool int8 out only` / `Pool +int8 out` (f32 too). `PlanConvPools` takes either into the stem's store (`+pool 3x3 s2
  fused[]` with `ConvEpilogue([], P, P)` where the f32 may be needed), and `Int8ResidualOf` reads such a pool's output in an epilogue as the
  code itself (no scale), so ResNet's stem stores no f32 at all. Same launches and times as the #1904 / #1924 forms (b32 0.668 ms).
- Store epilogue of the dense int8 MMA GEMM (#1692, docs/benchmarks/1692.md, `GraphLowerer.NativeMmqEpilogue.cs`): `gemm_mmq_native.cu` applies
  `MQN_EPI1(m, n, t)` over `MQN_EPI_FIELDS` (scalars, column vectors, tensors of the product's shape; one-element constants as float
  kernel arguments `MQN_EPI_SCALARS` after `T`) where the fusion planner gives a Q8_0 product a `MatMulHead` (`NativeMmqEpilogueWeights`), not for q / k / v multi-output members.
  The store runs at one block per SM (180 registers) while the tensor cores wait, so epilogue arithmetic costs directly: `__fdiv_rn` by the
  output-QDQ scale made a [768 → 768] store 12 µs slower than the separate launch until it became a reciprocal multiply with one FMA
  correction (`div_rc`), and erff is ~13 µs of a [768 → 3072] GELU store (common.slang's A&S `erf_approx` with an IEEE reciprocal was slower
  still, 80 vs 72 µs). Fused vs separate at 1,576 rows (RTX 4090): q / k / v + scale 41 vs 50 µs, o + QDQ + bias + residual 23 vs 25.5,
  up + QDQ + bias + GELU 72 vs 72. `SHARPLIGHT_NATIVE_MMQ_EPILOGUE=0` off.
  #1710: the epilogue runs over all accumulators before the first store — `mq_st2` / `mq_st1` are `asm volatile` with a memory clobber, so
  epilogue loads interleaved with the stores each waited for the previous store (up + GELU 70.5 → 63.2 µs, DINOv2-L o + layer scale + residual
  36.2 → 32.7). `MQN_YSPLIT` (column members of a sliced product, each with its own output and `MQN_EPIS`) runs one store loop per member
  (a generic lambda over `mq_member<M>`), so each loop holds only its member's epilogue (46.1 → 43.9 µs before the pre-store pass).
  #2429: `MQN_YSPLIT_H` (member bit mask) also stores the K / V members as the f16 copies encoder attention reads (`SlicedMemberKvHalfCopy`,
  `yh_0` .. `yh_2` after `y_1` / `y_2`, `cvt.rn.f16.f32` as `fe`'s own conversion), `MQN_YSPLIT_HO` skips their f32 rows (a second variant per
  configuration, picked once `KvHalfCopy.HalfOnly` settled) — as the Slang GEMM's `MM_EPI_YSPLIT_H` / `_HO` (#1940). Replaces #2401's two
  "→f16 k/v rows" launches per layer; `SHARPLIGHT_NATIVE_MMQ_KV_F16=0` restores them.
  #1740: never write a layer's constants into a generated kernel's source. The QDQ scales (and `div_rc`'s rounded reciprocal) were
  `asfloat` literals, so every layer compiled its own ~2,000-line `gemm_mmq_native` (52 of ViT-B/16 QDQ b1's 175 PTX kernels, 136
  of DINOv2-L b8's 275; docs/benchmarks/1740.md); `EpilogueScalars` now passes them as `FloatArg`s (a slot per constant value, in order of use, so the source depends only on
  the group's structure) for the int8 GEMM's single and `MQN_YSPLIT` epilogues and `conv_int8`'s. Same value, same arithmetic: outputs bit-identical.
