# ONNX models

Agent notes moved from CLAUDE.md (#1065). ONNX translator notes (maps, ImageDecoder), ONNX decode attention, ONNX CPU benchmarks against ORT. Coverage: docs/onnx-support.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- ONNX CPU benchmarks (#74, benchmarks §152): `bench/results/onnx-cpu-1128/ab.sh` runs this build, another build's `OnnxBench.dll` and ORT CPU
  pinned to the same cores (a venv with the `onnxruntime` CPU wheel is enough for `ort_latency.py ... cpu`). The onnx wheel ships no
  backend node test data: write it with `onnx.backend.test.case.node.collect_testcases(None)` the way `backend-test-tools generate-data`
  writes model cases, into `~/models/onnx/backend-node-<version>` (found by Sharplight.Import.Onnx.Conformance). GEMMs on prepacked f32
  weights are L2 row-blocked (`MatMulOp.GemmBlockedBody`; `SHARPLIGHT_CPU_NO_GEMM_L2=1` for the old order, bit-identical either way).
  When their packed operands exceed half the L3 (`CpuTopology.LastLevelCacheBytes`), they run in K chunks with the next chunk's activations
  packed under the current one (#304, §172; `SHARPLIGHT_CPU_NO_GEMM_K_CHUNK=1` off, also bit-identical; `MatMulOp.CacheBytesOverride` for tests).
  `CpuOp.Detail` of Concat / Copy prints operand layouts (`Layout.Describe`: `cl`, `clv`, `d` or strides; #236, §161). Concat and unary ops on
  inputs with non-contiguous rows keep the input's stride order (`CpuCompiledSegment.Permuted.cs`), like channels-last values: readers that
  need row-major data copy it themselves.
  Ops that may write their output over a dying input call `OfferInPlace(x, y, otherInputs)` after `AddStep` (ScatterElements / ScatterND,
  #233 §163); `ShareInPlaceBuffers` merges the buffers before the arena is packed when no later step touches the input's buffer, so the
  op must handle `x.P == y.P`.
  Channel concats are written in place (#291, §168): `PlanConcatsInPlace` gives each concat input (or C2f Split source) a slot before lowering,
  and producers call `PlaceInConcat(value, y)` on their fresh channels-last output, which turns it into a view of the concat's buffer (pixel
  stride = the concat's C). A new channels-last producer must write through `ChannelsLast.OutputPixelStride(y)`, not `y.Dims[1]`, before it
  calls that. A Split source may also take the concat's channels that non-slice inputs overwrite (PSA, #341 §185) when
  its descendants run before the concat; an overlapping producer then writes in place only if all readers of the views it covers are
  lowered (`OverlappedReadsDone`), else the concat copies it. `SHARPLIGHT_CPU_NO_CONCAT_IN_PLACE=1` turns it off. An Add after a channels-last conv's activation (C2f `x + SiLU(conv)`, or an addend
  whose strides differ from the output's) is `OutputEpilogue.Shortcut`, read at its own pixel stride (#310, §179); `ChannelsLastConvOp` /
  `WinogradConvOp` apply it (`AbsorbEpilogue(..., shortcut: true)`), and `ChannelsLastDepthwiseOp` (`stridedShortcut: true`, any rank-4
  addend strides, e.g. PSA's NCHW attention output; #330 §180); other ops must not be handed one. Without an activation, a residual whose
  output has a concat slot becomes the shortcut too, so that output is written into the concat. GELU's vector erf is f32 (`ScalarMath.ErfFastV`, ≤ 1e-6 GELU error); the Erf op keeps the double form.
  The survey's R-CNN inputs give 0 detections (the mask head never runs): `bench/onnx/make_photo_refs.py <image>` (venv with onnxruntime +
  pillow, `~/venvs/ort` on fedora-blackwell) writes `survey/{fasterrcnn,maskrcnn}-12-photo.json` from a real photo (#289, §165;
  `bench/results/onnx-cpu-289/ab.sh` uses them). Winograd `auto` runs on AVX-512 from batch 16 (Mask R-CNN's mask head, ResNet-50 ≥ b16),
  on any topology since #318 (§177): on several L3s its tasks are split into one contiguous range per L3 (`CpuParallel.For(n, body, caches)`,
  `CpuThreadJob` starts each thread in the range of its CPU's cache, `CpuTopology.LastLevelCaches` / `CurrentLastLevelCache` from Linux sysfs;
  `SHARPLIGHT_CPU_NO_WINOGRAD_CACHE_SPLIT=1` off). Task scratch bound: 192 KiB with AVX-512 (Zen 4 / Zen 5, §177 / §236), 448 KiB on AVX2 / below at ≤ 16 threads (#333, §235;
  `SHARPLIGHT_CPU_WINOGRAD_SCRATCH_KB=n` for sweeps). On 68a2a82ba96a (EPYC 7663) the runner's cgroup caps a process at ~48 CPUs (`/sys/fs/cgroup/cpu.max`):
  the default thread count there is 48, not 112, and more threads get throttled (112 threads halve TinyLlama decode, #615 §285; best-of-N op timings hide it). `CpuThreadJob` adds to its completion count once per range, not per claim (#615: per-claim adds cost ~12 µs per 1024-item loop at 56-112 threads); `CpuParallelTests.LoopOverheadTime` / `BroadcastReadTime` time the bare loop. `SHARPLIGHT_CPU_PIN=core|cache` (#622, §285.1, Linux, off) pins pool worker i to one CPU / L3 (round robin over the L3s): 15-30 % on 30-500 µs codebook products at 48 threads, no decode gain, and `core` loses when the host's other containers take its cores. On the 2-CCD Ryzen 9950X (#625, §285.2) `core` costs 10-32 % of Q8_0 / AQLM decode and `cache` gains nothing clear. Under the swarm's load, compare CPU kernels by per-op minima (`SHARPLIGHT_CPU_PROFILE=min`,
  `bench/results/onnx-cpu-318/perop.sh`) with the direct convs of the same run as a noise control; model minima move by ±30 %. The channels-last conv prefetches its next
  weight chunk into L2 (`SHARPLIGHT_CPU_NO_CONV_PREFETCH=1` off).
  A cross-step weight prefetch (#306: thread-pool claims prefetching later steps' packed conv weights) was measured and removed
  (§175, #317): no gain on Zen 3, 5-10 % slower on the Zen 5 9950X with AVX-512 (also with plain loads); don't re-add it without a new idea.

- ONNX maps and ImageDecoder (#54): ai.onnx.ml map values are keys / values tensor pairs in the translator (`OnnxTranslator.Maps.cs`; graph
  I/O `name.keys` / `name.values`, ZipMap's sequence of maps `[C]` keys + `[N, C]` values). `tools/gen-onnx-ml-tests.py` writes the map
  cases (MapProto / SequenceProto data). ImageDecoder folds constant bytes and decodes runtime bytes in the IR `ImageDecode` op (CPU only,
  #237; fixed `[H, W, C]` with `OnnxImportOptions.ImageSizes` / a declared shape, else flattened `[H·W, C]` + `OnnxOutputLayout.OuterSymbols`).
  Codecs live in `Sharplight.Images` (on top of Core since #1085: public `ImageCodec.Decode` / `Read` return an `RgbImage`; the op uses the internal
  `DecodeSamples` with its gray / BGR layouts). Since #2296 they are SkiaSharp's (`SkiaImageDecoder`; native `libSkiaSharp` per RID, Linux from
  `SkiaSharp.NativeAssets.Linux.NoDependencies`, the version Avalonia uses in Studio): JPEG and WebP through libjpeg-turbo / libwebp are bit-exact
  with Pillow, which the node tests compare exactly (#2296 checked 4:4:4 / 4:2:2 / 4:2:0 / progressive / gray JPEG and every libwebp fixture; JPEG
  ~3x faster than the former managed decoder). JPEG 2000, TIFF, Netpbm, PSD and TGA are refused by signature (`NotSupportedException`; human
  decision in #2296, the three node tests are skip-listed). `Sharplight.Images.Tests` compares fixtures with Pillow decodes
  (`tools/gen-jpeg-tests.py`, `tools/gen-webp-tests.py`; a venv with `pillow numpy` is enough). `ImageCodec.DecodeSamples(data, maxPixels)` checks
  the header's size (`SKCodec.Info`) before any image-sized allocation (`ImageTooLargeException`, #255; `ImageDecodeOp` passes its compiled bound);
  Skia needs a header up to the first scan / IDAT, so hostile-header tests patch real files.

- Dynamic int8 files (#1696, benchmarks/1696.md): DynamicQuantizeLinear is emitted as Reduce / Round(Div) / Clip (bit-equal to ORT's codes)
  and MatMulInteger / ConvInteger as f32 GEMMs / convs of the zero-point-shifted integers (exact products, f32 sums). The CPU lowering (#1714,
  benchmarks/1714.md, `CpuCompiledSegment.DynamicInt8.cs`) runs `MatMul(Clip(Add(Round(Div(x, s)), z), 0, 255) - z', W)` with integer weights in [-128, 127]
  as one `DynamicInt8MatMulOp`: codes u - 128 quantized while packing (`IntGemm.PackDynamic`, bit-equal to the graph's), the int8 tile, the
  zero points as (128 - z') · Σw per column, then the file's scale Mul / bias Add / layer-scale Mul (per Slice of a merged q / k / v product too)
  and the usual epilogue; only on tiles with exact int32 products (`IntGemm.ExactProducts`: VNNI, Arm64 `sdot`; not `pmaddubsw`, whose int16 pairs
  saturate on -128 · -128, nor the x86 `sdot` emulation). Same values as the decomposed graph; `SHARPLIGHT_CPU_DYNAMIC_INT8=0` off. Whole-tensor
  Reduce max / min run as one parallel `MinMaxOp`. GPUs (#1716, benchmarks/1716.md): the Core pass `QuantizedProducts` rewrites the product
  into `MatMul(Clip(Add(Round(Div(x, s)), z - 128), -128, 127), <w>.q8) + (128 - z') · Σₖ W` (`RewriteDynamic`; `IsInt8` accepts
  `Round` + an integer one-element zero point), so CUDA / Vulkan take their int8 GEMMs with the scale / bias / layer-scale / residual in
  the store epilogue; it waits until CSE + `ProjectionMerge` have merged q / k / v (the import has one zero-point `Sub` per
  MatMulInteger), and the CPU lowering recognizes the rewritten form (zero-point offset 128, correction `Add` absorbed; still bit-equal).
  `SHARPLIGHT_DYNAMIC_INT8_PRODUCTS=0` keeps the f32 form. The GPUs' whole-tensor max / min (one workgroup per output: ~270 µs each at
  1.2 M values) run as split reductions (`ReduceSplit`, spatial.slang `reduce` with SPLIT, `SHARPLIGHT_SPLIT_REDUCE=0` off). Files of models with activation outliers (DINOv2-L) are chaotic: one f32-rounding flip of a uint8 code moves later
  per-tensor scales, so one batch's worst-image cosine to fp32 varies by ±0.03 between runtimes, ORT's own optimization levels and 1e-4
  input noise. Compare engines with `bench/onnx/int8_spread.py` (distribution over perturbed inputs; engines `sharplight-<provider>`), not one draw.

- Pattern fusions (#1526): the translator emits attention, GELU, LayerNorm, scaled scores and sibling projections as written in
  the file (`MultiHeadAttention` / contrib attention cores too, as BatchMatMul → [Add] → Softmax → BatchMatMul); the shared Core passes
  (`src/Sharplight.Core/Graph/Optimization/{AttentionFusion,GeluFusion,LayerNormFusion,ScaleFolding,ProjectionMerge}.cs`) fuse them for
  every importer. Don't add ONNX-only pattern code: extend those passes (unit tests in `tests/Sharplight.Cpu.Tests/Optimization`) and
  check counts with `bench/GraphStats` (docs/benchmarks/1526.md). Tests switch a pass off with `disabledGraphPasses: [GraphPasses.X]`.
  `GraphStats --only <names> --compare --dump <dir>` (#1550) limits the run to some models, prints max |optimized − import| per output
  (masks get padding) and writes both graphs as text. Score terms besides masks (#1550, `AttentionScoreTerms`): a constant per-head
  distance bias (T5) → `position_bias`, DeBERTa's c2p / p2c gathers → the disentangled bias; at batch > 1 both run in the batched form
  (#1569: distances within each sequence, disentangled rows [B·S, H, 2W]), and a per-sequence [B, 1, S, T] mask becomes the batched
  form's [B·S, T] mask (`BatchedAttention.HasSequenceMask`; the older per-row form is [B·S, B·T]). `GraphStats --batch 4` checks it.
- Static int8 QDQ files (#1692, docs/benchmarks/1692.md): the translator stays generic (QuantizeLinear → `Div, Round, Clip`, DequantizeLinear →
  `Mul`, constant weight DQs folded to f32 — lazily for int8 / uint8 with f32 scales (#1743): `OnnxFold.Dequantize` computes the values only
  when read and keeps the codes (`OnnxConst.ScaledCodes`, kept by `Transposed` / same-axis `Reshaped`; int8 with zero points 0, uint8 with 128),
  and `WeightValue` makes a weight with scales along rows a Core `ScaledCodesWeightSource`, whose codes `QuantizedProducts` (and
  `WeightInfo.ConcatRows` for merged projections) take directly, bit-identical to recovering them from the values); the Core pass `QuantizedProducts` recovers the int8 codes (per-row scale = largest magnitude / 127,
  smaller codes tried, values within 1e-3 of a code) and rewrites `MatMul(Clip(Round(·)) · s, W)` into `MatMul(codes, <w>.q8) · (s · sₙ)`
  (`q8_0` weight, unit block scales). GPU: `IntegerProductMmq` takes the int8 GEMM (also Vulkan `gemm_mmq` below Q8_0's large-only bound),
  `QuantizedProducts.IsInt8` sources quantize with `Q8_INTEGER` (q8_1 rows = the codes, d = 1: exact), CUDA's dense `gemm_mmq_native` applies the
  elementwise group in its store (`MQN_EPI1`, `GraphLowerer.NativeMmqEpilogue.cs`; `SHARPLIGHT_NATIVE_MMQ_EPILOGUE=0` off; one-element constants
  are float kernel arguments there, #1740, but literals in the Slang matmul store epilogues). Patch convolutions (#1703, docs/benchmarks/1703.md: one group, strides = kernel > 1x1, no
  padding, a map the kernel tiles; ViT / DINOv2 patch embedding) become the codes' patch rows (Reshape → Permute → Reshape, zero `Pad` to
  K % 64 = 0, which Q8_0R repacking and `gemm_mmq_native` need) × `<w>.q8` [O, K], scale vector, bias, Permute back (cancelled by the
  token flatten / transpose: `ViewChainSimplification` moves value-wise ops such as the output QDQ out from between the two reshapes so
  `TransposeSinking` can cancel them); `IsInt8` sees through Reshape / Permute / Contiguous / zero Pad. Every other one-group conv (3x3, 1x1, strided
  CNN convs; #1709, docs/benchmarks/1709.md) becomes `Conv(codes, <w>.int8codes)` with the attribute `int8_codes` (W' = codes · s · sₙ, f32:
  the same values, no dequantizing Mul in front), which CUDA runs on `conv_int8.cu` (docs/notes/cuda.md), Vulkan with int8 cooperative matrices on `conv_int8.slang`
  (#1723, docs/notes/vulkan.md) and every other backend as a plain f32 conv; `QuantizedProducts.ConvCodes` gives the backends the codes and row scales back. Not covered: uint8 / non-zero zero points, runtime scales; prologue quantization
  from the producer (#1702, below); a faster Vulkan int8 GEMM (#1704).
  Requantization with the same scale (#1903, docs/benchmarks/1903.md): `Clip(Round(Relu?(Clip(Round(x / s)) · s) / s))` (the output QDQ →
  ReLU → input QDQ every int8 conv of a QDQ CNN ends in, also after the residual Add) becomes one `Clip(Round(x / s))` with the intersected
  bounds ([0, 127] with the ReLU): exact for f32 s in [1e-30, 1e30], so the conv epilogue does one division / rounding / clamp. The divisor and
  the dequantize constant must be the same f32 (not merely `PatternValues.Close`).
  Through a max pool (#1929, docs/benchmarks/1929.md; on by default since #1931, `SHARPLIGHT_QDQ_POOLED_CODES=0` off): `IsInt8` also sees
  through a max pool whose every window has a tap (`IsCoveringMaxPool`), and `Clip(Round(Relu?(MaxPool(codes) · s) / s))` whose bounds hold
  every code (ResNet's stem: conv → Q [0, 127] → pool → DQ → Q [-128, 127]) becomes the pooled codes themselves (CPU: one FakeQuant and one
  Mul pass less). The GPUs' int8 lowering folds such a pool whose output int8 convs read directly (#1931, docs/benchmarks/1931.md,
  docs/notes/cuda.md "Pooled codes"): into its dequantized reader's elementwise group, or alone as `_int8CodePools` (int8 codes + the f32
  output where an epilogue needs it), on CUDA into the stem's store; ResNet-18 QDQ outputs are byte-identical either way.
  CPU (#1794, cpu-kernels.md "Dynamic int8 products"): the codes' Div / Round / Clip, the column scale, the output QDQ and the bias run inside
  `DynamicInt8MatMulOp` (codes packed from the f32 rows), leftover chains as one `FakeQuantOp`.
- QDQ activation codes from their producer (#1702, docs/benchmarks/1702.md): the row kernel computing `Clip(Round(x / s))` (a LayerNorm folds
  into it as a head norm, `RowNormKernelSource.LayerNormMode`, `SHARPLIGHT_LAYERNORM_HEAD=0` off) stores the integer q8_1 rows of the int8 GEMM
  readers from their first row (`AddIntegerQ8CopyOutput`, `Q8Integer`: a byte per code, subgroup sums per block; readers take them through
  `_integerQ8Copies` / `ProducerQ8CopyOf`; `SHARPLIGHT_INTEGER_Q8_COPY=0` off) and skips the f32 codes there. Readers' weight types are
  predicted with `ReaderWeightType` (Q8_0 → Q8_0R before the weight is bound): without it every Q8_0 reader looked like an f16 GEMM and its
  producer wrote an unread f16 copy. Disable with `disabledGraphPasses: [GraphPasses.QuantizedProducts]`.
- QDQ q / k / v and layer scale in the int8 GEMM's store (#1710, docs/benchmarks/1710.md): `ProjectionMerge` makes one product of the q / k / v
  projections, sliced into members that each requantize and add their bias; `FindSlicedProductEpilogues` (`LoweringUnit.SlicedEpilogues` /
  `SliceHead`) lets CUDA's `gemm_mmq_native` store every member's group into its own output (`MQN_YSPLIT`, `MQN_EPIS`; the member units run only
  for the batches the GEMM does not serve; `SHARPLIGHT_NATIVE_MMQ_SLICED_EPILOGUE=0` off). Groups with more than 3 tensors (DINOv2's scales,
  bias, layer-scale gamma, residual) fold only for int8 MMA products (`MaxNativeMmqEpilogueArgs`); the other launches run them on their own.
- QDQ attention-output codes from `fe` (#1715, docs/benchmarks/1715.md, CUDA and Vulkan): `FindAttentionCodeGroups` marks plain units that are
  exactly `Clip(Round(o / s))` (int8 bounds, one-element constant s) of an `Attention` output (through reshapes); `PlanAttentionQ8Output`
  (`GraphLowerer.AttentionQ8Out.cs`) gives `fe` (same forms as #1712's `O_SPLIT`) an `O_Q8` launch whose epilogue writes the codes as the int8
  GEMM's integer q8_1 rows (`ProducerQ8Copy` + `_integerQ8Copies`; scale as a `FloatArg`, bounds as `O_Q8_LO` / `O_Q8_HI`). The codes' unit runs
  only where the attention did not write them (`AttentionCodesServed`), `O_Q8` 2 skips the f32 rows where only the Div read them. The codes use
  `v · (1 / s)` plus div_ieee's correction step instead of a division (exhaustively equal to the group's codes on CUDA; the division cost `fe`
  2-4 us per DINOv2-L layer); its rounding must stay math_ext.slang's round_even (rintf on CUDA). `SHARPLIGHT_ATTN_Q8_OUT=0` off. With key ranges (#1741, docs/benchmarks/1741.md: few heads at batch 1, e.g. DINOv2-S at
  336 / 518 px) `fe` keeps writing partials and the `combine` launch writes the codes (`AttentionSplitStore.InCombine`, `O_Q8` in the combine
  entry: 4 values per thread, 8 lanes per 32-value block; fixed ranges without sinks only).
- Encoder key ranges (#1822, docs/benchmarks/1822.md): bidirectional `fe` on encoder tiles takes the range count of least estimated time
  (`GraphLowerer.EncoderKeyRanges`: per-tile cost, load of the busiest compute unit, partial rows, combine; constants fitted on the RTX 4090,
  CUDA, head size 64). Re-fit them with `SHARPLIGHT_ATTN_FE_RANGES=1..4` sweeps (fe + combine µs from `OnnxBench --profile`) when the kernel
  changes. On Vulkan, one range is 1.6-2.3x slower than on CUDA for DINOv2-S / -B and ViT-B/16 (not DINOv2-L fp32), see §1822.3 (#1916).
- ONNX decode attention (#71, benchmarks §212): the fused Attention takes additive masks with a head extent of 1; GenAI exports
  `Tile` the bias over heads, which `HeadInvariantSource` (Core `AttentionFusion`) looks through. Split-K matvecs
  (`matvec_sk`, `matvec_sk_multi` members) iterate over `load_step` / `step_x` steps (Q4_0 on CUDA C++: half blocks of 16 weights, `MV_Q4_HALF`;
  SPIR-V / Metal keep 8-weight groups, since the half-block step is 30-45 % slower on NVIDIA's Vulkan driver, §212.5); a new member
  loop or variant must use the same step, or rows stop being bit-identical across MV_COLS / members.
  #437 (§231, patches in `bench/results/s231/`): on the RTX PRO 4500 these Q4_0 matvecs already run as fast as the same kernel standalone
  (`q4_matvec.cu`); wave-sized persistent grids, multi-wave dependent launches with an L2 prefetch, a Q4_0 repack (aligned 8 / 16-byte code
  loads) and the rotary key written into the present slice were all measured no faster. Don't redo them without a new idea.
  An L2 prefetch of o_proj's weights during the attention chain (#545, §261, `bench/results/s261/prefetch_chain.cu`) gains only from a
  side launch nothing joins until later. Built in #568 (§299): `GraphLowerer.WeightPrefetch.cs` emits `weight_prefetch.cu` (2 blocks of bulk
  L2 prefetches, 2 MiB) for a ≥ 2 MiB weight whose matmul reads an attention's output, as a `KernelLaunch.Detached` launch with
  `StartsAfter` = every launch writing the query (alternatives per row count; back past an elementwise rotary batch to the q / k / v matvec),
  rows ≤ 4, CUDA C++ targets with `tensor_copies`. Only `CudaSegment.LaunchWithEdges` runs detached launches (the lanes' own detached stream,
  joined at the step end); every other path skips them, and nothing may conflict with or depend on one. GPU step -0.3 to -1.1 % on
  phi-3.5 / Qwen3-8B / Mistral-7B / gemma-3-4b, outputs bit-identical; `SHARPLIGHT_CUDA_WEIGHT_PREFETCH=0` off (`=n` KiB, `_BLOCKS=n`).
  Arena placement (#589, §271): `ActivationAllocator` keeps scratch (`Temp`) and values off bytes freed in the last 2 dependency levels where
  other free memory fits (scratch also in the free top below the high water), so a new writer does not wait for an unrelated launch's last read
  (WAR) and split its hazard batch; a placement change elsewhere (#574) can shift every later one. `SHARPLIGHT_ARENA_FRESH_LEVELS=0` = plain first
  fit, `SHARPLIGHT_ARENA_FRESH_VALUES=0` = scratch only (values in the free top grew arenas up to 58 %). Placement never changes outputs.
  Bytes whose producer and readers are all ancestors of the unit being lowered are not fresh (#595, §272: skipping them only cost L2 locality,
  also with concurrent launches off); pass the freed bytes' owner to `ActivationAllocator.Free` (a root value or the unit index), or they count as fresh.
  `SHARPLIGHT_ARENA_FRESH_ANCESTORS=0` = §271's rule. Refinements (direct inputs only, §271 first; #597 §275) only move the YOLO heads' greedy
  batch pairing: ±1-2 % per model with no rule better everywhere. Don't tune the arena for one model's batches.
  CUDA graph edges (#603, §278): a captured step graph orders each launch after the launches it conflicts with only
  (`HazardTracker.Dependencies`, transitively reduced; `CudaSegment.LaunchWithEdges` puts chains on the stream + 3 lanes, cross-lane waits via
  `CudaConcurrentLanes.Edge` events, library GEMMs chained for their shared workspace), not after the whole previous barrier batch; the barrier
  batches stay for Vulkan / Metal and the issue order. A batch-cost model (Σ of each batch's slowest launch, per-launch times from back-to-back
  repeats) showed the greedy filling within ~0.2-2 % of the best batch schedule; the joins themselves cost 3-5 % on YOLO heads.
  `SHARPLIGHT_CUDA_GRAPH_EDGES=0` = barrier batches. Placement still moves the critical path through write-after-read edges: under edges the rules differ by up to 4.6 % per model (Faster R-CNN
  §271's rule -4.6 %, resnet101-duc +1.8 %) with no winner across the survey (#605 §279: geomean -0.3 / -0.4 %). So CUDA measures (#608, §281):
  `LoweringOptions.PlacementAlternatives` lowers a segment again under each other `ArenaPlacementRule` whose probe (`ActivationAllocator.Probes`)
  chose another place, `PlacementAlternatives.Map` keeps those differing only in arena offsets (rebound to the first lowering's buffers,
  `KernelProgram.PlacementAlternatives`), and `CudaSegment`'s `PlacementTrial` runs them in turn as graphs and keeps the fastest (≥ 0.5 % better
  than §272's rule, only for recordings whose graph has replayed; geomean -1.1 %, Faster R-CNN -5.7 %). A static duration estimate (bytes / FLOPs) mispicked Faster R-CNN (NMS durations), so
  don't replace the measurement with one without a better estimate. `SHARPLIGHT_ARENA_ALTERNATIVES=0` off, `SHARPLIGHT_ARENA_RULE=levels|direct`.
  Launch batches (#476, §253, `GraphLowerer.LaunchBatch.cs`): the generated one-thread-per-element kernels (`EmitGen`, `EmitElementwiseKernel`)
  of one dependency level (≤ 2^20 threads each) run as one launch, held back until the level ends or a launch touching their memory is
  emitted (`Emit` flushes on overlap), pointers shared per buffer + element offset. A new generated kernel stays batchable only if its body
  indexes its pointers as `p.inN[...]` / `p.outN[...]` and does not use `dtid` / barriers / subgroup ops; `SHARPLIGHT_NO_LAUNCH_BATCH=1` off.
  MultiHeadAttention's rotary key is now computed in its present-key slice (`TryPlanPermutedSlice`, #437's patch), so a decode step's rotary q /
  k and present K / V copies are one launch (phi-3.5 q4f16 GPU time -1.9 % CUDA, -1.2 % NVIDIA Vulkan (§253.4), bit-identical).
- ORT CoreML EP as a reference on the Mac (#1493, `bench/s1491/ort_cell.py ... coreml`, benchmarks/1493.md): it compiles static shapes only,
  and HF exports name *every* input dimension (`batch_size`, `num_channels`, `height`, `width`). Fixing only the batch leaves every later shape
  dynamic and the EP takes 6 of 615 ViT-B nodes (the rest runs on the CPU EP); fix all of them with `add_free_dimension_override_by_name`.
  Session creation includes CoreML's compile (1-2 min ViT-B, 5-13 min DINOv2-L, no cache) and the result moves between compiles: the same
  fp16 file ran 362 or 210 img/s at batch 8 (GPU vs Neural Engine placement), so compare its best pass. `--coreml-units CPUAndGPU`
  measures without the Neural Engine.
- Position against TensorRT / ONNX Runtime (#2439, benchmarks/2439.md): the one-page summary of #1491 and §98 / §99.5, plus the gap fixes
  merged since. The same-GPU re-run on main of 2026-12-12 is benchmarks/2440.md (#2440). TensorRT harnesses:
  - `bench/s1491/trt_cell.py`: native TensorRT 10.16; 11.x builds strongly typed networks only.
  - `bench/onnx/parity_bench.py`: engines `ort-trt` and `ort-trt-fp16` (`trt_fp16_enable`, one engine cache per batch size; ORT's TensorRT
    EP creates only the last cache folder level and silently falls back to the CUDA EP otherwise) and `sl-cuda-rp`; `BENCH_GPU_GATE=1`
    is the per-cell quiet gate.
  - `bench/s2440/run.sh`: the driver for both.
