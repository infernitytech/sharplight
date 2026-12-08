# Quantization formats

Agent notes moved from CLAUDE.md (#1065). Codebook formats (AQLM), HF quantized formats decoded at import (HIGGS, VPTQ, EXL2/3, FP-Quant, SpQR, Marlin, AWQ), re-quantizing packages.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- AQLM stays codebook-quantized (#186, benchmarks §243): `WeightInfo.Codebook` (codes / codebooks / scales) next to the dense fallback bytes;
  `GraphBuilder.MatMul` emits `CodebookMatMul` for such weights (CPU `CodebookMatMulOp`, GPU `codebook.slang`: one kernel per tile of 1-8 rows, no branch per row, rows byte-equal to single-row products, #518 §243.4; from 9 rows `codebook_decode` writes the dense f16 weight into arena scratch for the dense GEMMs (`MatMulPlan.GemmOnly`), CPU from 24 rows panels through `MatMulOp`'s `WeightRowDecoder`, #519 §243.5; the panels take the dense path's fused forms, #635 §382: codebook products of one x form `MultiGemmGroup`s (q / k / v; a member's panel lives until the group's GEMM, `MultiGemmGroup.Panels`), gate / up pairs `LowerDualCodebookMatMul`, `PrefillCopyCode` counts them as f16 readers, and on CUDA `PlanCodebookPanelSlots` puts consecutive uses' panels in two alternating slots; 5-8-row panels do not pay; on CUDA batches of 65-128 rows (one 128-row token tile, `CodebookTileMaxRows`) decode 1x16 codes in `gemm_f16_native.cu`'s weight tile loads instead (`H_CB`, `CodebookTileSource`, #1321 benchmarks/1321.md: every launch reading a panel at those rows must take the codes, `CodebookTileOf` / `RequirePanel`; above, each token tile would re-gather the 1 MiB codebook from L2, which bounds the GEMM — the panel decode is gather-bound too, not store-bound). Never round through `f16tof32(f32tof16(v))` in a kernel: RADV drops it, use `cb_round`). Views that change the shape,
  row slices, stacks and concatenations drop the form (dense products); a new `new WeightInfo { ... }` copy of an importer weight must carry
  `Codebook` like `InputOrder`. The dense bytes come from `CodebookWeight.ToDense` (`CodebookWeightSource`); packages store such weights only as the
  codebook form (`WCBK` section, #521), so use `ModelDefinition.WeightBytes` / `PackageInfo.ParameterCount` instead of summing `Weights`. The load picks the dense form per placement (#630, §243.6, `CodebookDensification` in `CompiledModel.Compile`): `CodebookMatMul` → `MatMul` on the dense weight when every accelerator is an integrated GPU and the dense weights + states fit 80 % of its budget (the codes → dense link is recorded by `CodebookWeight.ToDense`, the WCBK reader and `GraphBuilder.MatMul`, so packaged graphs find it too). `SHARPLIGHT_AQLM_DENSE=1` = dense everywhere (the HF importer then drops the form), `=0` = codebook form everywhere. CPU (#520, §245): `CodebookKernels` decodes in registers up to 4 rows (row by row: verification steps must equal single rows), scratch above; f16 vectors load as value x 2^-112 and the activations carry 2^112. With more than two L3s (EPYC, #530, §245.1) decode products first read the codebooks once per L3 (64 KiB slices per cache counter) and split rows per cache; `SHARPLIGHT_CPU_CODEBOOK_WARM=1|0` forces it. Tests: `AqlmCodebookTests` (Families; synthetic checkpoints from
  `tools/mk-tiny-aqlm.py`, 68a2a82ba96a venv `~/venvs/aqlm`).

- Quantized HF formats decoded at import (AQLM, HIGGS, VPTQ, EXL2, EXL3, FP-Quant, SpQR) are checked bit for bit against `tools/*-reference-dense.py`
  (written to `<model>/sharplight-reference/dense.safetensors`) and end to end by `DequantizedCheckpointParityTests` (perplexity within 3 % of
  `tools/dequantized-parity.py <mode>-dense`; runs on CUDA with `SHARPLIGHT_TEST_PROVIDER=cuda`). SpQR (#23): spqr_quant JIT-builds its CUDA
  extension on import (needs `nvcc` and the venv's `ninja` on PATH); synthetic checkpoints: artifact `models/spqr-synth-issue-23.tar.gz` (into `~/models/hf/quant/`).
  EXL3 (#183): exllamav3 builds from source on fedora-ws in `~/venvs/exl3` (torch 2.11 cu130, `CUDA_HOME` = the 13.3 toolkit in `~/.infernity/vendor/toolchain/cuda-13.3.1`, `CC/CXX=gcc-15/g++-15`, `CPATH` = the venv's `nvidia/cu13/include` for cusparse, `-Wno-template-body`); its checkpoints and cuts: artifacts `models/exl3-checkpoints-issue-183.tar.gz` and (modules padded to 128, #412) `models/exl3-padded-cuts-issue-412.tar.gz` (into `~/models/hf/quant/`).
  exllamav3 renames modules (#419): fused expert banks become per-expert `experts.{e}.{gate,up,down}_proj` (gpt-oss with a bias each: `HfMoeFamilyMapping` stacks
  per-expert biases into `mlp.experts.{kind}.bias`), wide MLPs `X.slice.i` (joined in `HfExl3Weights`, widths `HfExl3Padding.TrimSlices`); the Gemma 4 cut: artifact `models/exl3-expert-cuts-issue-419.tar.gz`.
  #763: DeepSeek-V4 `attn.wo_a.slice.g` (older files `wo_a.g`) join by rows; quantized token embeddings (`X.trellis` + `X.signs`) and n-gram tables
  (`X[.shard_i].trellis` + `head_bias` / `head_offsets`, exllamav3's own shard count) decode in `HfExl3Tables` (exllamav3 `ngram_codec.py`, bit-exact,
  references `tools/exl3-reference-tables.py <exllamav3 checkout> <dir>`, torch CPU); Hy4's Engram tensors come joined (`key_proj`, `norm_key` [S, H], ...).
  The n-gram tables are in `ngram_embedding.safetensors`, outside the index: `truncate-hf-remote.py --extra-file ngram_embedding.safetensors`. turboderp's
  `sc_*` branches bundle Inkling 2's DSpark drafter (vLLM's `mtp.safetensors` form, config `mtp_config`: top-level `fuse_weight`, `mask_embed`, `norm.weight`,
  `markov_head.*` rnn_hidden head, `layers.N.*` with `k_proj_ctx` / `v_proj_ctx`; exllamav3 `inkling2_loop_mtp.py`); `Inkling2HfMapping` skips it for
  the target, Hy4's `model.dfly_layers.*` were skipped already. Whole-checkpoint reference (#823): `tools/dequantized-parity.py exl3-native <dir>` runs exllamav3's own forward (built
  from source on 9031898e6dc8 in a uv venv with torch 2.14 cu130, `CUDA_HOME=/usr/local/cuda-13.2`, `TORCH_CUDA_ARCH_LIST=12.0`, `uv pip install --no-build-isolation .`, ~12 min). Cuts: artifact `models/exl3-table-cuts-issue-763.tar.gz`; the Inkling 2 cut with
  the drafter kept: `models/exl3-inkling2-sc-drafter-cut-issue-1136.tar.gz` (the #822 cut plus the #763 `sharplight-reference` tables; it
  replaces the same-named folder of the #763 artifact, which has no drafter — the `Inkling2*` tests skip on that one, #1136).
  #918: the drafter opens as `<target dir>/mtp.safetensors` (also when the file does not exist and the drafter is bundled in the shards) and maps
  to canonical `dflash` in `Inkling2DsparkHfMapping` as llama.cpp's `convert_hf_to_gguf.py --dspark` does: softmax'd `fuse_weight` rows as
  `layers.N.context.mix` / `markov.context_mix`, `mask_embed` tiled to block-1 rows, w1 cut to `unpadded_vocab_size`, `hidden_out` folded into the
  target's unembed as `markov.w2` (+ bias; ~2 s at Inkling-2-Mini size), target `embed_norm` as `embedding_norm`, `target_layers` = layer-visit ids.
  Tiny case: `mk_tiny_inkling2.py ~/models/hf 3 wide` (hidden 192: llama.cpp's DSpark graph asserts `2 + 2*64 <= n_embd`), then
  `mk_tiny_inkling2_dspark.py` (mtp + bundled folders, llama.cpp's GGUF) and `inkling2_dspark_reference.py <llama.cpp b12774 bin>` (llama-server -v
  proposals); artifact `models/tiny-inkling2-dspark-issue-918.tar.gz` (into `~/models`). The wide target damps by sqrt(64/HIDDEN) and uses seed 3:
  undamped / other seeds it is chaotic and transformers, llama.cpp and the engine diverge.
  `tiny-random-inkling2-small` has a 3.3e-5 greedy tie (5-token prompt of `InklingFamilyServingTests`, step 1: 470 / 953) that NEON flips between
  batched and single runs (#984): that test stops comparing a sequence at a flip to the runner-up below 5e-3, like the GPU near-tie checks.

- Marlin / AWQ exllama references (#184): `mk_tiny_quantized_formats3.py` / `hf_quant_reference_marlin.py` / `hf_quant_reference_exllama.py`
  need vLLM's CUDA ops; act-order Marlin only exists up to vLLM 0.11 (0.34 dropped `desc_act`). 68a2a82ba96a has `~/venvs/vllm-actorder`
  (vllm 0.11.0 + autoawq 0.2.9 `--no-deps`, works on sm_120) and `~/venvs/vllm` (0.34). The tiny checkpoints with references: artifact
  `models/tiny-marlin-exllama-issue-184.tar.gz` (into `~/models/hf/quant/`). `QuantizedImportTests` / `QuantizedFormatsImportTests` run their GPU
  cases on `SHARPLIGHT_TEST_PROVIDER` (tests/Shared/TestGpu.cs), so `=cuda` checks them where Vulkan is unavailable.

- Re-quantizing packages (#44, #245): `sharplight-convert quantize <slm> -t q4_k` (`PackageTools.Quantize`, rows by `CpuWeightRequantizer`) is
  byte-identical to `llama-quantize --pure --allow-requantize`; `-t Q4_K_M` (mix names, `--mix` for names that are also types such as
  q6_k / q2_k / iq4_xs) applies `llama_tensor_get_type`'s rules (`QuantizationMix` / `QuantizationMixRules` on canonical names) and
  `--imatrix` (llama-imatrix GGUF or `.dat`, `ImportanceMatrixFile`) ggml's importance-weighted encoders. Checked byte for byte against
  llama.cpp HEAD's llama-quantize on Qwen3-0.6B Q8_0 (Q2_K..Q6_K mixes, IQ4_XS, imatrix Q4_K_M / Q3_K_M / Q4_0 / Q2_K / IQ4_XS; #308: the IQ1 / IQ2 / IQ3
  mixes with imatrix, type plans of all mixes, the 70B rule on an 80-layer Llama-3-70B-shaped checkpoint; #320: per-architecture rules and
  `tensor_allows_quantization` exclusions (`QuantizationExclusions`) keyed on `general.source_architecture`, plans of all mixes on the tiny
  GLM-5-Next models and Raon-1-mini-preview Q4_K_M; #339: NextN blocks `mtp.layers.N` are llama.cpp's `blk.<trunk + N>` (`LlamaLayer`,
  `Layers` = trunk + MTP = `n_layer_all`), checked on tiny glm4moe GGUFs from `tools/parity/make_glm4moe_nextn_gguf.py`; compare with `tools/parity/quantize_plan_compare.py <llama-quantize --dry-run log> <--dry-run --list log>`; #340: f32 rows that fit no block nor fallback become f16 as in llama.cpp, bf16 stays bf16; #346: the sparse indexer's key projection (GGUF `indexer.attn_k`) is attention k as in llama.cpp's substring match;
  compare the mixes whose names are also types with `-t q2_k --mix` — plain `-t q2_k` is `--pure`). The grid formats (iq1_s .. iq3_s) are
  encoded by `Quant.QuantizeRow` only (`IsGridFormat`; iq2_xxs / iq2_xs / iq1_s need importance, `RequiresImportance`), tested by `GgmlQuantizeIqTests`
  (`make_quantize_reference.c --iq`); iq1's tie order follows glibc ≥ 2.39's stable qsort. `Quant.Quantize`
  holds the ggml encoders (reference + `_impl` with importance; `Quant.QuantizeRow` is llama-quantize's call: iq4_nl without weights
  searches scales, unlike `quantize_row_iq4_nl_ref`), checked by `GgmlQuantizeTests` / `GgmlQuantizeExtTests` (fixtures from
  `tests/Sharplight.Cpu.Tests/Fixtures/make_quantize_reference.c [--ext]`, built against ~/scratch/llama.cpp's ggml-quants.c).
  `PplBench --provider cpu` measures perplexity without a GPU. CUDA and Vulkan prompt steps agree with it on every target type (#246 / #452, benchmarks §220 / §255; int-dot decode steps move it by up to 0.44 %); to
  compare quantized packages across providers, run the CPU with `SHARPLIGHT_CPU_INT_DOT_EXCLUDE=. SHARPLIGHT_CPU_INT_GEMM=0`, because its
  default 8-bit activations move small models' perplexity by up to 0.5 %.
  `sharplight-convert imatrix <slm> -f text.txt` (#319, `ImportanceCalibration`) is llama-imatrix on the engine: `DeviceOptions.MatMulInputStatistics`
  on a CPU device makes the lowering add a `MatMulInputStatsOp` before every MatMul / MatMulId (f32 sums in llama-imatrix's order; nothing
  is added without it), `ImportanceMatrixFile.Save` / `ToGgufName` write llama.cpp's GGUF imatrix; `quantize --calibrate text.txt` runs it in
  process. On Qwen3-0.6B Q8_0 (40 chunks of `~/scratch/i245/calib.txt`) the counts equal llama-imatrix's, layer 0's first products match to
  6e-7 and deeper ones drift (median 5e-4) with the two engines' 8-bit activation rounding; llama-quantize reads the file and gives the same
  IQ2_M bytes as `quantize --imatrix` with it.
  GPUs (#338): `imatrix` / `quantize --calibrate` take `--device cuda:0|vulkan:0`; the shared lowering (`GraphLowerer.InputStatistics.cs`,
  `input_stats.slang`: one thread per column, rows in order, so only the activations differ) adds a launch before every collected product
  into per-weight `BufferKind.State` buffers (`KernelProgram.InputStatistics`, no `StateDefinition`, untouched by state resets), which
  `MatMulInputStatistics.Flush()` (also segment dispose) downloads, adds and zeroes — call it before reading `Entries`. With collection on,
  `ReadersUseCopy` is false and the MoE sorted f16 store is off, so producers keep writing the f32 rows the stats read. Metal collects too (#569; sums read in place from shared storage).
  Device buffers cost 8 E K + 4 E bytes per weight (large for big MoE banks; the placement does not count them). Checked on CUDA
  (RTX PRO 4500, Qwen3-0.6B Q8_0 and granite-4.0-h-tiny Q8_0, 8 chunks): counts equal the CPU's and llama-imatrix's (MoE: routing near-ties
  move ~0.3 % of expert items, as CPU vs llama-imatrix), with f32 GEMMs on both engines values agree to a median 2e-5, by default ~2e-3
  (the providers' activation rounding); IQ2_M from the GPU file differs from the CPU file's in 0.34 % of bytes, as CPU int-dot vs f32 does.
  Vulkan (#400, RTX PRO 6000, same two packages): the same result (Qwen3: counts equal, median 2e-3; granite: 0.34 % of expert items moved,
  totals equal, plain tensors median 2e-3, per-expert means 3e-2 with the moved items;
  f32 paths on both engines: Qwen3 1.7e-5, granite 1.4e-4 with 0.013 % moved; the tests also pass on RADV).
  Recurrent / hybrid names (#401): `GgufLayerNames` inverts the recurrent mappings' per-layer tables by
  `general.source_architecture` (`ssm_in` / `ssm_out`, LFM2 `shortconv.*`, RWKV `time_mix_*`, delta-net `ssm_*` / `attn_qkv`; `linear_attention.out`
  is `ssm_out` in Qwen3.5 / GigaChat4, `attn_output` in Kimi-Linear-style hybrids); `quantize --imatrix` maps entries through the package's own weight
  names (`ToCanonical(values, weightNames, arch, …)`). On granite-4.0-h-tiny Q8_0 the 368 entry names equal llama-imatrix b11177's.
  Fused tensors (#408): the GGUF importer records the per-layer tensors it split in `general.source_fused_tensors`
  (`CanonicalKeys.SourceFusedTensors`, `GgufFusedTensor`; per file, since Qwen3.5 files come fused and unfused), `Save` merges parts with equal
  statistics into the fused entry, `ToCanonical` gives it to each part without one of its own. Packages without the record: only the always
  fused qwen3next `ssm_ba` and plamo2 `attn_qkv` / `ffn_up` are merged. Names equal llama-imatrix's on tiny Qwen3-Next, PLaMo-2, Qwen3.5-0.8B (both forms).
  Non-recurrent mappings with tables of their own (#409) are in `GgufLayerNames.SpecificTables` too: decoder families' `LayerOverrides` (Grok's dense
  `ffn_*` = `mlp.shared.*`), Gemma 3n / 4 extras, the latent decoder's per-arch tables (`ArchitectureLayerTensors`), Zaya1, Inkling / Inkling 2, DeepSeek4;
  a new mapping with its own per-layer table belongs there and in `GgufLayerNamesTests.Architectures`.
  The pre-mainline `zaya` fork renumbers blocks (#413, `GgufLayerNames.BlockGgufNames` / `BlockCanonicalName` → `ZayaGgufMapping`): layer i's
  attention is `blk.2i`, its MoE `blk.2i+1`; `attention.v` is written under both `cca_val_proj1` / `cca_val_proj2` (same input), both read back into it.
- Output heads of quantized HF checkpoints (#1314, benchmarks §401): `HfQuantizedHead` re-encodes a 16 / 32-bit `lm_head.weight` (or the tied
  `token_embedding.weight`) as Q8_0 (llama.cpp's reference quantizer, row by row while read) when another matrix weight of the checkpoint is
  block-quantized; `HuggingFaceImportOptions.QuantizeOutputHead` (default true, human decision on #1314) / `SHARPLIGHT_HF_QUANTIZED_HEAD=0|1`.
  Tests comparing a quantized tiny checkpoint's logits against a bf16-head reference must expect Q8_0-level head error or turn it off.
- Symmetric integer weights (#1314): the HF integer importers mark Q4Z / Q8Z weights whose zero points are all 2^(bits-1) (compressed-tensors
  without `weight_zero_point`, GPTQ `sym`, Marlin) with `WeightInfo.SymmetricZero` (internal; kept by views, joins of parts that all have it,
  not stored in packages). Metal's lowering reads such Q4Z_G32 / Q8Z_G32 weights as Q4_0 / Q8_0 (`LoweringOptions.SymmetricZeroBlocks`,
  `SymmetricBlockSource`, `SHARPLIGHT_MTL_SYMMETRIC_BLOCKS=0` off); CUDA keeps Q4Z_G32 for its native MMQ GEMMs (#1330, no Q4_0 there).

- MLX 8-bit / 6-bit weights (#2279, benchmarks/2279.md): `q8_1_g64` ({ f16 d; f16 m; u8 q[64] }, 68 bytes) keeps mlx-lm's affine 6 to 8-bit
  groups (a multiple of 64 values) at one byte per code, 8.5 bits per weight; before, they decoded to BF16 (twice an 8-bit file, and the
  Metal decode step, which follows the weight bytes, ran at 0.57-0.74x of mlx-lm). `SHARPLIGHT_MLX_Q8=0` decodes to BF16 for A/B runs.
  mlx-lm writes scales and biases in the weights' dtype: BF16 ones that f16 cannot hold (scales under 6.1e-5 lose bits as f16 subnormals;
  5 weights of Qwen3-4B-8bit, 7 of Qwen3-8B-8bit = 0.9 GB of codes) take `q8_1b_g64`, the same block with a bf16 scale and offset, instead of
  falling back to BF16 for the whole weight. The 2 to 5-bit types have only the f16 form (their scales are ~17x larger at 4 bits): such a
  weight (group a multiple of 64) takes `q8_1b_g64` too, codes widened to bytes, 8.5 bits per weight instead of 16 (#2408,
  benchmarks/2408.md). A 4.5-bit bf16 sibling of `q4_1_g64` was not worth its kernels: of 8 mlx-community 4 / 3-bit files (Qwen3 0.6B-14B,
  Gemma 4 E2B / E4B) only Qwen3-14B-4bit has one such weight (`embed_tokens`, 61 of 12.2M scales, the smallest 2.4e-6).
  Tiny checkpoints with such scales: `tiny-llama-mlx-{4,8}bit-g64-small-scales` (mk_tiny_quantized.py `small_rows`: four rows of
  `layers.0.mlp.down_proj` scaled by 1e-4; artifact `models/tiny-llama-mlx-small-scales-issue-2408.tar.gz`, extract into `~/models/hf`),
  checked bit for bit in `QuantizedImportTests.SmallBf16ScalesDequantizeLikeTheLibrary*`.
  Generic kernels only (`load8_q8_1_g64`, quant_group.slang): on the M6 the single-row matvec is at the DRAM rate with them (~139 GB/s;
  a step of 16 codes per thread behind one scale load measured the same and was not kept).
- MLX 6-bit weights packed (#2409): `q6_1_g64` ({ f16 d; f16 m; u8 ql[32]; u8 qh[16] }, 52 bytes, 6.5 bits per weight as in the file)
  holds code j's low four bits in nibble j / 32 of ql[j % 32] and its high two in
  bits 2 * (j / 16) of qh[j % 16], so `load8` reads 8 aligned bytes of each; 6-bit weights with f16-exact scales and groups of a multiple
  of 64 take it instead of `q8_1_g64` (24 % fewer bytes); `SHARPLIGHT_MLX_Q6=0` reads them as `q8_1_g64` for A/B runs, BF16-only scales
  still go to `q8_1b_g64`. CPU: 1.25-1.3x decode per step against `q8_1_g64` (benchmarks/2409.md).
  Metal (M6, #2412, benchmarks/2412.md, bench/s2412): kept. Qwen3-4B / 8B-6bit decode 1.28x of the `q8_1_g64` read at depth 0
  (1.17-1.26x at 4K / 16K), both readings at the DRAM rate with the generic `load8` (no specialised matvec step needed), prefill 0.97x
  at 512 tokens and level beyond, same perplexity and text; against mlx-lm on the file 1.07-1.09x decode (as `q8_1_g64` 0.84-0.92x).
- CPU integer dot of the MLX group-64 forms (#2409): `IntDot.Decode` has `q8_1_g64` / `q8_1b_g64` (codes 0..255 as they are, like Q8_0's
  shifted ones, `HasSmallCodes` false) and `q6_1_g64` (codes below 64). Pitfall: `IntGemm.LayoutOf` took every format whose codes reach
  128 as symmetric around 128 (Q8_0, IQ4_NL / IQ4_XS), which on `sdot` (and its x86 emulation) drops the offsets; formats with a free
  offset per block are excluded through `IntDot.HasFreeOffset` (`IntGemmTests.MlxGroupFormatsMatchRowDots` fails without it under
  `SHARPLIGHT_CPU_ISA=v128 SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT=1`). No fused Arm64 dot for them yet (Decode + Dot).
- MLX group-64 weights (#2278, benchmarks/2278.md): `q4_1_g64` ({ f16 d; f16 m; u8 qs[32] }, two `q4_1` code runs per block) keeps mlx-lm's
  affine 2 to 4-bit groups of 64 at the file's 4.5 bits per weight; `SHARPLIGHT_MLX_G64=0` reads them as `q4_1` for A/B runs. A block type
  that only needs the generic kernels is four places: `DataType` + `BlockDecoder` (Core), `Quant` (+ `IntDot.Decode` for the integer-dot
  path) on the CPU, `FMT_*` + `load8` in common.slang, and the id in `GraphLowerer.s_weightFormats`; tests: `GroupedDequantTests`,
  `QuantFormatTests` (+ `Rnd.WeightBytes`). The CPU has no fused dot for it yet (#2353); the other importers' group-64 offset forms still
  write `q4_1` (#2354).

## Block facts through importer transforms (#2442)

`WeightInfo.IntegerZero` / `SymmetricZero` / `UnitBlockScales` are not stored in packages: the importer's weight carries them to the
lowering (compact Q4Z_G32C blocks, the int8 GEMM's `MQN_ZINT`, Metal's Q4_0 form). A mapping that builds `new WeightInfo { ... }` from
a quantized weight silently drops them, and the matrix runs in the slower generic form with no error (Qwen3.5 / 3.8's GDN out
projection did). Derive through `WeightInfo`'s own helpers instead: `As`, `RowSlice`, `GatherRows`, `ConcatRows`, `Stack`,
`WithSource(name, source)` (same type and shape, whole blocks moved, e.g. a column-group permutation) and `WithInputOrder(name, order)`.
