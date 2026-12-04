# Changelog

Release notes per version are in [docs/release-notes](docs/release-notes). Prereleases (`-alpha`) are built from `main` and
have no curated notes; their changes are the commit log.
Breaking changes per version (old → new, renamed packages, changed defaults) are in [docs/migration.md](docs/migration.md).

## 0.6 (in development)

The first published version since 0.3.3: 0.4 and 0.5 were cut but never published, and 0.6 includes all of their changes (sections
"0.5" and "0.4" below). Every break since 0.3.3, old → new: [docs/migration.md](docs/migration.md) ("0.3 → 0.4", "0.4 → 0.5" and
"0.5 → 0.6", in that order).

Qwen2.5-Omni speaks (#1029, docs/model-support.md section 45.5): the thinker's answers in the release's own voice (talker → streamed token2wav, voices Chelsie and
  Ethan) on `/v1/chat/completions` with `modalities: ["text", "audio"]` (hosting pairs the release folder's `talker` and `spk_dict.pt`), and the thinker as a
  turn-based `ISpeechConversation`. New: `SpeechConversationOptions.Voice`; the engine's hidden-state sink can take the prompt's rows; token2wav decodes in
  streamed chunks (`Qwen25OmniToken2Wav.DecodeStreamingAsync`).
**Until the 0.6 release, new entries are in [changelog.d/](changelog.d/)**, one file per issue (#1359); the release procedure
merges them in here (`python3 tools/changelog/assemble.py changelog --write --delete`). Don't add entries to this section.

<!-- changelog.d: begin (tools/changelog/assemble.py changelog --write) -->
<!-- changelog.d: end -->

Strict f32 matmuls on Metal 4 tensor operations (#1318, benchmarks §404): on Apple GPUs with Metal 4 tensor operations (M5 / M6), matmuls
  with f32 weights under the default strict precision run the split-f16 form (hi / lo f16 parts, three `matmul2d` products per K step)
  instead of the f32 SIMT GEMM: as accurate (error against f64 at or below the SIMT GEMM's), 1.4-2x faster from 128 rows. Gemma 4 E4B's
  per-layer-embedding projections take 34.5 instead of 45.5 ms of a 2,048-row prefill pass. `SHARPLIGHT_GEMM_SPLIT_TM=0` keeps the SIMT GEMM.

Lossless block-scaled FP8 for per-channel checkpoints (#1339, benchmarks §403): the block-scaled FP8 GEMM (`gemm_fp8_tma.cu`,
  `F8N_BLOCK_SCALED`) no longer requantizes weight rows whose 128-value blocks share one scale (per-channel / per-tensor FP8, e.g. the FP8
  layers of unsloth/Qwen3.8-27B-NVFP4) to power-of-two scales: they keep their codes, the MMA applies the scale's exponent and the epilogue
  its mantissa. Qwen3.8-27B-NVFP4 wikitext-2 PPL 6.3432 → 6.2849 on the RTX 5090 (+0.82 % → −0.10 % against `SHARPLIGHT_FP8_BLOCK_SCALED=0`),
  prefill unchanged; 128 x 128 block checkpoints (Qwen3-8B-FP8) are bit-identical.

Group-128 int4 weights (GPTQ / AWQ g128, `q4z_g128`) on the raw ring of CUDA's int8 MMA GEMM (#1345, docs/benchmarks/1345.md): their prompt
  matmuls are 7-18 % faster at 2,048 rows on the RTX 4090, level with group 32 and Q4_K, with bit-identical output.
  `SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RAW=0` keeps the staged form.

Int4 group-scale weights on CUDA's int8 MMA GEMM (#1330, benchmarks §399): GPTQ / AWQ / compressed-tensors int4 weights (`q4z_g32` /
  `q4z_g128`, e.g. W4A16 checkpoints) run their prompt matmuls on `gemm_mmq_native` (group 32 on its raw ring) instead of the f16 GEMM
  over decoded weights, with the zero point as the minimum term. Qwen3.8-27B AWQ-INT4 prefill on the RTX 5090 1.48-1.70x at 512-32K
  tokens (3,557 → 6,062 tok/s at 512), Gemma 4 E4B QAT W4A16 1.38-1.54x; decode unchanged. `mmq.slang` reads both formats too.
  `SHARPLIGHT_NATIVE_MMQ_FORMATS` lists without `q4z_g32` / `q4z_g128` restore the old path.

Quantized safetensors checkpoints decode faster (#1314, benchmarks §401): when a Hugging Face checkpoint's matrix weights are quantized
  (W4A16, FP8, NVFP4, GPTQ, AWQ, ...) and it keeps `lm_head` (or the tied embedding) in 16 bits, the importer now stores the head as Q8_0,
  as llama.cpp's converted GGUFs do (`HuggingFaceImportOptions.QuantizeOutputHead`, default true; `SHARPLIGHT_HF_QUANTIZED_HEAD=0` keeps it).
  On Metal, symmetric int4 / int8 weights (compressed-tensors without a zero point, GPTQ `sym`) run as Q4_0 / Q8_0 blocks, the same
  values in fewer bytes. Gemma 4 E4B decode on the M6: W4A16 35.2 → 44.7 tok/s (1.07x Q4_K_M), FP8-dynamic 25.4 → 28.4 (1.05x Q8_0);
  PPL unchanged.

Metal reads only 16-byte aligned weights in place (#1344): the zero-copy wrap of memory-mapped model files (#940) bound every weight at
  its file offset, and safetensors does not align tensors (a 2-byte bf16 scalar shifts every tensor behind it), so the kernels' vector loads
  read misaligned weights wrong without an error. unsloth/gemma-4-E4B-it-NVFP4 gave garbage on Metal (prompt top-1 " designed" 6.2 instead
  of " Paris" 28.0) and is now correct (" Paris" 28.06, CPU 28.04; decode 30.4 tok/s on the M6). Misaligned weights are copied instead;
  GGUF files (32-byte aligned) are unaffected.

Gemma 4 E2B / E4B take chat audio (#1337): the `gemma4a` conformer in their llama.cpp mmproj (unsloth/gemma-4-E4B-it-GGUF `mmproj-F16.gguf`)
  is now imported and runs as the model's audio tower (log-mel front end, 12 conformer blocks with chunked local attention and clamped linears,
  30-s segments), so `LlmModel.SupportsAudio` is true with the mmproj and chat audio parts work as with Gemma 4 unified. E4B's rows match libmtmd
  within 1.06e-3 relative rms on the CPU, and a transcription prompt gives libmtmd's greedy text.

Gemma 4 E2B / E4B mmproj files load (#1335): the llama.cpp converter's `gemma4v` towers of E2B / E4B clamp the input and output of every
  linear (`*.input_min` / `*.output_max` scalars, now applied by the vision tower), have no standardization tensors (now optional) and carry
  a `gemma4a` audio conformer, which the importer leaves out (images only; audio is #1337). E4B's tower matches libmtmd within 5.4e-3 relative rms.

SeedVR2 moved into Core (#1338): the package `Sharplight.Architectures.VideoEnhancement` is gone; its adapter, graph builders and
  `IVideoEnhancer` factory are built-in architectures of `Sharplight.Core` (namespace `Sharplight.Architectures`), registered by
  `AddSharplightArchitectures()`. `AddVideoEnhancementArchitectures()` and `SharplightOptions.VideoEnhancement` are removed
  ([migration.md](docs/migration.md)).

Studio keeps each device's own reserve too (#1334, follows #1333): *Settings > Residency > Keep free per device* is *Automatic (per device)*
  by default — fit estimates, the residency view, split weights and the model host keep each device's `DeviceInfo.PlacementReserveBytes`
  free (512 MiB on unified-memory Metal), else 1 GiB, instead of a flat 1024 MiB; the page shows the figure per device. Settings files
  that held the old default (1024) become automatic; other stored values stay.

NVFP4 decode on Apple M5 / M6 (#1311, benchmarks §396): the split-K matvec of NVFP4 weights (GGUF NVFP4 and the NVFP4 / NVFP4_GS
  safetensors) now has each lane decode one whole 16-value sub-block (one scale, two 32-bit code loads, codes through half bits) instead of
  8 weights byte by byte. Same weights and greedy output; Gemma 4 E4B NVFP4 GGUF decode on the M6 32.2 / 31.4 / 29.0 / 25.9 →
  45.1 / 43.6 / 37.7 / 34.6 tok/s at depths 512 / 4K / 16K / 32K (1.00-1.06x llama.cpp b12774), fused gate/up 327 → 199 µs per
  layer. Apple GPU family 10 default (`MatvecTuning.Fp4SubBlockSteps`), `SHARPLIGHT_MTL_MV_FP4_SUB=0` off.

IQ4 decode on Metal back to its speed before #1277 (#1299, benchmarks §390): #1277's packed IQ4 codebook (selects) made the f32 matvec of
  IQ4_XS / IQ4_NL weights 1.8x slower on Apple GPUs. Metal kernels now look the codebook up in a local array, one entry per call
  (`SL_TARGET_METAL`, new target macro), also in the int-dot matvec. Qwen3.8-27B UD-IQ3_XXS on the M6: decode 10.3-10.6 → 11.4-11.6 tok/s
  (83-86 GPU ms per step, as before #1277). Two-row steps keep IQ4_XS on the int-dot matvec (fused gate/up 998 → 705 µs). Elsewhere outside
  CUDA, the f32 values look up only the nibbles they use.

Hosting keeps each device's own reserve (#1333, follows #1297): `SharplightHostingOptions.ReserveBytes` and `ModelHostOptions.ReserveBytes`
  are nullable and unset by default; the host's fit plans, admission, `auto` placement and status then keep a device's
  `DeviceInfo.PlacementReserveBytes` free (512 MiB on unified-memory Metal) instead of a flat 1 GiB, so `PlanFit` agrees with what the load
  itself does on a 16 GB Mac. `ReserveFor(device)` gives the effective figure, `DeviceStatus.ReserveBytes` reports it per device.

Smaller device reserve on Apple GPUs (#1297, benchmarks §388): a load that sets no `DeviceReserveBytes` keeps 512 MiB free on Metal with
  unified memory instead of 1 GiB (new `DeviceInfo.PlacementReserveBytes`, `PlacementOptions.DefaultReserveFor` /
  `DefaultDeviceReserveBytes`). The working set the placement fills is already the system's headroom figure; Qwen3.8-27B UD-IQ3_XXS now
  loads with a 16K context on a 16 GB Mac (Metal holds 202 MiB beyond the plan at 512 rows per pass, 739 MiB at 2048, no out-of-memory).
  `sharplight --bench` prints each device's memory against the plan; PplBench steps at the decoder's rows per step when `--chunk` is larger.

Vulkan prompt attention over FP8 KV caches at head size 512 (#1325, benchmarks §387): the register-softmax flash kernel `fe` takes
  f8e4m3_b32 caches as it takes q8_0 (rows converted to its f16 tiles). Before, Gemma 4's global layers (head size 512) over an FP8 cache
  (checkpoints that declare an FP8 `kv_cache_scheme`, e.g. unsloth/gemma-4-E4B-it-NVFP4) ran the per-(head, query) kernel, so prefill
  fell with context: E4B NVFP4 on the RTX 4090 at 32K tokens 1,625 → 20,829 tok/s (f16 KV: 21,310). `SHARPLIGHT_ATTN_FE_Q8=0` restores the
  old kernels.

Gemma 4 KV-shared layers compute only the output rows (#1317, benchmarks §385): the last layers of Gemma 4 (E2B / E4B, and Gemma 3n) read the
  KV caches of earlier layers and write none, so the token decode graph runs them for the rows whose outputs are read (each run's rows from
  its first output row: one row per sequence in a prompt pass) instead of every row, as llama.cpp's `prune_shared` does. On every provider;
  Gemma 4 E4B prefill on the Apple M6 (Metal) 1.6-1.7x (Q4_K_M 1,703 → 2,759 tok/s at 512 tokens, 1,009 → 1,743 at 32K), now 1.2-1.4x of
  llama.cpp. Sessions and batch decoders fill the new inputs (`InputRole.PrunedRows` and its tables); runtimes that read the hidden states
  of every row compute every row. `SHARPLIGHT_PRUNE_ROWS=0` builds the graphs without pruning.
  The multimodal graph prunes the same layers (#1326), so models served with a projector (where serving runs every prompt on that graph)
  get the gain too: the pruned layers read the pruned rows' image lookahead (`InputRole.PrunedAttentionLookahead`), media mask and DeepStack blocks.

Vulkan device code on NVIDIA (#1324, docs/load-times.md): precompiled packages for NVIDIA GPUs store the driver pipeline cache instead of
  VK_KHR_pipeline_binary binaries. NVIDIA's binaries (driver 610) are compressed against a dictionary of the capturing machine's shader disk
  cache — a 2 MiB binary added to every pipeline, which made a Qwen3-0.6B package 397 MiB larger — and every other machine rejected them, so
  the package compiled from SPIR-V there. Now 5.9 MiB, and its pipelines load on a fresh machine in 0.15 s summed (SPIR-V: 16 s).
  Kernel binary sets store each binary's data once per set (entry format 2; format 1 sets are recompiled). Where the driver allows it,
  its internal pipeline cache is off while our own device code persists pipelines: warm GGUF loads create their pipelines 40x faster
  (7.4 s → 0.19 s summed).

AQLM prompts on the decoded panels, fused forms (#635, benchmarks §382): from 9 rows the codebook products' panels run the dense path's
  fused GEMMs — q / k / v as one multi-output GEMM, gate / up as one dual GEMM with SiLU · mul in its store, the RmsNorm writing the f16 copy
  they read — and on CUDA the panels alternate between two slots so a panel's decode runs next to the previous GEMMs
  (`SHARPLIGHT_CODEBOOK_PANEL_SLOTS=0|1`). TinyLlama AQLM prompt 512 on an RTX 4090: CUDA 44.3k → 47.1k tok/s (0.86x the dense path),
  Vulkan 37.9k → 39.5k (0.81x); outputs equal the dense weights' products.

AQLM on integrated GPUs (#630, benchmarks §243.6): the load picks the dense (dequantized) form of AQLM products when every accelerator of
  the placement is an integrated GPU and the dense weights and states fit 80 % of its budget; discrete GPUs and the CPU keep the codebook
  form. On the Ryzen 9950X iGPU (RADV) the codebook kernels decode TinyLlama-1.1B AQLM 1x16 at 3.4 tok/s against 18.2 dense (§243.4).
  `SHARPLIGHT_AQLM_DENSE=1` now also takes the dense form for packages (WCBK) and for any placement; `=0` keeps the codebook form everywhere.

Vulkan aligned matvec loads on NVIDIA Ada (#626, benchmarks §380): `aligned_vector_loads` (§287's 16-byte-aligned integer-dot and
  matmul.slang matvec loads) now also on AD10x GPUs: RTX 4090 Q4_K_M decode steps of 1-8 rows 2-30 % faster, Q8_0 / FP8 level. The E4M3
  skinny GEMM's aligned loads, 0.4-1.8 % slower on Ada, moved behind the new feature `aligned_skinny_loads` (Blackwell only).

CUDA FP4 GEMM store (#1274, benchmarks §383): the f32 store of `gemm_fp4_native` writes through predicated stores instead of branching on
  each lane's row. ptxas moved the last `mma.sync` into such a branch, so the grouped MoE GEMM's 128-row tile with 2 x 4 warps gave wrong
  NVFP4_GS products on partial routing tiles (the shipped 4 x 2 shape was not affected and stays, 0.5-1 % faster). Same results bit for bit.
  `SHARPLIGHT_DUMP_KERNELS` now also writes kernels written in CUDA C++ (`.cu` with headers and macros, `.cu.txt`).

Vulkan split-K matvecs on NVIDIA Ada (#616, benchmarks §377): `subgroup_sum_tree` (the transposed subgroup sums of §283) now also on
  AD10x GPUs (RTX 40 series, PCI ids 2680-28FF): logits byte-identical, row-invariant 2-4-row (verification) steps 3-13 % faster on the RTX 4090.

MoE experts on disk, decode tier on CUDA (#1099, benchmarks §376): between prompt passes the streamed expert bank, idle during decode,
  keeps the experts decode selects most (each at its own place in its layer's bank), and decode passes of the disk layers compute those
  on the GPU in place while the CPU computes the rest; the next decode pass after a prompt refills it. Qwen3.6-35B-A3B UD-Q4_K_M at
  `--gpu-mem 6` on an RTX 4090: 12.0 → 12.6 tok/s at a 0.6G cache, 3.72 → 4.11 on a 1.5 GB/s drive, 17.9 → 18.4 at 4G. Decoded text can
  differ from the CPU-only run at near-ties. `SHARPLIGHT_SPARSE_EXPERT_ROWS=0` turns it off (with every decode split).

CUDA FP4 decode GEMM tiles (#1268, benchmarks §379): the `cp.async` tiles (9-64 rows) copy two activation rows' scales per 16-byte copy;
  isolated Qwen3-8B NVFP4 GEMMs −2 to −6 % at 9-32 rows on the RTX 5090, decode step −0.5 to −0.8 % at 16 / 64 rows, the same results.

CUDA NVFP4 expert stacks in the planar layout (#1267, benchmarks §375): MoE expert weights [E, N, K] with N % 128 == 0 are repacked per
  expert into #1188's planar 128-row groups where the FP4 GEMM serves them; the grouped FP4 GEMM, the expert matvecs and the decoding MoE
  kernels read them. RTX 5090, Qwen3-30B-A3B-NVFP4: 64-row decode step 9.86 → 9.40 ms, 2,048-row prompt step 35.2 → 33.4 ms, the same
  results. `SHARPLIGHT_FP4_PLANAR=0` keeps the stored blocks.

CUDA IQ4_XS / IQ4_NL prompt GEMMs (#1291, benchmarks §373): from 65 rows on Ada (Blackwell: as Q4_K) they run the hand-written
  int8 MMA GEMM (`gemm_mmq_native.cu`) with its dual gate / up and q / k / v forms instead of the generic `mmq.slang` GEMM. RTX 4090:
  IQ4_XS [5120→17408] at 512 rows 637 → 458 µs (Q4_K 436), gate / up with SiLU 1,418 → 815 µs; unsloth Qwen3.8-27B-UD-Q4_K_M prefill
  2,974 → 3,442 tok/s at 512 tokens, 3,291 → 3,846 at 4,096. `SHARPLIGHT_NATIVE_MMQ_FORMATS` without iq4_nl / iq4_xs restores the old path.

Metal decode on M1 (Apple7) GPUs (#1104, benchmarks §332.1): single decode rows of every weight format run llama.cpp's mul_mv layout
  (`matvec_nr`, 4 rows per SIMD-group) by default. A customer's M1 Pro decodes Gemma 4 12B QAT q4_0 at 19.05 instead of 12.88 tok/s
  (depth 512, KV f16; llama.cpp b12774 20.5), +42-48 % at depth 512 / 2048 with KV f16 and q8_0. Speculative verification rows take the
  same kernel (its new multi-row form), so they still reproduce plain decoding bit for bit. M2-M4 are unchanged (not measured);
  `SHARPLIGHT_MTL_MV_NR=0` restores the previous layout on an M1.

Narrow f16 products at prompt sizes on CUDA (#1283, benchmarks §371): products of at most 128 outputs (the merged β / α of gated DeltaNet
  layers, routers) run their prompt batches on the hand-written f16 GEMM's 64 x 32 decode tiles with no K split, where estimated faster than the
  split-K GEMM and its reduction. RTX 4090 at 2,048 rows: [5120 → 96] 34.1 → 27.6 µs, [1024 → 32] 15.1 → 7.2 µs; Qwen3.5-0.8B 2,048-row step
  19.79 → 19.70 ms GPU. `SHARPLIGHT_NATIVE_F16_NARROW=0` turns it off.

bf16 z gate and conv input on Blackwell (#1300, benchmarks §386): the tensor-copy FP8 GEMM (`gemm_fp8_tma.cu`: 128-row tiles, stream-K,
  the merged [qkv | z] multi-output launch, one threshold per member) stores the planned outputs of #1247 / #1305 as bf16 too, so the
  gated DeltaNet z gate (and under Reduced the conv's in-projection) no longer stays f32 on Blackwell. RTX 5090, Qwen3.5-0.8B-FP8 2,048-row
  step: 7.43 → 7.37 ms GPU (Reduced 7.38 → 7.27 ms), gated norm 13 → 11.7 µs.

Gated DeltaNet conv input at prefill sizes under `MatrixPrecision.Reduced` (#1305, benchmarks §374): on CUDA FP8 (Ada) the in-projection
  GEMM read only by the causal conv stores its output as bf16 from 65-row steps on, and every conv kernel (walk, token-parallel, state) loads
  it so. RTX 4090 at 2,048 rows: 27B-shaped `conv1d_tokens` 119.8 → 74.6 µs, in-projection 834 → 817 µs; Qwen3.5-0.8B-FP8 step 13.55 →
  13.30 ms GPU. `SHARPLIGHT_CONV_IN_BF16=0` turns it off.

Gated DeltaNet v at prefill sizes under `MatrixPrecision.Reduced` (#1248, benchmarks §372): the causal conv stores the delta rule's v as bf16
  from 17-row steps on and every delta rule kernel loads it so; the chunked rule also takes one f16 part under every Reduced activation
  precision. Qwen3.8-27B layer at 2,048 rows on the RTX 5090: `conv1d_tokens` 90 → 76 µs, state pass 96 → 93 µs. `SHARPLIGHT_CONV_V_BF16=0` turns it off.

Gated DeltaNet z gate at prefill sizes (#1247, benchmarks §370): on CUDA FP8 (Ada) the in-projection's z GEMM stores z as bf16 from 65-row
  steps on where only the gated output norm's group reads it and the norm writes an fp8 output projection's E4M3 rows. Qwen3.5-0.8B-FP8: gated
  norm 26 → 17.4 µs, 2,048-row step 13.89 → 13.50 ms GPU (RTX 4090). `SHARPLIGHT_GEMM_OUT_BF16=0` turns it off.

Gated DeltaNet layers at prefill sizes (#1229, benchmarks §367): where only the gated output norm reads the delta rule's output and the norm writes an
  fp8 output projection's E4M3 rows, the rule stores that output as bf16 from 17-row steps on. At Qwen3.8-27B's shape the norm takes 142 → 104 µs per
  2,048-row step. `SHARPLIGHT_DELTA_OUT_BF16=0` turns it off.

CUDA NVFP4 fused quantization, round 2 (#1209, docs/benchmarks.md section 366): the dual gate / up FP4 GEMM's FP4 store epilogue
  runs in phases over all of a lane's rows and picks the scale candidate with two quad shuffles instead of four, with per-lane 2-byte code
  stores and hardware E2M1 decoding: 591-597 → 570-575 µs per layer at 2,048 rows (Qwen3-8B-FP4, RTX PRO 6000; the f32 store ~560),
  2,048-row prompt step −0.2 to −0.8 ms. The 1024-thread decode norms can code their FP4 rows on all threads (four per group), opt-in with
  `SHARPLIGHT_NORM_FP4_WIDE_MIN_ROWS` (no measurable decode gain on the RTX PRO 6000, so the default stays as in #1126).

Automatic rows per pass by measured benefit (#1262, docs/benchmarks.md section 365): devices report the rows where prompt passes stop
  paying (`DeviceInfo.PreferredPrefillRows`), and the automatic choice (`MaxBatchTokens` 0) stays at or below it instead of taking the
  largest that fits. Metal on unified memory reports 512: from 3B up, 2048-row passes prefill 5-18 % slower per token on the M6. Gemma 4 12B
  QAT q4_0 served with ctx 8192, 2 slots and q8_0 KV went back from 2048 to 512 rows, −650 MB footprint, with 2,000-token prompts 9 % faster.
  CUDA, Vulkan and phones (Adreno: still 2048) are unchanged. Set `MaxBatchTokens` / `--batch` to choose the rows yourself.

Text prompts with a projector loaded (#1258): a loaded mmproj no longer slows text-only prefill on Metal. The multimodal decode graph (which
  serving compiles whenever a projector is loaded) gives Gemma 3 / 4's attention a lookahead input for image rows; its passes without image
  rows kept that input in their kernel plan, which ruled out Metal's `fm` flash kernel, so every text prompt ran the per-(head, query) kernel
  in the sliding-window layers. They now take the kernels of the text graph. Gemma 4 12B QAT q4_0 on the M6, 1,422-row prompt step:
  5.2 → 2.9 s with the mmproj (2.8 s without); serving, ~1,430-token prompts: 296 → ~420 tok/s (~440 without); decode unchanged.

DiNAT / NAT neighborhood attention as one op (#1280, docs/benchmarks.md section 363): the new `NeighborhoodAttention2D` op (CPU, and one
  generated kernel for Metal, Vulkan and CUDA, stored in `.slm` like every op) reads each query's kernel² window straight from k and v. DiNAT
  no longer gathers 121 keys and values per query in 128 MiB chunks: OneFormer DiNAT-L's semantic graph went from 6,673 to 1,923 nodes, and
  6.4 → 3.2 s per run on the CPU (Apple M6), with the same outputs.

FP4 decode GEMM, 17-64 rows (#1237, docs/benchmarks.md section 369): the dense CUDA FP4 GEMM's decode tiles choose their stage count
  (2-4) and blocks per SM from the device's SMs and shared memory so the grid runs in the fewest waves, and the single / q / k / v forms
  take narrower tiles up to 32 rows. Qwen3-8B-FP4 on the RTX 5090: isolated gate / up 39.9-44.4 → 37.0-38.8 µs per layer, o / down / q-k-v
  −1 to −13 %, decode step −2 to −3 % at 24 / 32 / 64 rows, 32 / 64-stream serving +1.5 / +1.9 %.

IQ4_XS / IQ4_NL GGUF weights on the GPU (#1277, docs/benchmarks.md section 368): the IQ4 codebook is no longer looked up through a local
  array (CUDA byte permutes, selects on Vulkan / Metal), and IQ4_XS decode products run on the integer-dot matvec. unsloth's
  Qwen3.8-27B-UD-Q4_K_M on the RTX 4090 (CUDA): decode 3.2 → 53.4 tok/s, prefill +13 % at 512 tokens. IQ4_NL decode matvecs ~15x faster,
  IQ4 prompt GEMMs 26-29 % faster; on Vulkan the same model decodes at 49.7 instead of 24.2 tok/s.

CUDA NVFP4 weights in a planar layout (#1188, docs/benchmarks.md section 361): on Blackwell (`block_scaled_fp4`), dense NVFP4 / NVFP4_GS
  matrices are repacked at upload into 128-row groups of K-contiguous codes and a scale plane, the layout of the FP4 activations. Weight
  tiles of the FP4 GEMM cost 72 instead of 96 bytes per row per 128 values and take `ldmatrix`; the decode matvec reads aligned codes. Same
  memory, bit-identical results. Qwen3-8B-FP4 on the RTX PRO 6000: 2,048-row prompt step 53.2 → 50.3 ms, prefill +4-6 %, decode (1 / 16 /
  64 rows) −5 / −6 / −6 % per step. `SHARPLIGHT_FP4_PLANAR=0` keeps the stored blocks.

CUDA gated delta rule state pass per device (#1155, benchmarks §358): the row form (`delta_chunk_rows.cu`) sums its two-part cross products
  in f16 only on GPUs with the new device feature `half_rate_f32_accumulation` (GeForce cards); professional / data-center GPUs sum them in f32,
  faster there and more precise (RTX PRO 6000: 246 → 231 µs per Qwen3.8-27B layer at 8 x 256 rows, 413 → 350 at 1 x 2048). Eight warps per
  block once four-warp blocks need a second wave (16 value heads, 8 x 256: 106 → 74 µs).

Long recordings with frame recognizers (#1257): no word is lost or doubled at a window cut any more. A window keeps the words up to 1 s
  past its cut (`FrameWindowing.OverlapSeconds`), the windows' word sequences are aligned by text and time at the threshold, and words the
  next window skips at its start come from the earlier one (a German "damit" on the cut was lost on Parakeet).

Prefix cache on models with recurrent state (#1266, docs/kv-cache.md 2.6): a long prompt also asks for *branch* snapshots at 1/2, 3/4
  and 7/8 of the way to its prompt end, so the first later prompt that parts from it inside (the same system prompt without an appended
  schema hint) restores the state before that point instead of recomputing the whole prompt. They come on top of the shared-prefix /
  prompt-end snapshot a chunk takes (an in-step one plus one at the cut chunk's end), only where the cost model says the extra pass pays
  (weighted by how often branch snapshots were restored), and are speculative: they never push out a wanted snapshot.

Prefix cache on sliding-window models (#1259): a prompt that branches inside an earlier prompt (the same request without a schema hint,
  an edited message) attaches the shared part after a reply longer than the window, instead of recomputing the whole prompt. The window
  blocks of every block boundary of a prompt now stay cached below its prompt end and shared prefix (and above the reply's), and the windows
  earlier requests kept firmly rank below those of the prompts admitted later, so a request's own branch points outlast older conversations'
  prompt ends in a one-slot pool (Gemma 4 12B on Metal: 0 cached tokens after a 269-token reply).

Pocket TTS per-variant settings (#1246): the importers take the settings of the package's variant configs (pocket-tts 4.0.1) by the full folder / GGUF variant
  name, falling back to the language: english_2026-01 pads inputs under 5 words with 8 spaces (`pockettts.text.pad_short`), the 18m / 7m / 2m English models
  (and their REFL versions) end speech at threshold -1 instead of -4 and also replace en / em dashes by commas.

Fit plans on unified memory (#1263): `FitPlanner` counts the GPU's stable budget (Metal: the working set less this process's use,
  `DeviceMemoryInfo.StableAvailable` → `DeviceMemory.StableFreeBytes` / `PlanningFreeBytes`) instead of the host's free pages of the moment,
  so a model that fits the working set no longer flips between `Fits`, `NeedsOffload` and `DoesNotFit` (16 GB Macs). Needing reclaimed
  memory is a warning, `FitReport.IsTight` / `DeviceFit.IsTight` (Studio: "(tight)"). `DeviceMemoryInfo.Capacity` counts the stable figure too.

Daily nuget.org alphas are event-driven (#1261, docs/releasing.md "Prerelease feed"): the first green CI push run of `main` once nuget.org
  has no alpha from the last 20 h publishes `0.6.0-alpha.<height>` next to its GitHub Packages build, instead of the 03:17 UTC schedule,
  which GitHub starts many hours late or not at all on this repository (it stays as a fallback). A recheck right before the push keeps
  it at about one alpha a day; *Run workflow* → *publish-nuget-org* still publishes at once.

`Sharplight.Native`'s daily nuget.org alpha is event-driven too (#1265, docs/releasing.md "Prerelease feed"): the first green `c-api.yml`
  push run of `main` once nuget.org has no `Sharplight.Native` alpha from the last 20 h repacks its archives as `0.6.0-alpha.<height>` and
  publishes them (with the same recheck), instead of the 03:47 UTC schedule, which never fired (it stays as a fallback).

Pocket TTS voice cloning (#739, docs/model-support.md 12.4): checkpoints with the Mimi encoder (the gated `kyutai/pocket-tts`, its CC-BY-4.0
  re-uploads) import it with `speaker_proj_weight`, and the synthesizer is an `IVoiceCloner` (`get_state_for_audio_prompt`: 24 kHz, `end_on_pause`, the encoder up to the
  continuous latent, `MimiGraph.BuildLatentEncoder`, and the speaker projection); saved voices hold the projected frames, `SpeechVoice.FromRecording` clones per request.
  Also fixes the safetensors import of Pocket TTS, which since #1089 named the architecture `pocket-tts` (the format id) and found no adapter.

Metal few-row matmuls, per-block form round 2 (#949, docs/benchmarks.md section 357): `matvec_mma` builds half A fragments from the raw quants
  now also in its one-tile form (3-8 rows) for Q4_0 and Q4_K. Q4_K folds its 6-bit sub-block scales into the fragments, so one tile covers a
  sub-block pair. Q4_0's 4-row steps run this kernel instead of the single-row bucket, which keeps 3 rows. Q8_0 weights that are not repacked
  take the two-tile form (9-16 rows). Per step on an M6: Gemma 4 12B QAT 4 / 8 rows −10 % / −2 %, Llama-3.1-8B Q4_K_M 3-4 rows −3 %,
  Qwen3-0.6B Q4_K_M 3-8 rows −2.5 %. Per-format A/B: `SHARPLIGHT_MV_MACROS=MM_BLK_ONE=n,MM_BLK_TWO=n`.

Studio credits third-party software (#1243): *Settings > Data and about* lists the libraries Studio ships or is built on (use,
  license, website) and links the repository's notices; the About dialog has a *Credits* button.

Chunked gated delta rule in one f16 part for bf16 / FP8 / quantized checkpoints (#1228, docs/benchmarks.md section 356): the rule takes one f16
  product per step (two at `MatrixPrecision.Full` and for f32 checkpoints) when its values come from a projection on non-f32 weights. Its
  state pass and prep take half the time (Qwen3.5-0.8B 2,048-row prompt step 22.25 → 19.80 ms GPU on an RTX 4090), at no measurable
  quality cost (wikitext-2 PPL over 8,192-token contexts within the noise of a different prompt step size). `SHARPLIGHT_DELTA_CHUNK_PARTS=2`
  restores the two-part split.

GPU `Dft` FFT above 1024 points (#1172): the workgroup FFT takes every 2 / 3 / 5 / 7-smooth length whose row fits the device's
  workgroup memory (up to 2048 on Metal and llvmpipe, 3072 on NVIDIA) instead of stopping at 1024, so WavTokenizer's 1280-point iSTFT,
  2048-point vocoders and 1500-point ONNX DFTs leave the direct O(L²) kernel.

`GET /v1/models` lists `"input_modalities": ["text", "image"]` for a loaded decision model whose span scorer takes images (#1250; Clef with its
  vision tower, `ISpanScorer.SupportsImages`); other decision models stay `["text"]`.

Images in typed decisions for Clef (#1204): `POST /v1/systemone` takes `"images"` / `"files"` (up to 8 data URLs, llama.cpp's shape) for Clef
  loaded with its vision tower (Clef-Flash's HF checkpoint, or a GGUF with its mmproj), instead of answering 501; `DecisionRequest.Images`,
  `ISpanScorer.SupportsImages` / `ScoreWithImagesAsync`, `PromptSegmentRole.Media`. The Qwen3.5 adapter builds a `score_spans_multimodal` graph
  for decision models with a tower (the scorer then runs it for text prompts too). Decision 2.0, audio and video stay 501.

Metal cold loads start the prefault at compile start (#936, docs/benchmarks.md section 355): the read + touch of the mapped model file runs
  beside graph lowering and kernel loads instead of after them, and locks the weights as it reads them; the first wrap waits for it. Cold
  `.slm` loads with cached kernels on an M6: Llama-3.1-8B −0.15 to −0.25 s, Gemma 4 12B −0.1 to −0.6 s. `SHARPLIGHT_MTL_PREFAULT_EARLY=0` off.

`VoiceLibrary.Empty` (#1236): a library without a folder that lists no voice and refuses saves; requests with saved voices off (#1225) give a chat
  model's own voice this one instead of a never-created folder under the temp directory.

FP4 decode GEMM, 9-16 rows (#1176, docs/benchmarks.md section 360): the dense dual gate / up FP4 GEMM takes 32-row weight tiles of two
  warps up to 16 rows, the FP4 GEMM no longer copies activation rows past T (an L2 hot spot), and its one-tile form drops the persistent
  scaffolding. Qwen3-8B-NVFP4 on the RTX PRO 6000: gate / up 51.0 → 44.8 µs per layer at 16 rows, decode step 5.52 → 5.28 ms (16 rows) and
  5.50 → 5.10 ms (12 rows), 16-stream serving +5 %; the 2,048-row prompt step is unchanged.

Metal offline toolchain behind the Command Line Tools (#1235): when `xcode-select` points at the Command Line Tools and `DEVELOPER_DIR`
is unset, `MetalToolchain` retries `xcrun` with an installed Xcode's developer directory (child processes only), so portable stages get
metallibs on Macs with Xcode.app without `sudo xcode-select -s` or a `DEVELOPER_DIR` export.

Metallibs for MSL 3.2 kernels (#1233): the offline Metal compiler builds kernels with `coherent(device)` accesses or device-scope fences (#934's
  fused decode combine) at `-std=metal3.2 -mmacosx-version-min=15.0`; at the macOS 13 target they were rejected and only loaded from MSL.

Fused decode combine on Metal (#934, docs/benchmarks.md section 354): on macOS 15+ split-K decode attention merges its key ranges in the
  last threadgroup of a row through MSL 3.2's coherent device memory and device-scope fences (`DeviceFeatures.CoherentDeviceMemory`) instead of
  a separate `decode_combine` launch per layer: Qwen3-0.6B batched decode steps −0.5 to −1.6 % at 8-64 rows on an M6.
  `SHARPLIGHT_DISABLE_FEATURES=coherent_device_memory` keeps the separate launch.

Short-row norms and the token-parallel conv1d (#1215, docs/benchmarks.md section 353): CUDA row norms over rows of up to 256 values (a gated DeltaNet
  layer's per-head gated norm) run one subgroup per row, four rows per workgroup, with no barriers, and quantize their E4M3 copy from
  registers. `conv1d_tokens` loads its rows before the first store. Qwen3.8-27B-shaped gated norm at 512 rows: 24.4 → 14.0 µs (RTX 4090);
  Qwen3.5-0.8B `conv1d_tokens` 98-100 → 96 µs. `SHARPLIGHT_NORM_SUBGROUP_ROWS=0` restores the old norm layout.

Per-request voice libraries for chat models' own voices (#1222, docs/api-overview.md "Saved voices over HTTP"): `IChatSpeechOutput.GetVoicesAsync` /
  `BeginAnswerAsync` / `CreateVoiceAsync` take a `VoiceLibrary` per call, so `/v1/audio/voices` and chat `audio.voice` with MiniCPM-o 4.5 use the
  request's library (a tenant's) instead of refusing (400); token2wav reads saved voices per answer instead of registering them by name.

Added tokens' `single_word` and GGUF strip attributes (#1226): the Hugging Face importer stores `single_word` as `tokenizer.single_word_token_ids`
  (`TokenizerData.SingleWordIds`; such a token only matches where no letter, digit or `_` touches it, as in tokenizers), and the GGUF importer
  derives `tokenizer.lstrip_token_ids` / `rstrip_token_ids` with llama.cpp's name rules (`<mask>` lstrip for jina-v2-de/es/code, mmbert,
  nomic-bert-moe and jina-bert-v3, `[MASK]` lstrip for modern-bert, rstrip special tokens for Phi-3). GGUF models imported before keep the old behaviour.

Grouped NVFP4 MoE GEMM fixes and tensor copies on CUDA (#1160, docs/benchmarks.md section 359): the 128-row routing tiles (from 32 items
  per expert, e.g. Qwen3-30B-A3B prompts from 512 tokens per step) computed only their first 64 rows since #1107, so experts with more than 64
  items in a step gave wrong outputs (Qwen3-30B-A3B-NVFP4 wikitext-2 PPL 26,438 → 9.35 at 2,048-row steps). Fixed; the 128-row tile now runs
  1,024- / 2,048-row prompt steps 12 / 19 % faster than the 32-row one. The 16- / 32-row tiles run persistent blocks with a copy warp (tensor
  copies of the expert weights, gathered activation rows): decode −1.7 / −2.3 % at 16 / 64 rows, 256-row prompt step 12.08 → 10.94 ms on an
  RTX 5090. `fp4_rescale` runs a warp per row (19 → 7 µs per layer at 16k rows). The gate / up storing the down projection's FP4 rows
  (`SHARPLIGHT_NATIVE_FP4_MOE_QSTORE`) measured slower and is off.
Fused FP4 activation quantization on CUDA (#1126, docs/benchmarks.md section 352): the add + RmsNorm in front of NVFP4 q / k / v and gate / up
  writes the FP4 GEMM's activation rows itself, and the dual gate / up FP4 GEMM stores the down projection's FP4 rows (a 6 µs `fp4_rescale` sets
  the row scales), so three of the four `quantize_fp4` launches per layer go. Qwen3-8B-FP4 on an RTX 5090: 2,048-row prompt step GPU time
  41.6-41.8 → 38.7-39.9 ms, prefill +4.6 % at 2,048 tokens; wikitext-2 PPL unchanged (9.3211 → 9.3318 on 49k tokens).

Added tokens' `lstrip` / `rstrip` (#1224): the Hugging Face importer stores them as `tokenizer.lstrip_token_ids` / `tokenizer.rstrip_token_ids`
  (`TokenizerData.LstripIds` / `RstripIds`), and every tokenizer that splits on special tokens takes the neighbouring whitespace into the token,
  as transformers and llama.cpp (`LLAMA_TOKEN_ATTR_LSTRIP` / `RSTRIP`) do: RoBERTa's and ModernBERT / Ettin's mask tokens no longer leave a `Ġ`
  before them, and tokens with `rstrip` (Whisper's special tokens) swallow the whitespace after them. Models imported before keep the old behaviour.

A chat model's own voice in the memory accounting, with a switch (#1187, docs/hosting.md `ownVoice`): MiniCPM-o 4.5's TTS and token2wav beside
  the text GGUF are sized from their file starts and added to the model's primary-device requirement (`LlmChatModelLoader.EstimateOwnVoiceFootprint`,
  also in `PlanFit`); they load on the first spoken answer on that device, or on the CPU fallback when the room is gone by then.
  `ChatModelOptions.OwnVoice` (default on; off = not looked for), hosting `ownVoice`, `serve --model` key `own-voice`, Studio *Own voice*.

Gated DeltaNet prompt steps (#1214, docs/notes/gpu-common.md): narrow sibling products of one input (β / α projections) run as one product,
  and a pre-norm read by fp8 and 16-bit GEMMs writes both activation copies itself (no `quantize_fp8` / `to_f16` launches). Qwen3.5-0.8B-FP8,
  2,048-row prompt step on an RTX 4090: 414 → 342 launches, β / α + conversions 0.75 → 0.32 ms (profiled); logits bit-identical.

Calibrated typed decisions (#1203, docs/api-overview.md "Typed decisions"): `/v1/systemone` and `ISpanScorer.DecideAsync` apply the model's
  score biases (Decision 2.0's `score_bias.json`, GGUF `decision.score_bias.*`) and answer temperatures (GGUF `decision.temperature.*`) as
  llama.cpp does; `ISpanScorer.DecisionCalibration` exposes them, `DecisionPrompts.Answer` takes them.

CLI on the public API (#1198): plain `sharplight -p ...` generation runs through a one-slot `InferenceEngine` (as `--speculate-*` already did)
  and `--image` through a `ModelService` chat (reasoning of `--think` goes to stderr, as with `--audio`); `--bench`, `--logits` and `--trace`
  moved into `samples/Sharplight.Cli.Diagnostics`, which replaces `Sharplight.Cli` in Sharplight.Core's `InternalsVisibleTo`.

Metal prompt attention without K / V staging (#910, docs/macos.md "`fm` without K / V staging"): on Apple M5 / M6 the tensor form of `fm`
  reads K / V tiles from device memory (f16 caches in place, quantized caches through an f16 copy a pass of its own writes for single-run prompt
  steps) with 32-key tiles, and above head size 256 an f16 copy of the queries. Profiled pp2048 attention: Gemma 4 12B q8_0 329 → 262 ms,
  Llama-3.1-8B q8_0 240 → 133 ms (benchmarks §348). `SHARPLIGHT_ATTN_FM_TM_KVDEV=0` / `SHARPLIGHT_ATTN_FM_TM_KVCONV=0` restore staging.

MiniCPM-o 4.5 voices in Studio (#1205, docs/studio.md): the Audio page offers token2wav's voices and the saved ones for its round trip and
  creates or deletes voices from the input recording; the chat picks, creates and deletes the chat model's own voices, saved in Studio's voice
  library. New `IVoicedAudioCodec` (`GetService` on a codec): decode in a chosen voice and add saved voices streamed from a `VoiceLibrary`.

Studio chat in MiniCPM-o's own voice (#1180, docs/studio.md "Read aloud"): a chat model with speech companions (`tts/` + `token2wav-gguf/`)
  reads its answers aloud itself, with no text-to-speech model needed. The request carries the spoken answer (`ChatRequest.Speech`), and the
  audio from token2wav plays once the text is complete.

GLiNER with ModernBERT / Ettin text encoders (#1167, docs/model-support.md section 44.1): knowledgator/gliner-bi-edge / -small / -base /
  -large-v2.0 and modern-gliner-bi-base / -large-v1.0 import (the backbone runs as the bidirectional decoder) and are verified catalog
  entries (new label tokenizer companion all-MiniLM-L12-v2); words get the leading space of a ByteLevel `add_prefix_space` tokenizer.

Remote speech synthesizers per request (#1181, docs/api-overview.md "Spoken chat answers"): `SharplightRequestContext.RemoteSynthesizer` lets a resolver
  serve a speech-synthesis name the host does not hold (the enterprise server's cluster: a replica on another node) for chat audio output and
  `/v1/audio/speech`.

Audio quotas end live speech sessions (#1177, docs/serving-multitenant.md "Usage and metrics"): an `IRequestAdmission` attaches an `ILiveAudioBudget`
  (`HttpContext.SetSharplightAudioBudget`); live transcription / conversation WebSockets report their audio to it every
  `AudioApiOptions.LiveAudioReportInterval` (1 s) and end with an `error` event (code `quota_exceeded`) and close 1008 when it is used up;
  `SharplightUsage.MeteredAudioSeconds` is what was reported.

Studio Classify shows GLiNER bi-encoders (#1169, docs/studio.md "Classify"): in entity mode a model whose extractor reports
  `PrecomputesEntityTypes` gets the hint that its entity types are encoded once and reused.

Typed decisions on decision models (#1150, docs/api-overview.md "Typed decisions"): llama.cpp's `POST /v1/systemone` (`{state, questions: {id:
  {type, instructions, criteria}}}` → `answers`, 400 / 501 like llama-server) renders Clef and vLLM Decision 2.0 prompts from typed questions, and
  `GET /v1/models` marks decision models with `"output_modalities": ["decisions"]`. New API: `ISpanScorer.DecideAsync(DecisionRequest)` /
  `DecisionFormat`, `DecisionPrompts`, `DecisionQuestion`, `DecisionAnswer`, `SharplightEndpointOptions.Decisions`.

Slang for Android, opt-in (#1114, docs/android.md "Shipping the Android Slang"): CI builds Slang for bionic (android.yml `slang` job, cached)
  and checks its SPIR-V against the desktop's in Android's user space; it ships as release assets `sharplight-c-<version>-linux-bionic-<arch>-slang.tar.gz`
  and the NuGet package `Sharplight.Native.KernelCompiler.Android`, so the Vulkan provider can compile kernels on the device. Sharplight.Shaders
  drops SlangShaderSharp's glibc `libslang-*.so` from `android-*` builds (the .NET 11 Android SDK already keeps them out of the APK).

Image inputs and model info over HTTP (#1151, docs/api-overview.md "Image generation"): `POST /v1/images/edits` (OpenAI's multipart form
  with `image` / `image[]` + `mask`; transparent mask pixels are regenerated) beside `/v1/images/generations`, and on both routes (JSON or
  multipart) `image`, `mask`, `strength`, `reference_images`, `controls` / `control_image` with scale, mode and step range, and the inpainting
  ControlNet's image + mask. Loaded image generators show their defaults and capabilities as `image_generation` in `/v1/models` and
  `/admin/models`. `ImageApiOptions.MaxRequestBodyBytes` now defaults to 32 MB.

Canary prompt as in NeMo (#1100, docs/model-support.md section 13): canary-1b-v2 (Hugging Face and single-SentencePiece GGUF files) starts
  the decoder prompt with the piece `▁` that NeMo's `canary2` formatter writes and transformers' processor leaves out; near-tie words now
  follow NeMo (LibriSpeech "atom paintings", not "Adam"). Aggregate-tokenizer GGUFs (canary-1b-flash, canary-180m-flash) are unchanged.

Feature toggles parse alike everywhere (#1121, #1091 follow-up): the remaining on / off switches accept `1|true|on|yes` / `0|false|off|no`
  (`FeatureToggles.ReadBool`, each switch keeps its default), and numeric switches (e.g. `SHARPLIGHT_COMPILE_IDLE_MS`, `SHARPLIGHT_MMVQ_*_MAX_ROWS`,
  `SHARPLIGHT_SSD_PREP_HEADS`) parse in the invariant culture and ignore a malformed value instead of throwing on the first read
  (`ReadInt` / `ReadLong` / `ReadDouble`). `tools/check-feature-toggles.py` flags `int.Parse` / `long.Parse` / `double.Parse` of a toggle.

MiniCPM-o 4.5 speaks while it writes (#1158, docs/model-support.md section 12.6): its own voice now runs in the model's streaming mode. The answer's
  text goes to the TTS model in chunks of 10 tokens while it is generated, as `streaming_generate` does it, so speech starts after the first chunk. The
  speech tokens match the remote code's `TTSStreamingGenerator` (252 of 252 greedy). `MiniCpmoChatSpeech(..., streaming: false)` keeps the old path.

MiniCPM-o 4.5 speaks its own answers (#1058, docs/api-overview.md "Spoken chat answers"): with `tts/*.gguf` and `token2wav-gguf/` beside the text
  GGUF, `/v1/chat/completions` with `modalities: ["text", "audio"]` and no `audio.model` speaks in the model's own voice, from the answer tokens' hidden
  states (TTS → S3 tokens → streamed token2wav chunks). New API: `IChatSpeechOutput`, `ChatSpokenAnswer`, `ChatRequest.Speech`,
  `ModelServiceOptions.SpeechOutput`, `IModelImporter.FindPairedModels`, `AuxiliaryRoles.SpeechGenerator` / `SpeechDecoder`.

Kyutai TTS 0.75B in the catalog and Studio (#1069): verified catalog entry `kyutai-tts-0.75b-en-public` (kyutai/tts-0.75b-en-public, CC-BY-4.0; #1042's
  CPU check). `ISpeechSynthesizer.GuidanceScales` (default empty) lists the only guidance values a distilled model takes (Kyutai tts-1.6b-en_fr: 1 to 4 in
  steps of 0.5); Studio's Speak page shows *Guidance* for Kyutai TTS (default 2), limited to those values or open to any, and lists saved voices only for
  models that offer a voice cloner (docs/studio.md).

Sharplight.Native alphas on nuget.org (#1074, docs/releasing.md "Prerelease feed"): the C API package gets the managed packages' daily
  `0.6.0-alpha.<height>` (c-api.yml's schedule repacks the newest green `main` run's seven runtime archives; no build).

Video files in chat (#1067, docs/api-overview.md "Serve over HTTP"): `ChatVideoDecoder` turns video files into model input with the bundled
  FFmpeg, sampled as qwen-omni-utils does (`ChatVideoSampling`: 2 frames per second, multiples of 2, Qwen's resize) plus the audio track; hosting
  sets it as `ModelServiceOptions.VideoDecoder`. `/v1/chat/completions` takes `video_url` parts (base64 data URLs) and `use_audio_in_video`
  (`VideoData.UseAudio`), the CLI `--video FILE` (also `run --video`, `/video FILE`), Studio video attachments for models with
  `ModelCapabilities.VideoInput`. `VideoDecodeOptions.FrameIndices` decodes chosen frames only.

Studio KV cache Auto (#1056, docs/studio.md): the load panel and *Settings* offer *Auto (model's default)*, the new default; it loads with no
  KV cache type, so checkpoints that declare an FP8 KV cache (ModelOpt `kv_cache_quant_algo: FP8`, compressed-tensors 8-bit float) get
  `f8e4m3_b32` as with `serve` and the CLI (#1023). Saved explicit choices stay. Estimates size Auto with the type the model gets, and a loaded
  model's line shows the type it built.

NVFP4 MoE experts on CUDA (#1107, docs/benchmarks.md section 346): the down projection (with the router weights or expert bias rows in its
  store) runs on the grouped FP4 GEMM instead of the dequantizing `gemm_cm2`, and prompt batches use 128-row routing tiles.
  Qwen3-30B-A3B-NVFP4 on an RTX PRO 6000: 2,048-row prompt step 70.9 → 43.3 ms, prefill 1.07-1.11x of vLLM's CUTLASS backend (was 0.68-0.85x).

Qwen2.5-Omni talker (#1028, docs/model-support.md section 45.4): a release folder's `talker.*` opens from the path `<folder>/talker`
  (`Qwen25OmniTalkerImporter`, format `qwen25-omni-talker`) as `qwen25_omni_talker`; `Qwen25OmniTalker` turns the thinker's hidden states and input
  embeddings into the codec codes token2wav (#870) decodes (teacher-forced and greedy codes equal to transformers). `TorchCheckpointFile` also returns
  the integers stored beside the tensors (`Integers`), and `PackageTools.Convert` accepts a path an importer claims without a file of its own.
  Not yet wired into chat speech output (#1029).

Studio read aloud while generating (#1059): with *Read answers aloud* on, the chat speaks each answer sentence by sentence while it is still
  generated (`SpeakableSentences` into one streamed playback; Stop or the next answer ends it) and prefers a chat model's own voice
  (`ModelCapabilities.SpeechOutput`) to the chosen text-to-speech model.

Speech usage (#1038, docs/serving-multitenant.md "Usage and metrics"): `SharplightUsage.InputAudioSeconds` / `OutputAudioSeconds` report the audio of
  speech requests (transcriptions and translations: the upload; `/v1/audio/speech` and spoken chat answers: the generated speech; conversations: the
  recording in and the reply out; the live transcription / conversation WebSockets when the socket ends), also as the `sharplight.server.audio` counter.
  An accepted WebSocket reports status 200 instead of the HTTP/1.1 upgrade's 101.

OpenAI Responses API (#1007, docs/api-overview.md "OpenAI Responses API"): `POST /v1/responses` over the chat engine, non-streaming and
  streaming (`response.*` events), `input` as text or items (messages, reasoning, `function_call`, `function_call_output`), function tools,
  `text.format`, `reasoning.effort`; stateless (`previous_response_id` refused). Studio's *Coding tools* now configures Codex CLI with
  `wire_api = "responses"`, and the Server page lists the endpoint.

macOS: Sharplight Studio and the CLI's `serve`, `run` and `segment-worker` start with `MallocSpaceEfficient=1` (#902, docs/macos.md "Freed
  memory and MallocSpaceEfficient"): `LSEnvironment` in the app bundle, otherwise the process relaunches itself with the variable. Memory freed
  by Metal kernel compilation goes back to macOS: a served model that compiled its kernels sits 400-500 MiB lower, loaded and unloaded.
  `MallocSpaceEfficient=0` keeps the old behavior.

GLiNER batching (#1015, docs/model-support.md section 44): `IEntityExtractor.ExtractAsync` packs the word windows of all texts into shared
  passes of `extract_entities` (the BiLSTM runs per packed sequence; the `Lstm` op takes optional sequence spans on CPU and GPUs); ~4x the texts/s
  of one window per pass for short texts on a CPU. `WellKnown.EntitySpanSymbol` is replaced by `EntityGroupSymbol` / `EntityGroupRows`.

MiniCPM-o 2.6 speech decoder (#995, docs/model-support.md section 12.7): the checkpoint's `tts.*` tensors (ChatTTS decoder: Llama, four codebooks,
  DVAE) with the release's Vocos import from their own folder (`tools/fetch_minicpmo26_tts.py`) as `minicpmo_chattts`; `MiniCpmoChatTts` turns the
  ChatTTS-tokenized text and the LLM's hidden state at `<|spk|>` into 24 kHz audio (greedy codes, mel and audio equal to openbmb's remote code). HF
  WordPiece tokenizers keep added tokens whose ids lie past the vocabulary. Not yet wired into chat speech output (#1162).

Activation estimate (#1153, docs/hardware.md "Activations and states are not split"): `ModelFootprint.ActivationBytes` (`EstimateFootprint`,
  fits, automatic rows per pass) counts the liveness-packed arena the GPU lowerings allocate (1.1-1.25x it on Vulkan / Metal / CUDA profiles)
  instead of four largest outputs, and the automatic rows per pass count one logits row per slot. Phones and other 1 GiB-allocation devices get
  2048 automatic rows per pass instead of 512, and the rows-per-pass choice no longer counts GiBs of logits that no decoder allocates
  (Gemma 3 1B at 2048 rows: 8.3 GiB of estimated activations against a 207 MiB arena).

`ImageInput` → `RgbImage` (#1092, API review area 13): the RGB image type of the task layer is also the type of results, so it is named
  for what it is; `PlanarImage`'s converters are `RgbImage.FromPlanar` / `ToPlanar` (docs/migration.md "0.5 → 0.6").

MiniCPM-o 4.5 token2wav voices from a recording (#994, docs/model-support.md section 12.5): with openbmb's `speech_tokenizer_v2_25hz.onnx` and
  `campplus.onnx` beside the token2wav GGUF set (or in a sibling `token2wav/`), the model takes a voice from up to 30 s of audio the way
  `Token2wav.set_stream_cache` does (S3 tokens, CAM++ x-vector, prompt mel, the flow's prompt pass filling the conformer and estimator caches), and
  `EncodeAsync` returns a recording's S3 tokens. The cache matches minicpmo-utils 1.0.7 to float32 precision.

MiniCPM-o 4.5 TTS token generator (#992, docs/model-support.md section 12.6): openbmb's `tts/MiniCPM-o-4_5-tts-F16.gguf` imports as
  `minicpmo_tts`; `MiniCpmoTts` turns the LLM's tokens and final hidden states into S3 speech tokens for MiniCPM-o's token2wav (greedy tokens equal
  to openbmb's remote code). Not yet wired into chat speech output.

Inpainting ControlNets in front ends (#986): `ImageGenerationCapabilities.SupportsInpaintingControl` says that the loaded ControlNet takes
  the request's image + mask instead of a control image (SD3's alimama-creative/SD3-Controlnet-Inpainting); Studio's Image page then hides the
  control image and runs the ControlNet on the input image and mask, its control scale and step range sent as one condition repeating the image.

Latency-bounded serving steps (#1024, docs/hosting.md "Streaming latency or throughput", benchmarks.md §349): `EngineOptions.MaxInterTokenLatency`
  (hosting `maxInterTokenLatency`, `serve --max-itl-ms`, off by default) caps a step's rows while some sequence decodes, so the steps
  prompts ride stay within the target on the engine's measured step prices (Poisson arrivals at 16 / 64 streams: ITL p99 0.43-0.79x of vLLM's).

Serving default wave policy re-measured (#1138, benchmarks.md §350): unchanged. §349's 6 % throughput gap of the defaults at 16 closed-loop
  streams (Qwen3-8B-FP8) was host load; the defaults are level with every step setting in tokens per second and keep the lowest TTFT, and
  no setting improves the closed-loop ITL p99 without giving TTFT up.

Span scoring over HTTP (#1115, docs/api-overview.md section 5): `POST /v1/score/spans` serves decision models (`ISpanScorer`: Clef, vLLM
  Decision 2.0) registered with `services.AddSharplightSpanScorer(scorer, name)` or hosted as `span-scoring` task models; a prompt is a list of
  `text` / `question` / `option` segments, the answer one score and probability per option and the best option per question
  (`SharplightEndpointOptions.SpanScoring`, `SpanScoringApiOptions`).

Core internals sweep (#1096, migration.md "Core internals sweep"): about 200 engine-internal types are internal now: the built-in architectures,
  graph passes, the Jinja engine, provider helpers, Sharplight.Shaders and the provider segments. Benchmarks profile segments through the new
  provider-neutral `IProfiledSegment`. CUDA execution failures surface as `DeviceExecutionException`. `WellKnown.ClassifierLabels` is now
  `ClassifierLabelCount`.

Slang's `slang-glslang` (#1112, docs/notes/gpu-common.md "SPIR-V optimization"): no longer shipped (C API packages, CLI, Studio, and
  applications through the `Sharplight.Shaders` package; −6-10 MB per runtime). SPIR-V is compiled at optimization level 0 on every OS; before,
  Windows alone ran spirv-opt (Slang loads the library unversioned there and as `libslang-glslang-<version>` elsewhere), so its Vulkan kernels
  differed from Linux's and macOS's.

Speech recognizers' log-mel front end where loads are configured (#819): `TaskLoadOptions.AudioFeatureExtraction` (`auto` / `host` /
  `graph`, #752 / #817) as hosting JSON `audioFeatureExtraction` (defaults and per model), the CLI's `--audio-features` (`serve --model` key
  `audio-features`, also `sharplight-transcribe`) and Studio's load panel (*Audio features*, speech recognition models).

Hosting API 0.6 (#1087, docs/hosting.md, migration.md "Hosting"): `ModelHostingOptions` is `SharplightHostingOptions` (`ReserveBytes`,
  `BudgetBytes`, `RestartExitDelay`), a model and the defaults share one tuning shape (`HostedModelTuning`: every key per model and as a default),
  spans are `TimeSpan`s (JSON seconds or `"10m"`) and the expert cache a size (`experts.cache`, `"24G"`), `lazy` is the only startup switch,
  `ModelKind` is `HostedModelKind`, and `services.AddSharplightHosting(IConfiguration)` binds the JSON form from configuration (replacing the
  file overload; unknown keys are errors). Fix: `"fitMemory"` of a hosting file was ignored by `AddSharplightHosting(file)` / the CLI.

C API ABI 2 (#1090, docs/migration.md "C API (ABI 2)"): `SHARPLIGHT_ABI_VERSION` 2 with consistent names (`sharplight_engine_get_devices`,
  `sharplight_engine_precompile`, `sharplight_live_transcription_*`, ...), `reserved` padding only at the end of structs, `cpu_offload` as the flag
  `SHARPLIGHT_MODEL_CPU_OFFLOAD`, one translate flag, and engine option fields for settings a C host could only set through the environment
  (`vulkan_library`, `vulkan_devices`, `device_memory_limit`, `max_allocation`, `feature_toggles`; process-wide). Hosts must be rebuilt with the new header.

Spoken chat answers (#998, docs/api-overview.md "Spoken chat answers"): `/v1/chat/completions` takes OpenAI's `modalities: ["text", "audio"]` and
  `audio` (`voice`, `format` wav / pcm16, extension `model`) and speaks the answer with a speech synthesis model (`SharplightServerOptions.ChatSpeechModel`
  or the default registered synthesizer): `message.audio`, or streamed `delta.audio` transcript and PCM chunks, sentence by sentence while the text is
  generated. `SpeakableText` (moved from Studio into Sharplight.Speech) and the new `SpeakableSentences` turn Markdown answers into speakable text.

GLiNER bi-encoders (#832, docs/model-support.md section 44.1): knowledgator/gliner-bi-small-v1.0 and other `labels_encoder` GLiNER models import
  (text through the DeBERTa backbone, entity types through their own label encoder). `IEntityExtractor.PrepareEntityTypesAsync` computes the types'
  embeddings once for many requests (`PreparedEntityTypes`, new `ExtractAsync` overload, `PrecomputesEntityTypes`); bi-encoder extractors also keep
  the embeddings of recently used types. New members have default implementations (no change needed in existing implementations).

Live speech recognition (#948, docs/model-support.md section 13 "Live transcription"): `ISpeechRecognizer.TranscribeLiveAsync` takes audio as it arrives
  (`IAsyncEnumerable<AudioBuffer>`) and yields `SpeechRecognitionUpdate`s (`SpeechRecognitionUpdateKind.Partial` / `Final`) while the audio runs; settings in the
  new `SpeechRecognitionOptions.Live` (`LiveTranscriptionOptions`). Kyutai STT steps its frames natively; every other recognizer gets a default interface
  implementation that re-decodes the unconfirmed audio and confirms what consecutive passes agree on (no change needed in existing implementations).

Canary as GGUF (#943, docs/model-support.md section 13): transcribe.cpp's `canary` GGUF files (handy-computer/canary-1b-v2-gguf,
  canary-180m-flash-gguf, canary-1b-flash) import as speech-recognition models, the same canonical model as the Hugging Face checkpoint
  (greedy ids identical to transformers for canary-1b-v2 F16). Studio's library marks transcribe.cpp's `parakeet`, `canary` and `qwen3_asr`
  GGUF files as speech recognition before load (they were listed as language models). canary-1b's GGUF (handy-computer/canary-1b-gguf, the
  older `canary` prompt format with a task token; CC-BY-NC) imports too (#975), and the files run on Metal with the CPU's transcripts (#975).

Mask2Former on ResNet backbones (#790, docs/model-support.md section 14): checkpoints whose `backbone_config` is transformers' ResNet (basic or
  bottleneck blocks) import with their batch norms folded and get the semantic, instance and panoptic outputs of the Swin models.

Fragmented model files (#938, docs/macos.md "Cold loads of large packages"): on macOS, model loads count the extents of the model's files of 1 GB
  and more in the background (`fcntl(F_LOG2PHYS_EXT)`, first GiB, at most 250 ms per file) and log "Model file is fragmented: …" with the fix
  (copy it to a new file) when the pieces average under 1 MiB: such files read at a fraction of the disk's speed. The CLI prints it, hosting logs it
  as a warning (also without a configured load log), Studio writes it to its log. New `ModelFileFragmentation` (`Measure`, `FindFragmented`) and
  `FileFragmentation`; `SHARPLIGHT_FRAGMENTATION_CHECK=0` turns the load's check off.

Kyutai delayed-streams TTS (#930, docs/model-support.md section 45.3): `kyutai/tts-1.6b-en_fr` folders (moshi package layout, `model_type` `tts`) import through
  `MoshiImporter` as `speech-synthesis` models (`ISpeechSynthesizer`): conditioners (the voice by cross-attention, the distilled CFG value and the control condition
  summed into the input), the second text stream, the depformer's weight schedule and low-rank embeddings. Voices are kyutai/tts-voices' embeddings placed in the
  release folder's `voices/`; `SpeechSynthesisOptions.GuidanceScale` picks the CFG value (1 to 4 in steps of 0.5, default 2).

Kyutai delayed-streams STT (#875, docs/model-support.md section 45.1): `kyutai/stt-1b-en_fr` / `kyutai/stt-2.6b-en` folders (moshi package layout with its
  `config.json`) import through `MoshiImporter` as `speech-recognition` models: streaming-trained transcription with word timestamps (`ISpeechRecognizer`).
  `MoshiImporter` reads the package's `config.json` hyper-parameters where a release has one.

Speech to speech: Moshi (#21, docs/model-support.md section 45): new task kind `speech-to-speech` (`ModelKinds.SpeechToSpeech`) with the client
  `ISpeechConversation` (`RespondAsync` over a recording, `ConverseAsync` over streamed input buffers; `SpeechConversationOptions`, `SpeechConversationResult`,
  `SpeechConversationUpdate`, `SpeechConversationText`). Kyutai's `kyutai/moshiko-pytorch-bf16` folder (moshi package layout) imports as `moshi` (`MoshiImporter`):
  full-duplex conversation, the model's audio and its text on the input's timeline; in the verified catalog (section 3.1 of compatible-models.md).

Studio: Converse page (#871, docs/studio.md "Converse"): *Audio* → *Converse* talks to a speech-to-speech model (Moshi) live from the microphone (its audio
  played and its words shown as they arrive, a warning when the device falls behind real time) or answers a clip; the reply saves as WAV with its text.
  Discover lists `moshi`-library repositories under the new `ModelTask.SpeechToSpeech` (Sharplight.Hub; declared after `Other`, `ModelTasks.All` lists it
  after `TextToSpeech`).

Hunyuan3D-2mv and 2.1 (#457, docs/model-support.md section 43): the importer takes `DinoImageEncoderMV` (2mv: 1 to 4 views, front / left / back / right)
  and 2.1's `HunYuanDiTPlain` denoiser (skips, MoE layers) with its GELU DINOv2-large. New `ObjectSide`, `MeshGenerationRequest.Sides` and
  `ForegroundAlphas` (`ViewAlpha(index)`), `ShapeDiffusionGraphs.ViewsDimension` / `ViewCountKey`. Studio's 3D page sends further views of a multi-view
  shape model as the object's sides and keeps its mesh settings.

CLI image prompts with string-only chat templates (#779): `sharplight <gguf> --image F` (chat and `--trace`) failed with "unsupported operand
  type(s) for +: 'str' and 'list'" on templates that take string content only (Qwen2 chatml of MiniCPM-o 2.6 / MiniCPM-V 2.6, InternVL3); the
  image placeholder now goes into the text, as the serving path does (#136).

CogVideoX image-to-video and CogVideoX 1.5 (#765, docs/model-support.md section 18): THUDM/CogVideoX-5b-I2V, CogVideoX1.5-5B and
  CogVideoX1.5-5B-I2V diffusers folders load as `cogvideox` models (I2V ones require `VideoGenerationRequest.Image`). New video config keys
  `VideoConfigKeys.ImageLatentConcat` (the start image's VAE latents appended as channels) and `VideoConfigKeys.TemporalPatchSize` (latent
  frames rounded up to whole temporal patches, the leading extra frames dropped before decoding); `VideoGenerationOptions.InitialNoise`
  of a 1.5 model holds the rounded-up frame count.

Mochi 1 text-to-video (#764, docs/model-support.md section 18): genmo/mochi-1-preview diffusers folders load as `video-generation` models
  (architecture `mochi`, public `MochiAdapter`); flow schedules take the timestep spacing `linear_quadratic` (Mochi's levels). Diffusers folders
  that hold `.bf16` / `.fp16` variant shards beside the plain ones now read only the plain ones.

Pocket TTS from llama.cpp's GGUF pair (#737, docs/model-support.md 12.4): the `pockettts` text GGUF and its `pockettts_gen` mmproj load as one
  speech-synthesis model (the projector is found beside the text GGUF, or passed as auxiliary `mmproj`; `sharplight-speak --mmproj`). The voices are
  the converter's prompt frames (attachments `voice-frames/{name}.f32`), prompted before the text. Qwen3-TTS's GGUF pair follows in #821.

Gemma 4 tool calls in `SharplightChatClient` (#733, docs/extensions-ai.md): with a Gemma 4 chat template and the default tool-call markers, the
  Microsoft.Extensions.AI client parses `<|tool_call>call:NAME{...}<tool_call|>` into `FunctionCallContent` (new public `Gemma4ToolCallParser`), and a
  call started inside the thought channel ends the reasoning, as the serving path does since #703.

C API, restart required after a device loss (#757, docs/c-api.md "Device loss"): `sharplight_engine_restart_required` →
  `sharplight_restart_required` (`restart_required`, `device_id`, `reason`) tells a host after `SHARPLIGHT_ERROR_DEVICE_LOST` whether to load
  the model again or restart the process (`ModelHost.RestartRequired`, #744). Additive: the status enum and ABI 1 are unchanged.

Mistral Large 4 image input (#927, docs/model-support.md `mistral-large4` row): the release's Pixtral tower and projector (native `vision_encoder.*`,
  `pre_mm_projector_norm`, `patch_merger`, `vision_language_adapter`, or transformers' `model.vision_tower.*` / `model.multi_modal_projector.*`) now
  import onto the `latent_decoder` instead of being skipped (also from a params.json-only folder), the same tower as llama.cpp's `--mistral-format
  --mmproj`; the GGUF target loads that mmproj too.

Mistral Large 4 targets from Hugging Face (#877, docs/model-support.md `mistral-large4` row): the HF importer maps transformers' `mistral_large4`
  (`MistralLarge4ForConditionalGeneration`) onto the latent decoder, in transformers' tensor names and in the release's layout (config.json naming
  Mistral's `consolidated-*.safetensors`, whose block-FP8 scales `X.qscale_weight` are now read like `weight_scale_inv`); the Pixtral tower and the
  `mtp_dspark.*` drafter tensors are skipped, so a release folder opens as the target and its `params.json` as the drafter (#814).

Mistral Large 4's DSpark drafter in Mistral's own form (#814, docs/model-support.md `dflash` row): the HF importer reads `params.json` (`mtp.dspark`)
  and the `mtp_dspark.*` tensors of the `consolidated-*.safetensors` shards as the `draft` source (give the release folder's `params.json`, or a
  folder without `config.json`), the same description as llama.cpp's `--mistral-format --dspark` GGUF. Folders with both a transformers and a
  consolidated export now always read the transformers shards (the consolidated index sorted first before).

DSpark drafters with Mistral Large 4's backbone (#740, docs/model-support.md `dflash` row): llama.cpp `dflash` GGUFs with
  `attention.kv_lora_rank` (`conversion/mistral4.py --dspark`) load as the `draft` source: latent-attention stages (`LatentAttention`, absorbed,
  one latent cache per layer, non-causal), interleaved rope with YaRN, the anchor-widened sliding window, the gated Markov head and the
  soft cap before the Markov bias.

DSpark drafters with DeepSeek-V4 / V4.1 backbones (#813, docs/model-support.md `dflash` row): llama.cpp `dflash` GGUFs with
  `hyper_connection.count` (`conversion/deepseek41.py`, `DeepseekV4DSparkModel`) load as the `draft` source: hyper-connection streams
  (Sinkhorn mixing; V4.1 single-pass), DeepSeek-V4 attention with one K = V cache row per position, sinks and grouped output, routed experts
  with a shared expert and clamped SwiGLU, the plain Markov head and the confidence head. Block drafters with DSpark's block-uniform window
  now keep the anchor's window when they draft fewer rows than the trained block (`WellKnown.DraftBlockWindowRows`).

Per-row sliding windows for DSpark's DeepSeek-V4 drafter (#888): bidirectional `CachedAttention` takes `row_window` (the window counts back
  from each row's own position, later rows of its run stay visible: llama.cpp's standard sliding-window mask of a non-causal batch) on the CPU,
  CUDA, Vulkan and Metal; V4 drafters use it instead of the anchor's block-uniform window, which V4.1 keeps.

Metal free memory without opening the GPU (#684): `MetalProvider.QueryMemory` reports the GPU's working set less this process's allocations,
  bounded by the Mac's free memory (`vm_stat`'s free + inactive + purgeable pages). So hosting's fit planning (`FitMemoryMode.Available`) and the
  C API's device list (`free_memory_is_exact`) see what other applications leave free instead of the installed memory.

Mask2Former instance and panoptic segmentation (#723, docs/model-support.md section 14): `IUniversalSegmenter` (an `ISemanticSegmenter` and
  `IObjectDetector`) with `SegmentInstancesAsync` (objects with masks, as transformers' `post_process_instance_segmentation`) and
  `SegmentPanopticAsync` → `PanopticSegmentation` / `PanopticSegment` (`PanopticSegmentationOptions`, as `post_process_panoptic_segmentation`);
  graph `segment_queries` (`WellKnown.SegmentQueriesGraph`, `MaskLogitsOutput`). Studio's Vision page: *Output* (classes / instances / panoptic)
  for such models, and Detect mode draws instance masks.

Model recommendation in Sharplight.Hosting (#662, docs/hosting.md "Recommending a model for a machine"): the UI-independent part of
  Studio's welcome flow and fit estimates is public in `Sharplight.Hosting.Recommendation` (`MachineDevice`, `MachineProfile.Describe` /
  `FreeDiskSpace`, `ModelRecommender` with `RecommendationPreferences` / `RecommendationRole` / `ModelCandidate` → `ModelRecommendation` /
  `RecommendedModel`) and `Sharplight.Hosting.Fit` (`FootprintEstimate`, `ContextSizer`, `FitAdvice`), on provider-neutral device figures;
  Studio uses it.
  Fit suggestions (#742): `Sharplight.Hosting.Fit.FitSuggestions` (with `FitDevice`, `FitSettings`, `FitChange` / `FitChangeKind`,
  `ContextFit`) finds the changes that make a model fit (CPU offload, experts on disk, shorter context, smaller KV cache, fewer slots, split
  over the GPUs) and the longest contexts that fit, from a caller-supplied footprint estimator; Studio's `FitAdvisor` adapts it.

CogVideoX text-to-video (#19, docs/model-support.md section 18): CogVideoX 2B / 5B diffusers folders load as `video-generation` models
  (architecture `cogvideox`); new sampler names `Samplers.CogVideoXDdim` / `CogVideoXDpm` (`Samplers.CogVideoX`), config keys
  `DiffusionConfigKeys.SnrShiftScale` and `VideoConfigKeys.DecodeChunkFrames`; T5 tokenizers shipped as a bare `spiece.model` load
  without a tokenizer.json.

Android Vulkan profiles (#710, docs/android.md "Vulkan mobile profiles"): `VulkanProvider` implements `IKnownDeviceCatalog` with Android GPU
  capability classes (`vulkan:android-adreno`, `-adreno-wave128`, `-mali`, `-xclipse`, `-powervr`; optional features fp16 / int_dot /
  subgroup_size_control), so `sharplight-convert precompile --profile vulkan:android-mali` builds SPIR-V for them without a phone. Devices with
  16 KiB of shared memory no longer get the SIMT gemm tiles that don't fit. A per-driver workaround table (`SHARPLIGHT_VK_WORKAROUNDS=0` off),
  empty for now; devices list applied entries in the `driver_workarounds` capability.

Restart signal after an unrecoverable device loss (#744, docs/hosting.md "Devices and placement"): `DeviceLostException.RequiresRestart`
  (set by CUDA when the driver refuses the GPU for the rest of the process), `ModelHost.RestartRequired`, `HostStatus.RestartRequired` /
  `RestartReason`, `DeviceStatus.RestartRequired`; `/health/live`, `/health/ready` and `/health` answer 503 `restart_required`, metric
  `sharplight_restart_required`; optional exit `restartExitCode` / `serve --restart-exit-code`.

Read-only buffers, second pass (#371, docs/code-style.md "Public API conventions", breaking; old → new in docs/migration.md "0.5 → 0.6"):
  the remaining public arrays on requests and results are read-only: `ImageInput.Rgb`, `ProcessedImage.Planes`, `ImageData.Bytes`,
  `DecodedImage.Pixels`, `TimeSeriesColumn.Values`, `AudioLatents.Values`, `EncodedMedia.Embeddings`, `SparseVector.Indices` / `Values`,
  `SpanPrompt.Tokens`, `GenerationRequest.PromptTokens` / `PromptPositions` / `PromptLookahead` / `PromptMediaWeights`,
  `CompletionRequest.PromptTokens` and `VoiceTensor.Data` are `ReadOnlyMemory<T>` (arrays still convert without a copy; optional ones are
  empty instead of `null`), `VoiceTensor.Shape` and `HistogramSnapshot.UpperBounds` / `Counts` are `IReadOnlyList<T>`. Configuration
  records (`*HyperParameters`) and engine plumbing (`HostTensor`, `TensorRef`, ...) keep arrays.

## 0.5 (never published)

`release/v0.5` was cut (2026-12-02) but never published on nuget.org; its content ships in 0.6.

NativeAOT-capable libraries and CLI, the C API, a failed or
lost device never looks like an answer, cancellable loads, plan-fit and precompile APIs, packages that rebuild their graphs, and everything
of 0.4. Details, numbers, breaking changes since 0.3.3 and known issues: [docs/release-notes/v0.5.md](docs/release-notes/v0.5.md); every
break old → new: [docs/migration.md](docs/migration.md) ("0.3 → 0.4" and "0.4 → 0.5"). The entries below list the API changes since 0.4.

Whisper word timestamps and temperature fallback (#14, docs/model-support.md section 13 "STT quality features"):
  `TimestampGranularity.Word` fills `TranscriptionSegment.Words` for Whisper as the original Whisper does (cross-attention of the alignment
  heads through the decoder component's new `align` graph, `WellKnown.AlignGraph` / `AlignmentScoresOutput`, `SpeechKeys.AlignmentHeads`;
  dynamic time warping on the host), word times identical to openai-whisper's on the tested models; new
  `SpeechRecognitionOptions.TemperatureFallback` (`TemperatureFallbackOptions`, off by default). Studio's Transcribe page has *Words*
  timestamps, *Retry failed windows* and a *Subtitles* preset; its WebVTT export carries word times. Packages converted earlier have no `align`
  graph (no words) until converted again or rebuilt.

Known Apple GPU families (#252): `MetalProvider` implements `IKnownDeviceCatalog` (`metal:apple7` = M1 .. `metal:apple10` = M5 / M6,
  `KnownDeviceOptions.Driver` = macOS version), so `sharplight-convert precompile --profile metal:apple7` and Studio's *Precompile for other
  devices…* build Metal code without an exported profile or a Mac; one set serves every Apple-silicon Mac (the families share one code tier).

Packages stay readable when an artifact set cannot be decoded (#689, docs/model-format.md "Extending the format"): a set in a newer ARTS
  format or with a damaged directory used to make the whole package fail to open; it is now skipped at load and listed in the new
  `PackageInfo.UnreadableArtifactSets` (`UnreadableArtifactSetInfo`: id, reason, the provider / tier / kind its id names; printed by
  `sharplight-convert info`). `Compact` / `AddArtifacts` keep it, `Strip` / `RemoveArtifactSets` can remove it, conversions leave it behind.

Stale artifacts and load statistics outside Core (#686): Studio's package inspector checks the stored artifact sets on this machine's
  devices (*Artifacts* → *Check on this machine*: used / stale with the differing keys / other device, what a load compiles) and prunes
  the stale ones (optionally compacting); hosting's model status has the loaded model's `LoadStatistics` (`HostedModelStatus.LoadStatistics`,
  new virtual `LoadedModel.LoadStatistics`); the C API has `sharplight_model_get_load_statistics` / `sharplight_load_statistics`.

NativeAOT (#628, #631, #633, #657, docs/native-aot.md): every library under `src/` (Sharplight.AspNetCore included) builds without trim
  or AOT warnings, so applications publish with `PublishAot=true` and serve models over the OpenAI and Anthropic endpoints; the `sharplight`
  CLI publishes with NativeAOT; the Sharplight.Cpu package sets `IlcInstructionSet=x86-64-v3` for every consumer (buildTransitive); CI
  publishes an AOT host and loads and queries a model with it on linux-x64 and osx-arm64 (Metal and CPU, hardened runtime).

API compatibility check (#658): `dotnet pack` validates every package against the last version on nuget.org (SDK package validation,
  `api/ApiCompat.props`, parameter names included) and fails on a break that `api/suppressions/<PackageId>.xml` does not list; CI checks
  that docs/migration.md describes each listed break (`tools/api-compat/check.py`). docs/migration.md lists the breaks of 0.3 → 0.4 and
  0.4 → 0.5 from an API diff of the packages. Bug reports: GitHub issue form (`.github/ISSUE_TEMPLATE/bug_report.yml`).

`sharplight --save` stores Metal metallibs too (#670): new `IExecutionProvider.CompletePortableCodeAsync` (default member, returns the code
  unchanged) completes a load's recorded portable code like the portable stage would, and `CompilationArtifacts.CompletePortableCodeAsync(providers)`
  records the additions; Metal adds a metallib per kernel where the Metal toolchain is installed.

MoltenVK is an opt-in on macOS (#661, packaging change): `Sharplight.Vulkan` no longer brings `Sharplight.Vulkan.MoltenVK` into in-repo builds,
  so the CLI, Studio (`.app`, Velopack package) and samples ship Metal + CPU without the 11 MB `libMoltenVK.dylib`. Mac apps that use the Vulkan
  provider add the `Sharplight.Vulkan.MoltenVK` package (in this repository: `SharplightBundleMoltenVK=true`, docs/macos.md). Without it the
  provider reports itself unavailable on macOS with that advice instead of a loader error.

`/health/ready` means resident (#643, behavior change): it answers 200 only while a model is loaded; a lazy model that has not loaded yet
  or was unloaded when idle answers 503 `not_loaded` (`loading` during a load). Requests still load lazy models. The body lists every model
  (`id`, `kind`, `state`, `resident`); `?model=a,b` (or repeated `model=`) asks for those models (all resident; 404 `unknown_model` for
  unknown names). An orchestrator that routes only to ready instances never triggers a lazy load: load the model (`/admin/models/{name}/load`,
  not lazy) or set the new `SharplightServerOptions.ReadyWhenModelsLoadable` for the old rule.

Packages rebuild their graphs from their stored weights and metadata (#654, docs/model-format.md "Rebuilding packages", "Compatibility
  promise"): packages now store a build record (new optional BILD section; older readers skip it). `LlmLoadOptions.KvCacheType` is honoured
  for packages (it used to be ignored silently): a type other than the package's (f16 excepted) rebuilds the graphs, and the load fails with
  the reason when the package cannot be rebuilt. New `AdapterOptions.PackageGraphs` (`Auto` / `Stored` / `Rebuild`), `RequireKvCacheType`,
  `ArchitectureCatalog.Rebuild`, `ModelDefinition.BuildRecord`, `DefinitionInfo.BuildRecord`, `PackageRebuilder` and
  `sharplight-convert rebuild [--kv-type] [--ctx]`. Packages of an older builder revision are rebuilt at load (0.05-0.2 s, benchmarks §291).
  `sharplight-convert convert x.slm` keeps the source package's KV cache type unless `--kv-type` is given.

C API, foundation (#649, docs/c-api.md): `src/Sharplight.Native`, a NativeAOT shared library with `sharplight.h` (engine, devices, logging, errors,
  ABI number). New `DeviceOptions.Storage`: devices opened by `DeviceInventory` keep their caches in the layout registered with
  `AddSharplightStorage`, and a layout made with `StorageLayout.Create` is not relocated by `SHARPLIGHT_COMPILATION_CACHE`. New
  `DeviceInventory.ChooseAuto` and `DeviceLostException` (Vulkan submissions and waits; was `VkException`).

C API, chat requests (#664, docs/c-api.md "Chat requests"): `sharplight_model_chat` (messages through the chat template, `json_schema` by
  grammar with a switchable prompt hint, reasoning off, explicit sampling with documented defaults, usage with cached tokens and engine
  timings, per-request cancellation, streaming text callback; concurrent calls batch on the model's slots) and `sharplight_model_warm_up`.
  New in .NET: `ModelService.WarmUpAsync(ChatRequest)` prefills the shared prompt prefix (system message + schema hint) into the prefix
  cache without an answer (`ChatWarmUpResult`); `ChatChoice.Timings`. A JSON schema with a value of the wrong kind (`"type": 17`) is now an
  `invalid_request` instead of an internal error.

C API, distribution (#665, docs/c-api.md "Distribution"): release assets `sharplight-c-<version>-<rid>` (`include/`, `lib/` with Slang,
  licenses; symbols separately) and the NuGet package `Sharplight.Native` (`runtimes/<rid>/native/`) for linux-x64, osx-arm64 (Metal + CPU,
  no MoltenVK, hardened runtime without `allow-jit`) and win-x64, each built and smoke-tested from C on its own runner (`c-api.yml`); a Rust
  and a C sample in `samples/c-api`.

A failed generation never looks like an answer (#660): logits without a finite value (NaN after a device failure) end the request with an error
  (`InvalidLogitsException`; the sampling kernel reports token -1) instead of a token chosen from the output constraint's forbidden ones, which could
  be an end token (an empty or short "stop" with HTTP 200). After a failed step the engine drops idle contexts and the published KV blocks
  (`IBatchDecoder.DropPublishedKv`); a failing admission ends its request. OpenAI streams and `ServingChatClient` report a generation cut by a shutdown
  as an error (was "stop"). New `DeviceExecutionException`; Metal checks every command buffer of an execution. Hosted chat models log failed,
  timed-out and empty requests.

Lost devices (#668): `DeviceLostException` now also comes from Metal (device removed, GPU access revoked), CUDA (results that leave the context
  unusable: 46, 214, 700, 702, 714-719, 999; was `CudaException`, which stays inside) and every Vulkan device call that can report
  `VK_ERROR_DEVICE_LOST`. The engine ends running and waiting requests with it (new `GenerationChunk.Failure` / `GenerationResult.Failure` /
  `ChatEvent.Failure` / `ChatChoice.Failure`), sets `InferenceEngine.DeviceLost` and rejects new requests with it; `ModelHost` unloads such a
  model and reloads it on the next request after `ModelHostOptions.DeviceLost` (hosting: `DeviceInventory.Retire` → new `DevicePool.Retire`) has
  retired the device. HTTP answers 503 for it (`device_lost`), `ServingChatClient` throws it.
  `ModelService.WarmUpAsync` throws it too (was `EngineException` "engine_error", #691), so the C API's `sharplight_model_chat` and
  `sharplight_model_warm_up` both return `SHARPLIGHT_ERROR_DEVICE_LOST` for a lost device.

Token ids outside the embedding table are rejected (#611): `InferenceSession.Process`, `IBatchDecoder.Step` (multi-sequence decoder) and the
  packed embed / classify runner throw `ArgumentOutOfRangeException` (id and vocabulary size in the message) before anything runs; the engine
  checks prompts against the new `IBatchDecoder.EmbeddingRows` / `InferenceSession.EmbeddingRows` too (`invalid_request`, HTTP 400). Such ids
  used to make the GPU embedding gather read past the table (CUDA error 700 that can take other models' context with it).

Gemma 3n from Hugging Face checkpoints (#614): ids past the per-layer embedding table (262144 of 262400) read its row 0 as in transformers.

Page images for visual retrieval (#528, ColPali / ColQwen2):

- `/v1/embeddings` and `/v1/multi-vector` take `{"image": "<data URL or base64>"}` items (and `{"text": ...}`) for `IVisualDocumentEmbedder` models
  (`RetrievalModels.MaxImageInputs`, `MaxImagePixels`); other models answer 400. Sharplight.AspNetCore now references Sharplight.ImageCodecs.
- Studio's Search page indexes the image files of a folder with such a model.
- Catalog kind `multi-vector-embedding`; entries `colpali-v1.3` and `colqwen2-v1.0`.

ColQwen2.5 (#529): `colqwen2` checkpoints with a Qwen2.5-VL `vlm_config` are verified (vidore/colqwen2.5-v0.2 merged into a transformers folder,
  e.g. Sahil-Kabir/colqwen2.5-v0.2-hf; `Fixtures/merge_colqwen_adapter.py` merges colpali-engine LoRA releases).

ColModernVBERT (#560): Hugging Face import of `colmodernvbert` and of the sentence-transformers release (ModernVBERT/colmodernvbert-merged,
  `modernvbert`); canonical keys `late_interaction.document_suffix` and `decoder.embedding_norm.media`.

Visual late interaction (#221, ColPali / ColQwen2):

- Hugging Face import of `colpali` and `colqwen2`; new `IVisualDocumentEmbedder : IMultiVectorEmbedder` (`EmbedImagesAsync(images)`), created for
  such models wherever an `IMultiVectorEmbedder` is.

Per-token detokenization of ▁ vocabularies with a dummy space prefix (#524):

- `--trace` streams its text through `StreamingDecoder`, and `--logits` and serving logprobs render a token's own text
  (`TokenBytes`, " Paris") instead of `Decode([id])`, which dropped every token's space ("Paris.ThecapitalofGermany…").

Act-order Marlin and AWQ exllama checkpoints (#184):

- Hugging Face import of GPTQ-Marlin repacks with act-order (`desc_act`, `g_idx_sort_indices`), kept as `q4z_*` / `q8z_*` with the input
  gathered in sorted order, and of AutoAWQ `version exllama` checkpoints (GEMM layout, or the ExLlama post-init repack).

torchao int4 and intx checkpoints (#185, #523):

- Hugging Face import of `Int4WeightOnlyConfig` (`plain`, `tile_packed_to_4d`), `Float8DynamicActivationInt4WeightConfig` (`plain`),
  `IntxWeightOnlyConfig` and `Int8DynamicActivationIntxWeightConfig` safetensors, per-module configs (`FqnToConfig`) and AWQ pre-scales.
- CPU-packed int4 (`Int4WeightOnlyOpaqueTensorConfig`, AMD's `*-w4a16-asym-torchao-*`); the packing CPU's nibble order is found from the codes.

Feature toggles in the tools and over segment workers (#494):

- `--toggle NAME=VALUE` (CLI, AgentHost, bench tools), Studio's engine toggles, `FeatureToggles.IsValidName` / `ParseAssignment`;
  `FeatureToggles.Apply` sets all toggles or none.
- Multi-node: coordinators send the toggles they set from code to their segment workers (`SegmentWorkerOptions.AcceptFeatureToggles`, default
  true). The segment protocol is version 4; coordinator and segment workers must run the same release.

3D model defaults (#458):

- `MeshGeneratorCapabilities.DefaultSteps` / `DefaultGuidanceScale` / `DefaultResolution` (new last constructor parameters, default null: source
  compatible, binary breaking); TripoSR reports its built grid resolution. Studio's 3D page takes its Steps / Guidance / Detail defaults and presets
  from them instead of always sending 30 / 5 / 256.

Multi-view 3D reconstruction (#229, VGGT):

- `MeshGenerationRequest.Images` (several views; `Views` gives the views a request carries), `MeshGeneratorCapabilities.MaxImages` (new last
  constructor parameter, default 1: source compatible, binary breaking), `MeshGenerationOptions.ConfidencePercentile` / `PointSource` / `ViewFit`.
- New `ISceneReconstructor : IMeshGenerator` (`ReconstructAsync` → `SceneReconstruction` with per-view `ReconstructedView` maps and `CameraParameters`),
  `ReconstructionPointSource`, `ViewFit`, `ReconstructionGraphs`; architecture `vggt` (`VggtAdapter`, HF import of `facebook/VGGT-1B`).

Image-to-mesh diffusion (#228, Hunyuan3D 2.0 / 2mini):

- New architecture `hunyuan3d` (`Hunyuan3DAdapter`), `Hunyuan3DImporter` (registered by `AddHuggingFaceImporter()`: `hunyuan3d-dit-*` folders,
  safetensors or ckpt) and `ShapeDiffusionGraphs`; `IMeshGenerator` with `Denoises` (steps, guidance, seed).

Default devices (#407):

- Without an explicit choice discrete GPUs come before integrated ones (new `DevicePreference`): the CLI and samples without `--device`,
  hosting's `auto` (an integrated GPU only when no discrete one could hold the model), Studio's default device. Explicit indices and ids
  keep the provider's order. New device specifications `gpu` (`DeviceSpecifications.Gpu`) and a provider name (`vulkan`).
- `DevicePool.Open(catalog, providerName, index)`: `index` is `int?`, null (the default) opens the provider's preferred device instead of the
  first listed one (binary breaking).

## 0.4 (never published)

`release/v0.4` was cut (2026-11-29) but never published on nuget.org; its content ships in 0.6 (through 0.5, also never published).

Metal and Arm64 CPU performance, CUDA int8 prompt GEMMs on Ada and Blackwell, many new model architectures and vision towers, time
series, 3D, retrieval and classification task kinds, `sharplight-convert quantize` / `imatrix` / `optimize`, and an API consistency pass.
Details, numbers, breaking changes and known issues: [docs/release-notes/v0.4.md](docs/release-notes/v0.4.md). The entries below list every API change.

Cancellation tokens (#361, breaking for callers that pass the token by name):

- Public Serving / Hosting members (`InferenceEngine`, `ModelService`, `ChatRun`, `GenerationHandle`, `ModelHost`, `SharedWeightLease`,
  `IHostedModelLoader`) name their token `cancellationToken` (was `ct`); `IHostedModelLoader.Prepare` and `SharedWeightLease.WaitFilled`
  default it (`= default`).

No process-wide settable state (#362, breaking where noted):

- Breaking: `GraphLowerer.MmqFormats`, `MmqLargeOnlyFormats` and `PreferWorkgroupMatrixGemm` (public static setters) are gone; set them per
  compilation with `CompileOptions.MatMulKernels` (new `MatMulKernelOptions`: `Int8GemmFormats`, `Int8GemmLargeOnlyFormats`,
  `PreferWorkgroupMatrixGemm`; null keeps the tuned defaults and the `SHARPLIGHT_MMQ` / `SHARPLIGHT_GEMM_NV2` switches).
- Public static arrays and sets are read-only (`IReadOnlyList<T>` / `FrozenSet<T>`) or internal: the `StandardOps` name lists,
  `OnnxFold.Ops`, `OrpheusAdapter.DefaultVoices`, `ByteEncoding.ByteToChar`, `FfmpegContainers.All`, `FfmpegCodecs.Hardware`,
  `FfmpegLoader.Libraries`, `CosyVoiceSpecialTokens.All`, `CocoLabels.Names`, `FrameDecodingSettings.Decodings`.
- Multi-node: the segment protocol is version 3 (it carries `CompileOptions.MatMulKernels`); coordinator and segment workers must run
  the same release.

API consistency (#360, breaking for callers of the renamed types):

- Execution providers are all `<Name>Provider`: `CpuExecutionProvider` → `CpuProvider`, `RemoteExecutionProvider` → `RemoteProvider`
  (like `VulkanProvider`, `CudaProvider`, `MetalProvider` and `AddCpuProvider()`).
- Task options and results follow `<Task>Options` / `<Task>Result`: `SegmentationOptions` → `ImageSegmentationOptions` (`IImageSegmenter`),
  `VoiceActivityOptions` → `VoiceActivityDetectionOptions`, `RerankOptions` → `TextRerankingOptions`, `RerankResult` → `TextRerankingResult`.
- `AddSharplightImageGenerator` / `AddSharplightTimeSeriesForecaster` (Sharplight.AspNetCore) moved to
  `SharplightServerServiceCollectionExtensions` in the `Microsoft.Extensions.DependencyInjection` namespace like the other registrations,
  and reject an empty `name`; requests to one image generator are serialized per `ImageModels` registration instead of a process-wide table.
- `SeedVrImporterServiceCollectionExtensions` → `SeedVrServiceCollectionExtensions`; `FeedFormatException` and
  `FeedVerificationException` are sealed.

Options shapes and registrations (#363, breaking where noted):

- Per-call options are immutable records: `CompileOptions`, `PrecompileOptions`, `LoweringOptions`, `PlacementOptions`,
  `ChatOutputParserOptions` and `GrammarConstraintOptions` (were init-only classes; copy them with `with`), and `DocumentReaderOptions`,
  `AudioStreamOptions` and `AudioEncodeOptions` (were settable classes; breaking: set them in the initializer or with `with`).
  `DocumentReaderOptions.SkippedLabels` / `TaskByLabel` are `IReadOnlySet<string>` / `IReadOnlyDictionary<string, string>` with `init`.
- Bindable options are classes with settable properties: `EngineOptions`, `ModelHostOptions`, `ModelServiceOptions` and `ChatModelOptions`
  (were records; breaking: `with` no longer compiles, set the properties instead). `AdapterOptions.Dimensions` is settable.
- Registrations are idempotent: `AddSharplightServer` registers one `SharplightServerContext` and one engine lifetime service (the first
  call's model or host is served, later calls add their `configure`); the Extensions.AI adapters (`AddSharplightSpeechToTextClient`,
  `AddSharplightTextToSpeechClient`, `AddSharplightImageGenerator`) use `TryAdd*`; `AddSharplightAudio` uses `TryAddSingleton`.
- New `configure` overloads: `AddCpuProvider(Action<CpuProviderOptions>?)` with the new `CpuProviderOptions` (`Threads`: the kernels' degree of
  parallelism set when the device opens), `AddOnnxImporter(Action<OnnxImportOptions>?)` (the importer opens every model with them; new
  `OnnxImporter(OnnxImportOptions)` constructor), and `AddSharplightSpeechRecognizer` / `AddSharplightSpeechSynthesizer`
  (Sharplight.AspNetCore) take `string? name = null` (default: the model's name) and `Action<AudioModels>? configure = null` like the
  retrieval and classification registrations.
- Breaking: the Sharplight.AspNetCore `AddSharplightImageGenerator` (serves `/v1/images/generations`) is now `AddSharplightImageGeneration`,
  so it no longer clashes with the Extensions.AI `AddSharplightImageGenerator` (the M.E.AI `IImageGenerator` adapter) when both packages are
  referenced.

Read-only buffers and task names (#364, breaking):

- Renamed: `GenerationOptions` → `TextGenerationOptions` (`ITextGenerator`), `EmbeddingResult` → `TextEmbeddingResult`,
  `MultiVectorResult` → `MultiVectorEmbeddingResult`.
- Large buffers on results and requests are `ReadOnlyMemory<T>` instead of arrays (arrays still convert implicitly and are not copied):
  `AudioBuffer.Samples`, `CodecCodes.Values`, `MultiVectorEmbedding.Values`, `TextEmbeddingResult.Vectors` (a list of them), `DepthMap.Values`,
  `SemanticSegmentation.Labels` / `Logits` / `Alpha`, `Mesh3D.Positions` / `Indices` / `Colors` / `Normals`, and the return values of
  `IImageEmbedder.EmbedImageAsync` / `EmbedTextAsync`, `IAudioEmbedder.EmbedAudioAsync` / `EmbedTextAsync` and
  `IVoiceActivityDetector.ComputeProbabilitiesAsync`. Read them through `.Span`.
- Optional buffers are empty instead of `null` when absent: `SemanticSegmentation.Logits` / `Alpha`, `Mesh3D.Colors` / `Normals`, and the
  explicit noise `ImageGenerationOptions.InitialNoise`, `VideoGenerationOptions.InitialNoise`, `VideoEnhancementOptions.InitialNoise` /
  `EncoderNoise`, `AudioGenerationOptions.InitialNoise` (was `ReadOnlyMemory<float>?`); check `.IsEmpty`.
- `TimeSeriesForecast.Mean`, `Quantiles` and `Quantile(level)` are `IReadOnlyList<float>` (use `Count`).

## 0.3

CUDA execution provider, LLM serving at vLLM's level, models larger than the GPU (experts in system memory or on disk), native FP8 / MXFP4 / NVFP4,
SeedVR2 video enhancement, 16-bit convolutions, a consistent task API across every model kind, and Studio for all of it. Details, numbers,
breaking changes and known issues: [docs/release-notes/v0.3.md](docs/release-notes/v0.3.md). The entries below list every API change.

Task API made consistent across model kinds (breaking for callers of the renamed members):

- Every task client has `services.Add<Client>(...)` registrations; new: `AddAudioCodec`, `AddVoiceActivityDetector`, `AddAudioEmbedder`,
  `AddAudioSeparator`, `AddAudioGenerator`, `AddMusicGenerator`, and `AddSemanticSegmenter((o, services) => ...)`.
- `IImageGenerator.Defaults`, `IVideoGenerator.Defaults`, `IVideoEnhancer.Defaults` replace `GetService(typeof(...Defaults))`.
- Per-request vision and audio options are immutable records like the other kinds (`with` instead of setting properties).
- Renamed: `UpscaleOptions` → `ImageUpscalingOptions`, `EmbedOptions` → `TextEmbeddingOptions`,
  `IVoiceActivityDetector.ProbabilitiesAsync` → `ComputeProbabilitiesAsync`.
- `IImageUpscaler.UpscaleAsync` takes progress as an `IProgress<double>` parameter (was `UpscaleOptions.Progress`).
- `TaskClientProvider.Create(Type, TaskModel)`, `TaskKindClients.ClientTypes`, `DeviceOptions.ResolveSubmissionBudgetMs` /
  `ResolveConcurrentWorkgroups` added.
- Removed performance A/B environment switches and the non-default code paths behind them (the defaults stay):
  `SHARPLIGHT_CUDA_PDL_SHARED`, `SHARPLIGHT_CUDA_PDL_TRIGGER`, `SHARPLIGHT_CPU_POOL`, `SHARPLIGHT_CPU_AFFINITY`,
  `SHARPLIGHT_CPU_CONV_PLAN`, `SHARPLIGHT_CPU_NO_SHIFTED_CONV`, `SHARPLIGHT_CPU_CL_CHUNKS`, `SHARPLIGHT_EXPERT_CACHE`,
  `SHARPLIGHT_STREAM_SELECTED_EXPERTS`, `SHARPLIGHT_STREAM_EXPERTS_MIN_ROWS`, `SHARPLIGHT_STREAM_BUFFERS`, `SHARPLIGHT_STREAM_RESIDENT`,
  `SHARPLIGHT_STREAM_REGISTER`, `SHARPLIGHT_SHARED_ARENA` (and `SharedArena<T>.Enabled`), `SHARPLIGHT_VK_TRANSFER_QUEUE`.
  `PlacementOptions.StreamExpertsMinRows` / `StreamBuffers` remain as options.

Task API round 2 (breaking):

- Text embeddings and reranking are task clients (kinds `text-embedding`, `text-reranking`): `ITextEmbedder.EmbedAsync` /
  `EmbedTokensAsync` (plus `Tokenize`) and `ITextReranker.RerankAsync` replace the synchronous `Embed` / `EmbedTokens` / `Score`;
  both derive from `ITaskClient` (`Metadata.ModelName` replaces `Name`). Register them with `services.AddTextEmbedder(...)` /
  `AddTextReranker(...)` or create them with `TaskClientProvider.Create<ITextEmbedder>(taskModel)`. Removed: `EmbeddingModel`,
  `Reranker`, `EmbeddingLoadOptions`, `RerankerLoadOptions` (pooling and normalization overrides are `TaskLoadOptions.Adapter.EmbeddingPooling`
  / `EmbeddingNormalize`; the load-time reranker kind and instruction are gone, `RerankOptions.Instruction` stays), and in
  Sharplight.Hosting `EmbeddingModelLoaderFactory`, `RerankerModelLoaderFactory`, `RetrievalModelLoader`, `EmbeddingModelInstance`,
  `RerankerModelInstance`, `IEmbeddingModel`, `IRerankerModel`: hosted `Embedding` / `Reranker` models load through `TaskModelLoader`
  and a lease is an `ITaskClientModel` (`FindClient<ITextEmbedder>()`); `TaskClientInstance` wraps clients created elsewhere.
  New: `TextEmbeddingLoadDefaults`, `TaskLoadOptions.HalfPrecisionMatrices`, `TaskKindClients.HostedKind`.
- `SharplightEmbeddingGenerator.Load` is removed; `AddSharplightEmbeddingGenerator(o => ...)` takes `TaskLoadOptions` and registers
  the embedder with `AddTextEmbedder`.
- Seeds are `long?` everywhere: `SamplingOptions.Seed`, `SamplingOptions.Seed` (LLM, speech, TTS), `AudioGenerationOptions.Seed`,
  `MusicGenerationOptions.Seed`. Seeds within the `int` range reproduce the output of earlier releases bit for bit.
- Audio and music generation follow the image / video shape: `GenerateAsync(request, options)` returns an `AudioGenerationResult`
  (audio and seed), `GenerateStreamingAsync(request, options)` yields `AudioGenerationUpdate(Step, TotalSteps, Result, Audio)`, and
  `IAudioGenerator.Defaults` (`AudioGenerationDefaults`) / `IMusicGenerator.Defaults` (`MusicGenerationDefaults`) replace
  `DefaultSteps`, `DefaultGuidanceScale` and `Supports*`. Steps, guidance, seed, shift, initial / step / decoder noise moved from
  `AudioGenerationRequest` to `AudioGenerationOptions`; guidance, greedy, temperature, top-k / top-p and seed moved from
  `MusicGenerationRequest` to `MusicGenerationOptions`. The `IProgress<(int Step, int Steps)>` parameters are gone.
- `VideoEnhancementUpdate` positional order is now `(Phase, Batch, TotalBatches, Result, Frames)`, like the image and video updates
  (counters, result, then previews / frames).

Reduced precision falls back to bf16 activations for graphs whose activations exceed f16's range (SDXL's VAE decoder: 11.2 → 67.8 dB
at the same speed): new `CompileOptions.ActivationPrecision`, `ActivationRangeProbe` / `ActivationRange` and
`TaskModel.CalibrateActivationPrecision` / `ActivationPrecisionOf`; the image generator calibrates its VAE graphs once.

Studio:

- Load options: "When the KV cache is full" (queue new requests, the default, or preempt the newest request and recompute it later;
  with two or more parallel slots) and the FP8 KV cache type (`f8e4m3_b32`, about half the memory of f16).

## 0.2 (first stable release)

Every model kind on one engine (text, speech recognition and synthesis, audio, vision, image and video generation), a verified-model
catalog, native audio and LGPL FFmpeg video I/O, Sharplight Studio pages for every kind, a native Metal provider (preview),
`Sharplight.Hosting` and multi-tenant serving seams, and the DI-based public API with the entry package `Sharplight`. Details, performance numbers, breaking changes since 0.1, known issues and license notes:
[docs/release-notes/v0.2.md](docs/release-notes/v0.2.md).

## 0.1.x (alpha)

Language models (GGUF, Hugging Face) and ONNX models on the CPU and Vulkan providers, the `.slm` package format, the
OpenAI/Anthropic-compatible server and Sharplight Studio (chat). Last alpha: `v0.1.22-alpha`.
