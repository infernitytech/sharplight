# LLM families and multimodal LLMs

Agent notes moved from CLAUDE.md (#1065). Architecture bring-up (tiny remote-code checkpoints, llama.cpp references), importer rules, vision towers (mmproj) of multimodal LLMs, header-only sizing. Coverage: docs/model-support.md, docs/bringup-brief.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

Note (#1947): BatchBench, SpecBench, `InferenceEngine`, `MultiSequenceDecoder`'s engine-side scheduling and the speculators named below moved to Sharplight Server with the batching engine; their notes now live in the sharplight-server repository (docs/ there). The kernel and graph facts here still apply to the open code.

- LLM architecture bring-up: tiny remote-code checkpoints come from `tests/Sharplight.Families.Tests/tools/mk_tiny_remote_code.py`
  (references: `hf_greedy_reference.py`); architectures llama.cpp added after the 8ca5a80 pin go in `LlamaCppAdditionsFamilyCases.cs`
  and docs/model-support.md section 26. A CPU-only build of llama.cpp HEAD (`cmake -B build -DGGML_CUDA=OFF`, target
  `llama-completion`) takes a few minutes and is the reference for architectures the pin lacks; fedora-blackwell has one in
  `~/scratch/llama.cpp-up` (#22). CPU references from a GPU build (CUDA / Vulkan release archives) need `-dev none` (or `--no-op-offload`):
  `-ngl 0` alone still runs the host weights' matrix products of batches of >= 32 tokens on the GPU (op offload), ~2e-3 off f32 (#1649). `llama-completion` refuses GGUFs whose tokenizer adds EOS (ZAYA1: `GGML_ASSERT(!add_eos)`, and a prompt
  ending in an EOG token stops at once); `llama-simple -m X -n N "prompt"` tokenizes like transformers (BOS and EOS added) and is the reference
  there, `--override-kv tokenizer.ggml.add_eos_token=bool:false` makes `llama-completion` usable for chat prompts. ZAYA1 tiny models come from
  `tools/mk_tiny_zaya1.py` (#82; transformers resets the skip expert's class bias to -1 on load). The pre-mainline fork's `zaya` GGUFs (80 blocks, #120) load through `ZayaGgufMapping`; tiny ones come from
  `tools/zaya1-gguf-to-zaya-fork.py <llama.cpp checkout> <zaya1.gguf> <out.gguf>`. Raon-1 mini tiny models come from
  `tools/mk_tiny_raon1.py` (#84; copies KRAFTON's remote code from `~/models/hf/Raon-1-mini`); llama.cpp b12798 refuses KRAFTON's official
  Raon-1-mini GGUFs (reasoning-effort steering tensors `ffn_effort_steer` it doesn't know), so compare on a copy without those tensors.
  Per-request reasoning effort (#124): graphs with `InputRole.SteeringScale` (per-row f32 factor) need it bound by every caller
  (`InferenceSession.SteeringScale`, `SequenceInput.SteeringScale`, default = `ReasoningEffortSteering.DefaultScale`); the engine folds a
  non-default factor into the request's `CacheSalt`. Effort references: `tools/raon1_effort_reference.py` (`Raon1EffortTests`).
  Raon-1 nano (#123): `TINY_VARIANT=nano tools/mk_tiny_raon1.py` (copies the remote code from `~/models/hf/Raon-1-nano`, writes a random MTP
  block to `mtp/`); its GGUF arch `raon1nano` only exists in KRAFTON's fork (github krafton-ai/llama.cpp, branch `raon-1-nano`; fedora-ws has a CPU
  build in `~/scratch/llama.cpp-raon`, convert with `PYTHONPATH=gguf-py python convert_hf_to_gguf.py --no-lazy`, lazy mode fails on torch 2.15).
  MTP reference drafts: `tools/raon1_nano_mtp_reference.py`. The real-model cases need `SHARPLIGHT_TEST_LARGE=1`.
  Architectures without a transformers class (Hy4-flash, #83): write the tiny checkpoint directly with the released tensor names
  (`tools/mk_tiny_hy_v4_flash.py`), convert it with `tools/convert_tiny_gguf.py <llama.cpp HEAD> <dir> <out.gguf>` and take greedy ids /
  logits from `tools/llamacpp_greedy.c` (built against HEAD's `libllama`; usage in the file); fedora-ws has a HEAD build in
  `~/scratch/llama.cpp-up` too (cmake from `uv tool install cmake`). llama.cpp's CPU `top_k` breaks exact score ties in no defined order:
  give tiny indexers enough heads that pools do not score exactly 0.
  Real-checkpoint greedy comparisons (#126): `sharplight <model> --chat -p ... --trace out.json` writes prompt ids, ids and per-step
  runner-up gaps plus the rendered prompt text (`text`), which `llamacpp_greedy <gguf> @prompt.txt N` reads back (env `LLAMA_GREEDY_CTX`,
  `LLAMA_GREEDY_NGL` for a GPU build, `LLAMA_GREEDY_THREADS`, `LLAMA_GREEDY_REPACK=0` keeps big GGUFs mapped on the CPU); fedora-blackwell
  has HEAD in `~/scratch/llama.cpp-up/build` (CPU) and `build-vk` (Vulkan) and AtomicChat's Hy4-flash IQ2 GGUF in `~/models/gguf/Hy4-flash-AD/`.
  Cuts of huge MoE releases (#85, Inkling-2-Small): `tools/truncate-hf-remote.py --select-layers 0-5,42-47 --layer-index REGEX=OFFSET` and
  `tools/truncate-gguf-remote.py --select-layers ... --experts E` keep chosen layers renumbered (so one cut covers every expert format of the
  release) and the first E experts. A quantized GGUF moves log-probabilities by more than the engine's error; compare it with transformers in
  float32 on exactly the file's weights (`tools/inkling2-gguf-to-hf.py` writes them as a checkpoint) rather than with the safetensors
  reference or llama.cpp's own (8-bit activation) numbers. `llamacpp_greedy.c` takes `f32` as 5th argument for an f32 KV cache.
  Community GGUFs can carry a fork converter's key names (unsloth Inkling 2: `qk_clip_threshold`, `d_rel`, ...): read them as fallbacks.
  DFlash drafters on real targets (#193): `SpeculativeDecodingTests.DflashDrafter_RealCheckpoint_*` with `SHARPLIGHT_TEST_DFLASH_TARGET` /
  `_DRAFTER` (GGUF file or HF folder), `SHARPLIGHT_TEST_PROVIDER=cuda` on 68a2a82ba96a, `-diagnostics` prints the acceptance. There:
  `~/models/gguf/Inkling-2-Mini-ggml/Inkling-2-Mini-IQ4_NL.gguf`, `~/models/hf/Inkling-2-Mini-DFlash2`, the DSpark GGUFs in
  `~/models/gguf/Inkling-2-Mini-dspark/`. llama.cpp HEAD (`~/scratch/llama.cpp-head`: `src/models/dflash*.cpp`, `dspark.cpp`,
  `conversion/qwen.py` DFlashModel / DSparkModel) is the reference for both drafter forms.
  DSpark (#512): `DflashDraftHead` with a Markov head (`WellKnown.DraftMarkovHead`; five more input columns, block rows carry the last
  observed position's taps); tiny drafter + Qwen3 target + numpy reference from `tools/mk_tiny_dspark.py` (needs `~/models/hf/Qwen3-0.6B`
  for the tokenizer and the llama.cpp checkout's converter), artifact `models/tiny-dspark-issue-512.tar.gz` (into `~/models`).
  #558: anchor sampling (`dflash.sample_from_anchor`, GGUF default true as llama.cpp; `WellKnown.DraftSampleFromAnchor`: the pending row drafts,
  n rows = n drafts), the confidence head (second logits column, `BlockDraftSpeculator.MinConfidence` / hosted `draftMinConfidence`) and d2t
  (the chain reads `markov.w1_draft.weight` = w1 at the draft tokens, added by both importers via `DflashDraftHead.MarkovDraftRows`);
  HF `Qwen3DSparkModel` / speculators `DSparkDraftModel` load through `DflashHfMapping` (`transformer_layer_config` is flattened by `HfConfig`).
  Tiny case `DSPARK_VARIANT=anchor tools/mk_tiny_dspark.py` (reuses the existing target), artifact `models/tiny-dspark-anchor-issue-558.tar.gz`.
  The tiny Qwen3 target's greedy text has sub-0.01 ties (one prompt's step 26: 1e-4), which GPU verification passes may flip (#879, RTX PRO 4500 CUDA):
  `Matches_NonSpeculativeDecoding` on a GPU compares a sequence only up to a flip to the plain run's runner-up below `GpuNearTie` (0.01); the CPU stays exact.
  Real checkpoints on 68a2a82ba96a: `~/models/hf/dspark-real/` and their Q8_0 GGUFs in `~/models/gguf/dspark-real/` (convert with
  `--target-model-dir ~/models/hf/Qwen3-0.6B`), target `~/models/gguf/Qwen3-8B/Qwen3-8B-Q8_0.gguf`.
  A CUDA build of that llama.cpp HEAD (bf062c6, `llama-speculative-simple`) is in `~/scratch/llama.cpp-head/build-cuda` (#741).
  #880: block drafters (DFlash / DSpark, not latent / hyper-connection) also have `WellKnown.DraftContextGraph` (`DflashDraftHead.BuildContext`:
  context K / V + cache writes only), compiled by `MultiSequenceDecoder.Create(contextGraph:)` in the draft model's state scope
  (`CompiledModel.StateScope` → shared cache buffers, ordered runs; single device only); `BlockDraftSpeculator` feeds runs of more than
  `ContextFeedRows` observed rows through `StepContext`. `SHARPLIGHT_DRAFT_CONTEXT=0` = old path. On fedora-blackwell the real checkpoints are in
  `~/models/{hf,gguf}/dspark-real/`, Qwen3-8B Q8_0 in `~/models/gguf/Qwen3-8B/`, a CUDA llama.cpp (15fcfc735) in `~/scratch/llama.cpp-up/build-cuda`
  (nvcc `~/.local/cuda-13.2`, `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15`, rpath to its lib64).
  #950: prompt chunks reach the context pass device to device (`ISpeculator.TryObserveOnDevice` → `MultiSequenceDecoder.TryStepContext` →
  `CompiledModel.TrySetInputFrom`, segments implementing `IDeviceInputCopySegment`: CUDA only so far; others fall back to the host read-back
  at the first chunk). `SHARPLIGHT_DRAFT_DEVICE_FEATURES=0` = host path. A speculator wrapper (tests' `RecordingSpeculator`) must forward
  `TryObserveOnDevice`, or the default `false` silently keeps the host path. On fedora-ws: `~/models/gguf/dspark_qwen3_8b_block7/` (Q8_0).
  #740: Mistral Large 4's DSpark backbone (`dflash.mla.*`, stages on `LatentAttention` with `causal: false`); tiny case
  `DSPARK_VARIANT=mistral4 tools/mk_tiny_dspark.py` (artifact `models/tiny-dspark-mistral4-issue-740.tar.gz`). Cross-check a numpy drafter
  reference against llama.cpp without writing C: `llama-server -m <target> -md <drafter> --spec-type draft-dspark --spec-draft-n-max 3 -ngl 0
  -ngld 0 --device none -devd none -v` logs every proposal's `draft candidate 0` per position (the Mac mini's b12774 build has it).
  #813: DSpark's DeepSeek-V4 / V4.1 backbone (`hyper_connection.count`; `DflashDraftHead.HyperConnectionStages`: `StreamHyperConnections`,
  `CompressedKvAttention` at ratio 0 with `causal: false` and one K = V cache row per position, `MoeBlock` with clamped SwiGLU; V4.1 =
  `hyper_connections.lagged_collapse`). DSpark windows count from the block's last row and are widened for full blocks; a speculator with
  shorter blocks trims them (`WellKnown.DraftBlockWindowRows`, `LlmModel.ShortenBlockWindows`). V4 (`graph_dsv4`) uses llama.cpp's per-row
  mask instead (#888): CachedAttention `row_window` (`StandardOps.RowWindowAttribute`, `DflashDraftHead.RowWindow`): a row's window counts
  from its own position (runs table: first position + row − first row), later rows of its run stay visible; CPU `AttentionOp`, attention.slang
  `ROW_WINDOW` in `main` / `decode` / `decode_combine` / `fa_mqa` (the native CUDA decode kernel and flash kernels don't take it; split plans
  get no `SingleRange`); `RowWindowAttentionTests` (Vulkan.Tests). Both tiny drafters' windows (10) are shorter than the test contexts (11-37).
  Tiny cases `DSPARK_VARIANT=dsv4|dsv41`, artifact `models/tiny-dspark-dsv4-issue-888.tar.gz` (#813's had window 64 on dsv4); their references report a
  quarter of the smallest expert-routing margin as the gap: f32 engines flip routing near-ties (margins ~0.01) that the float64 reference keeps.
  #890: deepseek-ai bundles these drafters into the target checkpoint (DeepSeek-V4-Flash/Pro-DSpark, DeepSeek-V4.1-Flash-1017: `mtp.0..2.*` + `dspark_*`
  config keys); `DeepseekV4DsparkHfMapping` opens them as `<target>/mtp.safetensors` (V4: stages counted from the shards, its num_nextn_predict_layers
  is 1; target ids + 1; V4.1: ids as-is, `dspark_n_routed_experts`). `tools/mk_tiny_dspark_dsv4_hf.py` writes the tiny dsv4 / dsv41 GGUFs in that form
  (`~/models/hf/tiny-random-dspark-dsv4{,1}`, artifact `models/tiny-dspark-dsv4-hf-issue-889.tar.gz`, into `~/models/hf`; #890's dsv4 `config.json` still had #813's `sliding_window` 64 and fails the window-10 reference).
  #814: the same drafter in Mistral's native form (`params.json` + `consolidated*.safetensors`, `MistralDsparkHfMapping`; the importer takes the
  `params.json` file or a folder without `config.json`); `tools/mk_tiny_dspark_mistral_format.py` writes it from the mistral4 GGUF and converts it with
  llama.cpp's own `--mistral-format --dspark` (no mistral_common needed: the script patches the tokenizer step); artifact `models/tiny-dspark-mistral4-native-issue-814.tar.gz`.
  #877: the target from HF (`LatentDecoderHfMapping.MistralLarge4.cs`): the release ships only native consolidated shards, which its config.json names
  (`transformers_weights`), so the mapping reads native names (`layers.N.attention.wq`, `experts.E.w1`, `lerope.alpha`) like transformers' ones. Tiny
  assets `tests/Sharplight.Families.Tests/tools/mk_tiny_mistral_large4_hf.py` (Mac mini `~/venvs/diffusers`, transformers 5.25; writes both forms, the
  transformers reference and llama.cpp's `--mistral-format` GGUF), artifact `models/tiny-mistral-large4-hf-issue-877.tar.gz` (into `~/models`).
  A folder without config.json (#928): params.json with `mtp.dspark` = the drafter, without it = the target (`HfConfig.ToMistralLarge4Transformers`
  writes the transformers config from it, then the normal path runs). Pixtral tower (#927): `Mistral3VisionHfMapping` with `nativeNames` (native q / k rows
  are interleaved already); the script also writes images + `reference-<image>.{json,bin}` and llama.cpp's mmproj (fedora-ws: `~/venvs/ppocr` has
  transformers 5.25 + torchvision, `~/scratch/llama.cpp-up`); the tiny vocabulary keeps tekken's special ids ([IMG] 10, [IMG_BREAK] 12, [IMG_END] 13);
  `TinyMistralLarge4VisionTests` (Vision.Tests). Artifact `models/tiny-mistral-large4-hf-issue-927.tar.gz` (supersedes #877's). Tiny
  indexers need enough heads (16 there): with 4, ReLU'd scores tie at exactly 0 and torch's top-k breaks the ties differently from llama.cpp.
  #878: speculators' YaRN drafter for Mistral Small 4 (shanjiaz/dspark-mistral-small-119b: `DSparkDraftModel`, qwen3 layer config, 5 sliding
  layers, YaRN 128) goes through `DflashHfMapping`, which sets `rope.attention_scale` for YaRN as the GGUF path does; tiny copy + llama.cpp conversion
  `tests/Sharplight.Families.Tests/tools/mk_tiny_dspark_speculators_yarn.py`, artifact `models/tiny-dspark-speculators-yarn-issue-878.tar.gz` (into `~/models`).
  #923: its real run on Mistral Small 4 119B (bartowski Q4_K_M in `~/models/gguf/Mistral-Small-4-119B-2603-Q4_K_M/`, drafter
  `~/models/hf/dspark-mistral-small-119b` and its llama.cpp bf16 GGUF `~/models/gguf/dspark-mistral-small-119b-bf16.gguf`, target tokenizer
  files in `~/models/hf/Mistral-Small-4-119B-2603-tokenizer`, all on 9031898e6dc8): docs/benchmarks/923.md. Acceptance matches llama.cpp's.
  `latent_decoder` takes DFlash drafters (`LatentDecoderGraphBuilder` taps, no hyper-connections / attention residuals); tiny case
  `DflashDrafter_OnLatentDecoderTarget_*` (tiny Mistral Large 4 + `tools/mk_tiny_dspark_latent_target.py`, artifact
  `models/tiny-dspark-latent-target-issue-923.tar.gz` into `~/models`). The real-checkpoint test takes `SHARPLIGHT_TEST_DFLASH_TOKENS` /
  `_PROMPT`, always adds a CPU fallback, and judges a divergence by a prompt pass over the shared prefix. llama.cpp HEAD 72a780e needs two
  local patches for this target (converter `impl`, deepseek2 `t_layer_inp`; docs/benchmarks/923.md #923.2, patch file in artifact
  `reports/issue-923-dspark-mistral-small4-acceptance.tar.gz`).
  Kolibri 1.1 (#192, docs/model-support.md section 37): the reference is transformers main's native `kolibri1_1` (venv `~/venvs/kolibri11` on
  68a2a82ba96a) and llama.cpp PR 32891 (CPU build in `~/scratch/llama.cpp-k11`). Run `llamacpp_greedy` with `LLAMA_GREEDY_FA=0`: CPU flash
  attention rounds the queries to f16, which the NVFP4 key / value rounding amplifies. The sparse layers' `IndexerTopK` rows are
  [rounded | raw] keys (`nvfp4`), so block means follow transformers (the mean of raw keys), not llama.cpp. Tiny assets: artifact
  `models/tiny-kolibri11-issue-192.tar.gz`.
  On a GPU (#259) the tiny Kolibri 1.1 models are fragile under f16 GEMMs: NVFP4 rounding steps amplify them into flipped indexer picks in
  prompt-sized passes (1.2 logits on a 37-row pass, 1e-3 with `matrix_f16` off), so `ExtendedFamilyServingTests` runs them with f32 GEMMs.
  Real-model GPU checks: teacher-force the GPU on the CPU trace's ids (`SHARPLIGHT_TRACE_IDS` + `SHARPLIGHT_TRACE_LOGITS`, deficit of the CPU's token).
  GigaChat4 (#191, docs/model-support.md section 34): tiny models from `mk_tiny_remote_code.py gigachat4` (stage the repo files in
  `$TINY_SOURCE_DIR/gigachat4/` where the HF token is expired) and `mk_tiny_gigachat4_gguf.py`; real-weight references by cutting the GGUF
  (`truncate-gguf-remote.py <local dir> main <file> <out> 0 --select-layers ... --experts E`) and `tools/gigachat4-gguf-to-hf.py` (streams f32
  tensors; /tmp on fedora-ws is a quota-limited tmpfs, write to ~/scratch). A model larger than MemAvailable runs on the CPU mapped: the planner
  counts weights the CPU uses in place from a mapped file (`IComputeDevice.UsesMappedWeightsInPlace`) against the physical RAM, copies and
  states against MemAvailable, and `PlacementPlan.Describe` warns when decoding will page (#154); `--gpu-mem` on the CPU caps all bytes.
  The GPU variants of `HubSweepFamilyServingTests` and `RecurrentRollbackTests` run on CUDA with `SHARPLIGHT_TEST_PROVIDER=cuda` (#200).
  The NextN draft head (#201): `mk_tiny_gigachat4_mtp.py <tiny-random-gigachat4> <out>` adds the MTP layer and its reference drafts (the
  remote code builds none); the tiny assets are artifact `models/tiny-random-gigachat4-mtp-issue-201.tar.gz`.
  Its GPU speculative case runs one slot (#284): steps of several sequences round differently on tensor-core GEMMs and flip near-ties of the
  sparse indexer (repeated prompt tokens give nearly equal scores), even between plain runs with other slot counts. Such a flip shows as a
  token with a healthy margin either way; find the tie in transformers' top-k margins before bisecting kernels.

- A tiny random checkpoint that passes on the CPU but misses its GPU logit check by a lot on both NVIDIA providers may just be fragile:
  router / indexer top-k near-ties that f16 GEMM inputs flip. First run `tests/Sharplight.Families.Tests/tools/f16_robustness.py <dir> <n>`
  (transformers with f16-rounded Linear weights and inputs). If its `rel` is large, pick another `TINY_SEED` / `TINY_WEIGHT_STD`. Vulkan on
  llvmpipe (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`, f32 GEMMs, no tensor cores) runs the GPU lowering without a GPU.
  A real-weight cut whose greedy reference has one sub-0.01 margin: list that step in the case's `GpuNearTies`. The GPUs then check it
  teacher-forced, and the step may pick a token within 0.01 of the top (#219). To find such a step, `--trace` with `SHARPLIGHT_TRACE_IDS`
  prints every step's gap. Small f32 matmuls (MoE routers) switch from the SIMT GEMM to split-f16 by the rows per pass, so `--batch` /
  `MaxBatchTokens` can move a near tie.

- Row pruning in layers that write no state (#1317, benchmarks §385): the token decode graph of a model whose last layers all read earlier
  layers' KV caches (Gemma 4 / 3n `kv_source_layers`) gathers `InputRole.PrunedRows` before the first such layer (`DecoderGraphBuilder.PruneLayer`;
  symbol `P`, offset `pruned_past`, pruned rows / runs tables after `MultiSequence.Transform`), and its output rows index the pruned rows. Every
  runtime that runs such a graph must fill them (`PrunedRowInputs`: each run's suffix from its first output row; all rows when it reads every
  row's hidden states). The multimodal graph prunes too (#1326): the pruned layers gather the DeepStack blocks and the media weight-set mask,
  and their cached attention reads `InputRole.PrunedAttentionLookahead` (symbol `PA`: the pruned rows' lookahead entries, or one ignored
  entry so text passes keep the plain kernels; `PrunedRowInputs.Set(..., lookahead)`); not with `lookahead_block` (PaliGemma 2, whose rows need
  earlier rows' entries). Not with taps, KV exports, a draft head or value embeddings. Pruned layers' non-output rows only show in captured
  hidden states, so parity tests of their per-row inputs compare those (`PrunedRowsTests` image cases).
  `SHARPLIGHT_PRUNE_ROWS=0` builds unpruned graphs (peeked at each build: `PrunedRowsTests` loads an unpruned reference next to the pruned model).
  Compare a model's per-op time with llama.cpp's own graph through `bench/results/s1317/llama-metal-profile-ops.patch` (Metal), not through
  `test-backend-ops perf`: llama.cpp's graphs can skip work (E4B runs 24 of 42 layers over prompt rows).
- `IModelImporter.Format` must be unique: `ModelImporterCatalog` keeps only the last importer per format name (#851: a second "gguf" importer
  dropped `GgufImporter` from every host). Importers sharing a container claim files through `Priority` + `CanOpen`, under a name of their own.
- Importer conventions after #1089: format ids are kebab-case (`ModelFormats` in Core for the containers; a family importer names its own, e.g.
  `pocket-tts`); renaming an id needs a `ModelFormats.Normalize` entry (packages record the id in their build record). The entry point is the
  instance `IModelImporter.Open`; only `GgufImporter` / `HuggingFaceImporter` / `OnnxImporter` keep a static `Open`. Importer classes only DI
  constructs are internal (tests via IVT). What Studio shows before a load comes from `IModelImporter.Inspect` (`ModelInspection`): a new importer
  that recognizes a layout reports at least its `Kind`. Importers that read pickles take the container's `TorchCheckpointOptions` and change
  per-file settings on a `TorchCheckpointOptions.CopyOf` copy, never on a private `new TorchCheckpointOptions()`.

- Vision towers (mmproj): `ClipGgufMapping` maps each `clip.projector_type` onto the canonical `VisionParameters` keys that
  `VisionTowerGraph` / `VisionPreprocessor` / `Qwen35Multimodal` interpret; a new projector is usually a table entry plus a few keys.
  Without `LlmLoadOptions.ImageTokens.MaxTokens` the image bound is the tower's `max_pixels` where that is below 1024 tokens, else 1024
  (`VisionEncoder.TokenBound`, #145); tests that pin a token count against a reference processor need no explicit limit for such towers.
  Tiny VL checkpoints are compared with transformers in `TinyQwenVlImageTests` (references written by the tools scripts named in
  docs/model-support.md 8.3; the GGUFs come from llama.cpp HEAD's converter, which stores some projector weights in f16 regardless of
  `--outtype`, so round them in the reference too — but check the converted file's tensor types first: LFM2-VL's projector stays f32).
  Bidirectional attention over an image's rows (Gemma 3, mmproj key `image_attention`; #98) goes through CachedAttention's `lookahead` input
  (`InputRole.AttentionLookahead`, symbol `A`: 1 = no row looks ahead, plain kernels; T = the pass has image rows: `fa` / `fe` / Metal `fm` (#718) / the native CUDA
  prefill kernel with the per-row key limit where the plain pass would run flash, else the per-(head, query) kernel; #106, `LookaheadAttentionTests`);
  every caller of a graph with that input must bind `A`. `bidirectional_sliding` (Gemma 4 12B / 26B-A4B / 31B, set per file by the gemma4v
  mapping from the projection width; #104) gives the lookahead to the sliding-window layers only, the full layers stay causal.
  Gemma 4 E2B / E4B mmproj (#1335): clippable linears (`<linear>.{input,output}_{min,max}` one-element weights next to `<linear>.weight`,
  any stem the mapping knows) are clamped by `VisionTowerGraph.Linear` for every tower linear; a vision mmproj's audio half other than
  `gemma4ua` / `gemma4a` is dropped by `ClipGgufMapping.IgnoresTensor`. Real-file test `Gemma4E4bVisionTests` (files and
  libmtmd reference in `~/models/gguf/gemma-4-E4B-it`, artifact `references/gemma-4-E4B-it-moon-issue-1335.tar.gz`).
  Their audio half `gemma4a` (#1337) is the `gemma4-conformer` chat audio tower (`Gemma4AudioTowerGraph`, `Gemma4AudioEncoder`, front end
  `Gemma4AudioFeatures`): llama.cpp's converter swaps the conv module's norms (GGUF `conv_norm` = the module's input norm, `norm_conv` = after the
  depthwise conv); all norms are eps 1e-6 whatever the file says; libmtmd encodes 30-s segments cold, so the graph encodes one segment per run, its
  frames padded to whole 12-row attention blocks (symbol `E` = blocks, rows `12*E`; causal after the stem, so padding changes nothing but the stem's
  second conv, which `conv_row_mask` handles). Real-file test `Gemma4E4bAudioTests` (`audio-reference/` in the same folder, artifact
  `references/gemma-4-E4B-it-audio-issue-1337.tar.gz`; the text GGUF may be Q4_K_M or Q8_0).
  `gemma4uv` (#867, Google's QAT GGUF mmproj) has no blocks: `PatchScale` 3 (48-pixel patches), `vision.patch_input_norm` on the raw patch rows;
  reference `tests/Sharplight.Vision.Tests/tools/gemma4uv_reference.py`, real-file test `Gemma4UnifiedVisionTests` (files in `~/models/gguf/gemma-4-12b-it-qat-q4_0` on 68a2a82ba96a, fedora-blackwell and the Mac mini; Metal: #881).
  Gemma 4 towers from safetensors (#2136): `Gemma4VisionHfMapping` maps `model.vision_tower.*` (gemma4v form) / `model.vision_embedder.*` (12B,
  `gemma4_unified`: gemma4uv form) + `model.embed_vision.embedding_projection` onto exactly the mmproj's canonical keys and weights (HF patch pixels are
  (row, column, channel), the mmproj's (channel, row, column): `TransposeRowBlocks`; `image_attention` from `use_bidirectional_attention` "vision");
  the audio towers are `Gemma4AudioHfMapping`'s (#2154: `model.audio_tower.*` → `gemma4-conformer`, 12B's `model.embed_audio` → `waveform-frames`;
  HF names are not swapped like llama.cpp's conv norms: `lconv1d.pre_layer_norm` = `conv.norm`, `lconv1d.conv_norm` = `conv.depthwise_norm`;
  `per_dim_scale` stored as softplus; mlx-vlm's channel-last conv kernels turned back; an mmproj's audio half replaces the checkpoint's in
  `DecoderAdapter.MergeAudioSource`; `Gemma4HfAudioTests`, `tools/gemma4_hf_audio_reference.py`. E4B vs transformers 9.0e-6 rms on the CPU since #2379:
  `Gemma4AudioFeatures` takes transformers' ln(mel + 0.001), libmtmd ln(max(mel, 0.001)), so libmtmd's rows are 2.57e-2 away). `Gemma4HfVisionTests` compares E4B / 12B with transformers (`tools/gemma4_hf_vision_reference.py`, needs
  torchvision for the 12B processor) and with the mmproj on the same weights; the feed keeps `vision.*` / `audio.*` at source type when it re-quantizes.
  Its audio half `gemma4ua` (#882) is chat audio input from the same mmproj (no encoder: 640-sample frames, RMS norm, projection; tower `waveform-frames`):
  `DecoderAdapter` takes a chat audio tower from the `mmproj` source too; `AudioPromptLayout` (keys `audio.chat.*`) gives its `<|audio>` rows `<audio|>` layout,
  template-rendered `<|audio|>` markers and causal audio rows (explicit `PromptLookahead`); `Gemma4UnifiedAudioTests`, refs artifact `refs/gemma4ua-audio-reference-issue-882.tar.gz`.
  Its greedy text has sub-0.2 near ties (#894: step 10 "The" / "a" is -0.0016 on AVX-512 VNNI, +0.062 on the `avx512` tier, 0.12 on AVX2, 0.19 with f32
  activations; #897: bit-identical across processes, the "+0.06 in some runs" were `SHARPLIGHT_CPU_ISA=avx512`, which drops VNNI), so it checks
  libmtmd's ids teacher-forced (deficit ≤ 0.3) and the free-running text only up to a divergence at such a tie.
  PaliGemma (`paligemma` HF import, #105): `image_attention` `prefix` puts the images first and makes the whole prompt one block through an
  explicit per-row lookahead (`MultimodalPrompt.Lookahead` → `SequenceInput.Lookahead` / `GenerationRequest.PromptLookahead`; the block's tokens
  and media key its cached KV blocks). transformers' sdpa path attends over the whole prompt when `token_type_ids` are missing — take causal
  references from the eager path. A block is never split (#148): prefix models get `LlmModel.PrefixPassRows` rows per pass (image + 512),
  the engine takes a block whole or waits, longer prefixes fail; with a window a block's rows still see the whole block (`look_back` in the
  kernels). Tiny models: `mk_tiny_paligemma.py paligemma-vl|paligemma2-vl` (`TOKENIZER_DIR` = a local copy of the ungated
  fal/paligemma-3b-mix-224), references `siglip_vl_reference.py`; real model `paligemma_reference.py` (needs pillow). Towers whose views differ in size
  (LFM2-VL tiles + thumbnail) go through `VisionPreprocessor.PatchifyViews`; the `hybrid` adapter (LFM2) takes a tower like `decoder`.
  `siglip_vl_reference.py` for LFM2-VL needs torchvision in the venv (`uv pip install torchvision` matching the torch build).
  `siglip_vl_reference.py` also writes each greedy step's runner-up and top-2 margin (`greedy_runner_up`, `greedy_margins`); the tiny image
  tests accept the runner-up at a near tie (margin < 2× the logit tolerance) and stop comparing there (#158). Older reference files without the
  fields compare strictly; regenerate them when a GPU flips a tie.
  LFM2-VL safetensors (`lfm2_vl`, #110) import into the same canonical tower as the mmproj; a learned position table resampled with
  dense weights (`bilinear_antialias`) must be imported as f32 (the resample is a MatMul with the table as activation; bf16 fails on the CPU).
  Pixtral / Mistral 3 (`pixtral`, #87): llama.cpp HEAD's mmproj converter drops every `language_model.*` tensor before it can copy the
  `[IMG_BREAK]` embedding of an HF-format checkpoint (`convert_tiny_mmproj.py` lets it through); the separator after every row but the last is
  `merger.row_separator.last` false, the rotary layout `interleaved`. HF `mistral3` towers (#132, `Mistral3VisionHfMapping`) permute q/k rows into
  that layout and resize like transformers (`resize.mode` `longest_edge`), not like llama.cpp. `llava` + pixtral (pixtral-12b, #206,
  `LlavaPixtralHfMapping`) reuses that tower; its config.json omits class defaults (`PixtralVisionConfig` / `MistralConfig` fallbacks in
  `Mistral3VisionHfMapping` / `HfConfig`). Real-checkpoint references: `pixtral_hf_reference.py` (f32 activations on bf16 weights), `PixtralHfVisionTests`. GGUFs without `tokenizer.ggml.add_bos_token` take
  their BOS default from the pre-tokenizer preset (`PreTokenizerPreset.DefaultAddBos`), which must match llama-vocab.cpp's per-pre `add_bos`
  (ggml-org's pixtral-12b lost its BOS before #132 and flipped a token).
  Hy4-flash (`hy_v4_flash` mmproj, #127, or HF `vit.*`: `HyV4FlashVisionHfMapping`, #480; model-support section 7): the `latent_decoder` takes towers with hyper-connections / Engram and runs
  M-RoPE (`rope.sections` + `rope.sections_interleaved` + `rope.sections_extra_time`: positions [T, 4], the 4th axis rotates by time as in
  llama.cpp's graph); image rows skip Engram and enter the later rows' n-grams as the image placeholder id (`engram.media_token`, #483: as
  transformers PR 50903, vLLM and SGLang; llama.cpp hashes the pad id). The sliding window counts cache rows, as in transformers, vLLM and SGLang;
  llama.cpp counts M-RoPE time positions. So libmtmd is the reference for the image embeddings only (`TinyHyV4FlashVisionTests`;
  tools/mtmd_image_embeddings.c), greedy ids come from tools/hy_v4_flash_vl_hf_reference.py `--hash-image-ids` (#477; 68a2a82ba96a has its venv
  `~/venvs/hyv4flash`: torch CPU + transformers at eb1d5db4).
  Real Hy4-flash tower / image chat (#481): `HyV4FlashVisionTests`, artifact `models/hy4-flash-mmproj-issue-481.tar.gz`; AtomicChat's GGUF needs
  `rope.dimension_sections` (`tools/gguf_add_int_array.py`; the copy on fedora-blackwell is `~/models/gguf/Hy4-flash-AD-mrope`). Image-prompt greedy traces:
  `sharplight ... --image F --trace out.json` against `mtmd_greedy` (`MTMD_GREEDY_*` env, teacher forcing as `SHARPLIGHT_TRACE_IDS`).
  Pooled indexer keys rotate at their first token's M-RoPE positions (#478): sparse layers of M-RoPE models keep `layers.N.indexer_position_cache`
  (f32 [ctx, 1, 4]) next to the indexer keys, read by `IndexerTopK` with `pool_rope_sections`; the reference script's `--index-topk 8 --suffix TEXT`
  gives the sparse regime (`Sparse_indexer_pools_rotate_at_their_M_RoPE_positions`).
  On 68a2a82ba96a a CPU build of llama.cpp HEAD bf062c6 is in `~/scratch/llama.cpp-head/build-cpu`.
  InternVL (`internvl`, #100): tiled towers with a class token run the trunk on S = patches + one class row per view (`trunk_order` /
  `patch_rows` inputs, symbol `S`); `resize.pass_order` `pillow` mirrors Pillow 11+'s pass order (torchvision is always horizontal first); set for the PIL-referenced towers (internvl, minicpmv, gemma3, idefics3, #139), not LFM2-VL. `resize.arithmetic` `torchvision` (#1846) for towers whose reference is a fast (torchvision) processor; video frames default to `video.resize.arithmetic` `torchvision` (HF video processors), bit for bit with the Qwen2-VL / 2.5-VL / 2.5-Omni video references. Gemma 3 vs llama-mtmd-cli (#253, `SiglipVlVisionTests`): llama.cpp letterboxes into the 896 square, transformers and the engine stretch, so compare on a pre-letterboxed image (identical text) — the stretched image diverges after 23 tokens by design. For
  real-model references use the GGUF files' own weights (`internvl_reference.py --gguf --mmproj`): ggml-org's files differ from the -hf release by
  f16 rounding, which InternViT amplifies to ~10 % in the embeddings. Chat templates that don't render image parts (string-only chatml, as in the InternVL3 / MiMo-VL GGUFs; probed by
  `ChatTemplate.TakesImageParts`) get the parts flattened into text with the tower's `ImageToken` by `ModelService` (#136).
  Checkpoints without any chat template get `ModelService`'s `User: … Assistant:` transcript, which prompt-format-sensitive models do not read:
  DeepSeek-OCR degenerated on whole pages (`1. 2. 3. …`) until its importers added the remote code's plain prompt (`Templating/PlainPromptTemplate`,
  #2137; GOT-OCR 2.0 / PaliGemma carry their own `PromptTemplate`). When bringing up a model without a template, add its reference prompt in the
  mapping's `AddMetadata` (`TryAdd`, so a checkpoint template wins) and check a real request through `ModelService`, not only `Generator` prompts.
  InternVL safetensors (`internvl` HF import, #137) give the same canonical tower; the -hf references (`internvl_reference.py` without
  `--gguf`) use the checkpoint's own weights, and images are always tiled (InternVLProcessor's defaults override `crop_to_patches` false).
  Releases (#138): `InternVlReleaseTests` in `~/models/gguf/internvl/<model>/`; InternVL 2.5 has no -hf repo, so `internvl_hf_config.py` writes the
  config dir from the GGUFs; 6B-ViT releases get `--vision-only` references (the tower in float32 needs ~35 GB RAM, the text model doesn't fit).
  InternLM2-text InternVL 2.5 (2B / 26B, #147): llama.cpp's converter fails on OpenGVLab's checkpoints, use
  `convert_internlm2_internvl.py`; big GGUFs on the CPU need llama-mtmd-cli `--no-repack` (repacking copies Q4_K weights into anonymous memory).
  Text models larger than MemAvailable (InternVL3-78B Q4_K_M, InternVL3-38B BF16 split files in `InternVL3-38B/BF16/`, #151) load on the
  plain CPU slot (#154); with ~40 GB available both engines stream the 65 GB BF16 weights from disk (~25 min per image in llama.cpp, ~15 in the engine).
  MiniCPM-V 4.6 (`minicpmv4_6`, #101): the ViT merger after one trunk layer halves the grid (symbol `P`, inputs `vit_merger_spans` /
  `merged_window_spans`; patches nested by 4×4 then 2×2 window); NaViT position buckets (`position_embedding.interpolation` `bucket`); llava-uhd
  slices, overview first. References: transformers' AutoProcessor takes the torchvision image processor once torchvision is installed (its resize
  differs from Pillow's) — pass the PIL one (`minicpmv_reference.py`); llama-mtmd-cli turns `enable_thinking` on, so force it off in a template copy
  (`--chat-template "$(cat file)"`) to compare with the engine's default.
  Its safetensors (`minicpmv4_6`, #142, `MiniCpmV46HfMapping`) import into the same canonical tower as the mmproj (`MappingTests` checks the tiny
  ones bit for bit); `downsample_mode` 4x in config.json drops the ViT merger (the test loads a symlinked copy with that config).
  On a real GPU the 16x tower amplifies the f16 activation copies of the tensor-core GEMMs on 896×448 (1.9e-2 vs transformers; transformers
  itself moves 1-2e-2 with f16-rounded Linear inputs, `minicpmv_f16_sensitivity.py`), so that case allows 3e-2 (#260, model-support "MiniCPM-V 4.6 on a real GPU").
  MiniCPM-V 4.7 (`minicpmv4_7`, #140): 4.6 plus canvas M-RoPE positions (`image_positions` `canvas`, `MiniCpmVCanvasPositions` mirrors
  transformers' `get_rope_index`, torch's float32 linspace included). llama.cpp HEAD positions the separators and following text differently, so
  transformers is the reference (its 4x text diverges from llama.cpp's); the tiny GGUF needs the converter's `--no-mtp`.
  4.7 safetensors (#258) go through `MiniCpmV46HfMapping` too (model type → `image_positions`); real-model references and a tiny
  Qwen3.5-MoE-text checkpoint (the 35B-A3B layout) are artifact `models/minicpmv47-hf-assets-issue-258.tar.gz`. On an RTX 4090 the Vulkan tower's f16 GEMMs flip one near tie of
  the 16x 448×448 text (step 36), allowed by `MiniCpmVVisionTests.GpuTie` (#296).
  LFM3-VL (`lfm3vl`, #109): convolution layers read their 3×3 neighbours through the `conv_neighbors` input (patches stay in merge-window order).
  Real-model references come from the release's own remote code (`lfm3vl_reference.py`): transformers 5.24's native `lfm3` drifts by ~0.1 logits
  past the 256-row sliding window (llama.cpp and Sharplight match the release code), and HF `generate` applies generation_config.json's
  repetition_penalty, so take plain greedy from argmax of forward passes. Tests rendering a chat template must pass the tokenizer's BOS string to
  `ChatTemplate` (templates that write `bos_token` themselves, LFM3) as the serving path does; `""` silently drops it.
  LFM3-VL safetensors (`lfm3_vl`, #155, `Lfm3VlHfMapping`) give the same canonical tower; the release keeps its image processor settings only in
  `processor_config.json` (`image_processor`), and the test assets (tiny checkpoint, moon image, references) are artifact `models/lfm3-vl-assets-issue-109.tar.gz`.
  Inkling 2 (`inkling2v`, #129): unresized images padded with pixel −1 (`resize.mode` `pad`), the class row through the trunk-order inputs
  (`ClassRowPerView` also covers an untiled tower without output layout), `rope.layout` `pairwise`. Tiny mmproj files may lack `clip.use_gelu`,
  so a projector's `DefaultActivation` must be the checkpoint's own. llama.cpp's f16 / bf16 matmuls round activations (3e-3 / 1.3e-2 relative
  rms on this tower): compare towers with transformers in float32 on the mmproj's weights (`inkling2_vision_reference.py`) and with libmtmd's
  embeddings (`mtmd_image_embeddings.c`) only loosely. A 12-layer cut of the text model gives no usable text with an image, in llama.cpp neither.
  Kimi (`kimivl` / `kimik25` / `kimik31`, #131): image rows into `latent_decoder`; `resize.mode` `navit` (navit towers compile for twice the token
  limit, `PaddedTokenBound`), `rope.layout` `alternating` for Kimi-VL (llama.cpp's converter leaves its q / k unpermuted, and llama.cpp's own kimivl
  graph is wrong there and in its grid resampling: compare Kimi-VL with its remote code, not llama-mtmd-cli). Tiny checkpoints: `mk_tiny_kimi_vl.py`
  writes the published layouts from transformers' native `kimi_k25` (whose `save_pretrained` does not reverse the weight conversion correctly).
  K3.1's prompt (#167, `image_prompt` `kimi_k31`): the template's plain-text placeholder is swapped for `image_token` in the prompt text
  (`VisionParameters.WithImageTokens`) and the layout writes `image WxH` (original size) through `MultimodalContext.EncodeText`; compare layouts with
  `mtmd_prompt_ids.c` (libmtmd chunks, image rows as -1).
  Real K2.5 / K2.6 / K3.1 towers (#169, `KimiVisionTests.Kimi_real_tower_matches_references`): tower only, next to a 1-layer width-7168 stub text
  GGUF (`mk_kimi_stub_text_gguf.py`); assets in artifact `models/kimi-real-towers-issue-169.tar.gz`. libmtmd is 3e-3 to 1.4e-2 off on these towers
  (f16 GELU table, outlier tokens on K3.1): the float32 references are `kimi_k25_gguf_vision_reference.py` / `kimi_k31_gguf_vision_reference.py`.
  Kimi safetensors (#168, `KimiVisionHfMapping`): published `wqkv` rows are `alternating` as stored; native `kimi_k25` q / k rows are un-permuted
  (`PermuteForRope` inverse). `mk_tiny_kimi_vl.py --native` writes the native-name K2.5 copy and the K3.1 tower paired with the K2.5 text model
  (artifact `models/tiny-kimi-vl-hf-issue-168.tar.gz`).
  Llama 4 (`llama4`, #130): the engine follows transformers, not llama.cpp HEAD (its pixel shuffle transposes each view's tokens, tanh GELU,
  no tile separators, llava-uhd tiling); HEAD's converter writes the blocks' `post_attention_layernorm` as `attn_post_norm` (read as ln2).
  Scout end to end (#166, `Llama4ScoutTests`): the full 65 GB Q4_K_M runs mapped on the CPU (text decoder token-identical to llama.cpp,
  image descriptions pinned); the image path is checked on a 4-block / 2-expert cut (`truncate-gguf-remote.py ... 4 --experts 2`) against
  `llama4_scout_reference.py` (transformers f32 on the cut's dequantized weights). Cut, PNGs and references: artifact
  `models/llama4-scout-cut-issue-166.tar.gz` (its files belong in `~/models/gguf/Llama-4-Scout-17B-16E-Instruct/`).
  Llama4ImageProcessor needs torchvision (`~/venvs/llama4` on fedora-blackwell: torch 2.11 CPU + torchvision 0.26 + transformers 5.24) and
  computes the resized side in a float32 tensor when the canvas is smaller than the image (one pixel less at times; `Llama4Canvas` mirrors it).
  Real towers whose text model is too big are tested tower-only (`Llama4VisionTests`: `GgufImporter.Open(mmproj)` → `VisionTowerGraph.Build`
  → `VisionEncoder.Create`) against `llama4_reference.py` on the mmproj's weights.
  MiniCPM-V perceiver resampler (`resampler`, #141; 2.5 / 2.6 / 4.0 / 4.5, `MiniCpmVResamplerTests`): the engine follows the HF processor
  (`<image_id>i</image_id>` for minicpmv_version ≥ 3, which llama.cpp omits; 2.5's Idefics2 tower reads packed views as one patch row:
  `bucket_row`, llama.cpp uses 2-D buckets), so compare end to end with `mtmd_greedy.c` (raw prompt text with the image id before `<__media__>`),
  not llama-mtmd-cli. MiniCPM-V 4.0's image rows are scaled by the text embedding scale (`embeddings.text_scaled`). openbmb's remote code runs in
  `~/venvs/minicpmv` on fedora-blackwell (torch 2.6 CPU, transformers 4.51), sandboxed (`env -i … HF_HUB_OFFLINE=1`); MiniCPM-V-2_6 is gated, the
  MiniCPM-o-2_6 code has the same processor and tower code (its placeholder ids equal V-2.6's). The Mac mini has the o-2.6 GGUF pair, its references, the remote
  code (`~/scratch/minicpmv-stage/MiniCPM-o-2_6`) and the venv too (#779); the CLI's `--trace` with `--image` needs `--mmproj` for openbmb's `mmproj-model-f16.gguf`.
  Their safetensors (`minicpmv`, #172, `MiniCpmVResamplerHfMapping`): text model by config `version`, image rows unscaled (`text_scaled` false, unlike
  the GGUF); `MappingTests` checks the tiny ones against the mmproj bit for bit (artifact `models/tiny-minicpmv-resampler-assets-issue-172.tar.gz`).
  Real-checkpoint references: `minicpmv_resampler_hf_reference.py ... --cache` (68a2a82ba96a venv `~/venvs/minicpmv`: torch 2.6 CPU, transformers 4.51, + soundfile /
  librosa / torchaudio for MiniCPM-o; MiniCPM-V-4 / -4_5 / Llama3-V-2_5 / MiniCPM-o-2_6 in `~/models/hf`, refs artifact `refs/minicpmv-hf-references-issue-773.tar.gz`).
  MiniCPM-o 2.6 (`minicpmo`, #773) imports through the same mapping, `tts.*` skipped; its `apm.*` / `audio_projection_layer.*` map onto the pooled
  Whisper tower (#780, `MiniCpmVResamplerHfMapping.Audio.cs`; tower-only test assets: artifact `models/minicpmo26-audio-tower-issue-780.tar.gz` into `~/models/hf`).
  MiniCPM-o audio (#171, model-support section 7 "MiniCPM-o audio tower"): openbmb's audio GGUF shares `general.architecture` `whisper` with whisper.cpp
  files; `IGgufArchitectureMapping.ForLayout` lets `WhisperGgufMapping` hand it to `MiniCpmoAudioGgufMapping` (use the same hook for other shared names).
  Chat audio input (#777, model-support section 7 "MiniCPM-o audio chat"): the audio GGUF is the `audio` auxiliary source (`AuxiliaryRoles.Audio`, auto-found by
  `GgufImporter.FindCompanions` in `audio/` or as `*audio*.gguf` beside the text GGUF); `DecoderAdapter` merges its keys / filter bank / `audio.*` weights and adds the
  `audio_encode` graph, `LlmModel.CreateAudioPrompts` → `AudioPrompts` (an `IMediaEncoder`), `ChatPart.FromAudio` / OpenAI `input_audio`. openbmb's `chat(do_sample=False)` is
  3-beam search with repetition penalty 1.2: greedy references need `num_beams=1, repetition_penalty=1.0` (`minicpmo_audio_chat_reference.py`).
  Front ends (#846): CLI `--audio` (one-shot via engine + `ModelService`, `MediaChat`) / `--audio-tower`, `run --audio` and `/audio FILE`, `serve` key `audio=`;
  Studio `ModelCapabilities.AudioInput` + WAV attachments (`AudioCompanion`); `ServingChatClient` maps `audio/*` `DataContent`; Hub selects `audio/*.gguf`
  (`ModelSelection.AudioPath`). Part order is text then recordings (the checked `chat` layout).
  MiniCPM-o 4.5 token2wav (#781, model-support section 12.5): `MiniCpmoToken2WavImporter` opens openbmb's `token2wav-gguf/` set as `minicpmo_token2wav`
  (a decode-only `IAudioCodec`; the voices are prompt caches in `voices/<name>/*` attachments). Graph inputs with a symbolic axis must be time-major (only the
  outermost dim may be symbolic), so the cache K / V are passed as [rows, heads, 128]. `RelativeAttention` needs as many queries as keys: queries go first,
  padded with the cached keys, then a shifted distance table and a Gather of the first T rows. The Mac mini has the GGUFs and `assets/token2wav` in
  `~/models/gguf/MiniCPM-o-4_5/`. References: `tests/Sharplight.TextToSpeech.Tests/tools/make_minicpmo_token2wav_reference.py` (`~/venvs/diffusers` + einops /
  onnx / onnxruntime; the minicpmo-utils sdist src, with stepaudio2 imported without its `__init__`; a `.bin` of i32 tokens instead of the recording skips
  the S3 tokenizer); artifact `refs/minicpmo45-token2wav-ref-issue-993.tar.gz` (with `stream/`; fedora-ws has it and the set too). Streaming (#993): the
  reference for MiniCPM-o's `Token2wav.stream` is minicpmo-utils **1.0.6**, whose stream vocodes with the original HiFT that the release ships. 1.0.7
  streams through a causal CosyVoice 3 vocoder (`hift.pt` + `config.yaml` + `hift_original.pt`) that is not in openbmb's assets. Only the conformer
  trim comes from 1.0.7. The DiT estimator caches its chunk rows *in front of* the old ones, so its trim keeps the newest rows. A forward hook that
  returns a value replaces the module's output, so the reference script's capture hooks return None.
  MiniCPM-o 4.5 TTS (#992, model-support section 12.6): openbmb's `tts/MiniCPM-o-4_5-tts-F16.gguf` is a `llama` file; `DecoderGgufMapping.ForLayout` hands it to
  `MiniCpmoTtsGgufMapping` by its `emb_code.0` / `head_code.0` / `emb_text` tensors (`head_code` is stored transposed). Reference: `make_minicpmo_tts_reference.py`
  imports the remote code as a package (`~/scratch/992/minicpmo45`: modeling, configuration, utils, navit_siglip, processing, tokenization files + config.json +
  tokenizer.json) in `~/venvs/minicpmv` (+ gguf); the checkpoint's `tts.*` tensors (695 MB) can be fetched by byte ranges of shard 4. Artifact `refs/minicpmo45-tts-ref-issue-992.tar.gz`.
  `AudioTowerLayers` applies `p.Activation` to the encoder MLP: towers whose projector activation differs (MiniCPM-o: ReLU) pass `p with { Activation = "gelu" }`.
  Qwen2.5-Omni (#869, model-support section 7 "Qwen2.5-Omni thinker"): `Qwen25OmniHfMapping` (thinker only; talker / token2wav skipped) with the chat audio
  tower `whisper-chunked` (`ChunkedWhisperAudioEncoder`: 2-s chunks in 204-frame slots, ≤ 15 per pass). `audio.chat.marker` may be several special tokens,
  and `AudioPrompts.WithAudio` keeps M-RoPE `PromptPositions` of an image request (shifts later rows). References `tests/Sharplight.Families.Tests/tools/qwen25_omni_reference.py`
  (Mac mini `~/venvs/diffusers`, fedora-blackwell `~/venvs/audioref` (needs Pillow + torchvision for the processor); `--bf16` runs the 3B in ~9 GB, the 7B in ~22 GB),
  checkpoints `~/models/hf/{Qwen2.5-Omni-3B,Qwen2.5-Omni-7B,tiny-random-qwen2_5-omni}` (both real ones on fedora-blackwell, #965; artifacts in section 7).
  Video (#964): `VideoClip` (decoded frames + fps + optional audio track) → `VisionPreprocessor.ProcessVideo` (one slice per 2 frames) → `Qwen35Multimodal`
  (vision keys `video.*`; `IMultimodalArchitecture.Assemble` with videos: `ImageIndex` counts images, then every video's slices); audio in video leaves
  `<|AUDIO|>` rows that `AudioPrompts.WithVideoAudio` fills, and transformers' chunking can split a slice (`ImageMedia` sub-ranges). Reference
  `qwen25_omni_reference.py ref ... --video-frames N [--audio-in-video]` (fedora-ws `~/venvs/ppocr`), artifact `models/tiny-random-qwen2_5-omni-issue-964.tar.gz`.
  Qwen2-VL / Qwen2.5-VL video (#1068, docs/model-support.md): `qwen2_vl_video_reference.py ref <tiny dir> <tiny dir>/reference-video <case> --video-frames N`
  (fedora-blackwell `~/venvs/audioref`); checkpoints from `mk_tiny_qwen2_vl.py` made before #1068 need `qwen2_vl_video_reference.py video-config <dir>` first.
  Artifacts (#1186): `models/tiny-random-qwen2-vl-video-refs-issue-1068.tar.gz` (both tiny checkpoints with `video_preprocessor_config.json` and
  `reference-video/`; extract into `~/models/hf`) and `refs/qwen25-vl-3b-video-refs-issue-1186.tar.gz` (Qwen2.5-VL-3B-Instruct's `reference-video/`; extract into
  `~/models/hf/Qwen2.5-VL-3B-Instruct`). On a release folder the script renders the release's own template and, as the release ships no video processor
  config, passes the video processor's bounds explicitly (transformers would use the image bounds); it runs `generate()` with `repetition_penalty=1.0`
  (the releases' generation_config.json sets 1.05, which applies even without sampling). vLLM's prompt ids / positions for a reference JSON:
  build `MULTIMODAL_REGISTRY.create_processor(ModelConfig(model=dir, mm_processor_kwargs=...))`, call it with the prompt text and
  `(frames, metadata)`, then `Qwen2_5_VLForConditionalGeneration.get_mrope_input_positions` on a stub with `config` (`~/.venvs/vllm`, CPU only).
  transformers 5's Qwen2-VL / 2.5-VL `get_rope_index` puts the text after a video at start + max(h, w) / merge, not after its largest time position:
  compare positions with the script's `positions` (original rule), not `transformers_positions`.
  Its token2wav (#870, section 45.2): open the release folder's `spk_dict.pt` (`Qwen25OmniToken2WavImporter`) → decode-only `IAudioCodec` `Qwen25OmniToken2Wav`
  (DiT flow + BigVGAN; voices from `spk_dict.pt`). Its talker (#1028, section 45.4): `<folder>/talker` (a path that need not exist;
  `Qwen25OmniTalkerImporter`, `PackageTools.Convert` accepts it) → `Qwen25OmniTalker` (Qwen2 decoder with `decoder.embedding_input`, projection and codec
  embedding on the host; `spk_dict.pt`'s `bos_token` ints via `TorchCheckpointFile.Integers`). Its reference (`make_..._reference.py talker`) must restore
  the attention mask transformers 5.x `generate` drops: without it the talker's forward skips `get_rope_index` and the `codec_pad` / `codec_bos` additions. References `tests/Sharplight.TextToSpeech.Tests/tools/make_qwen25_omni_token2wav_reference.py`
  (`~/venvs/diffusers`; `make-tiny` writes `tiny-random-qwen2_5-omni-speech`), artifacts `models/tiny-random-qwen2_5-omni-speech-issue-1028.tar.gz` (adds `talker-reference/`) / `refs/qwen25-omni-3b-token2wav-refs-issue-870.tar.gz` / `refs/qwen25-omni-3b-talker-refs-issue-1028.tar.gz`; fedora-blackwell runs the script in `~/venvs/audioref`.
  openbmb's remote code pieces run without loading the model (`tests/Sharplight.Families.Tests/tools/minicpmo_audio_remote_check.py` execs the classes).

- Sizing from a file's start (#641): `GgufImporter.OpenHeader` (truncated file or bytes) / `ModelLoader.OpenHeader` + `TaskModel.Load(loader, sources, options)` / `IModelHostManager.PlanFit(HostedModelOptions)`
  build the graphs without tensor data; a GGUF mapping or adapter that reads tensor data while importing / building (not lazily) breaks it
  (`GgufHeaderOnlyDataException`). The footprint must equal the complete file's (`HeaderPlanFitTests`).

- Qwen4 (#1391, docs/model-support/1391.md): HF `qwen4_moe` (Qwen4-35B-A3B) maps exactly like `qwen4_exp` (transformers' `Qwen4Moe*` classes subclass
  `Qwen4Exp*`). The release folder holds a remote-code tiktoken tokenizer (`tiktoken.model`, which is NOT Kimi's) and no `tokenizer.json`; the
  transformers tokenizer and the Jinja chat template are in `tokenizer-compat/`, which `HuggingFaceImporter.TokenizerFolder` picks. Tiny model:
  `tests/Sharplight.Families.Tests/tools/mk_tiny_qwen4_moe.py` (needs transformers main), artifact `models/tiny-random-qwen4-moe-issue-1391.tar.gz` (into `~/models/hf`).

- Qwen4 GGUFs (#1396): ggml-org's / unsloth's Qwen4-35B-A3B files are `qwen4exp` (the Flash-Next mapping) with `tokenizer.ggml.pre = qwen4`
  (Qwen3.5 split + ignore_merges). llama.cpp b12948 rejects them, so use b12973 or later as the reference (`~/.local/share/llama.cpp/runtime.llama-b12973-cpu` on
  9031898e6dc8: the release's `llama-b12973-bin-ubuntu-x64.tar.gz`). On this model llama.cpp disagrees with itself between micro-batch sizes (KL 0.025, top-1 93 %), and
  llama-completion and llama-server pick different sides of near-ties. Judge parity with `tools/parity/llama_kld_compare.py` against llama.cpp's own
  `-ub` noise, not with long greedy strings.
