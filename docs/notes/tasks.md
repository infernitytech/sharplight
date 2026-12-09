# Other task models: vision, time series, 3D, retrieval, classification

Agent notes moved from CLAUDE.md (#1065). Vision task models, time-series models, 3D generation, retrieval (ColBERT, rerankers), DeBERTa, text / token classification, GLiNER. Coverage: docs/model-support.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- Prepared at load (#1522, docs/benchmarks/1522.md; mechanism in docs/notes/speech.md "Prepared at load"): every built-in vision client implements
  `ITaskClient.PrepareAsync` with a small grey image (`Vision/VisionWarmUp`). Clients whose graphs take a fixed input size (classifier / image embedder,
  detectors, depth, semantic, SAM, TrOCR-style recognizers) compile in their constructors and the warm-up only moves the first run (10-15 ms on Metal);
  the lazily compiling ones gain most: `UniversalSegmenterClient` prepares the semantic graph (hosts create these models as `ISemanticSegmenter`; instance /
  panoptic requests still compile the query graph), `PaddleOcrRecognizerClient` the recognizer at its configured width plus the orientation classifier (detector graphs per page size and wider
  line buckets still compile on first use), `LanguageModelTextRecognizerClient` one token over a grey image, `VisualDocumentEmbedderClient` a grey page
  (fixed image size or 448 x 448) plus a query. `ImageUpscalerClient` is **compile-only** at the default tile window (192 + 2 x 16, rounded): running one
  window costs as much as the compile saves. A client that compiles a new graph per request shape must make its warm-up reach the default shape, or
  Vision `WarmUpTests.FirstRequestCompilesNothing` (Embeddings `WarmUpTests` for the visual embedder) fails.
- Vision task models (#20, docs/model-support.md section 14): references from `tools/vision-reference.py <dir> <image>` (68a2a82ba96a: venv `~/venvs/internvl`,
  transformers 5.24 + scipy; checkpoints in `~/models/vision`). Fixed-canvas models whose output is sensitive to input noise (Mask2Former: transformers itself
  moves 3-8 % under 8-bit-sized noise) are compared on an image already at the processor size, since the host resize rounds to 8 bits per pass.
  The host resize (`VisionPreprocessor.ResizeInto`, `ImageProcessor`) is Pillow's fixed-point 8-bit resample bit for bit (#1808, `ImageResampling.FixedCoefficients`;
  Vision `PillowResizeTests` against hashes from `tests/Sharplight.Vision.Tests/tools/pillow_resize_hashes.py`) and, with
  `ImageResizeReference.Torchvision`, torchvision's antialiased uint8 resize bit for bit (#1846, `ImageResampling.Int16Coefficients`: int16 taps with
  per-axis fraction bits, horizontal first; `TorchvisionResizeTests`, hashes from `tools/torchvision_resize_hashes.py`; the two differ in single values by
  one level). Pick the reference by what the Python reference resizes: PIL images (transformers 4.x slow processors, timm / torchvision transforms
  on PIL) → `Pillow` (11+ pass order, `ImageProcessorConfig`'s default), uint8 tensors (every transformers 5.x image processor with a torchvision
  backend — `AutoImageProcessor` loads it whatever `image_processor_type` says, plain, `...Fast` or `...Pil` — every HF video processor,
  qwen-vl-utils) → `Torchvision` (`HfImageProcessorConfig.ResizeReference`, #1883: Pillow only for PIL-only classes and remote-code slow
  processors; towers: `resize.arithmetic`, video frames
  `video.resize.arithmetic`, default `torchvision`). torchvision's uint8 bilinear is native only with AVX2 (else it resizes in float).
  transformers' `SwinBackbone` passes `always_partition` (windows and shifts also on grids not larger than the window); `SwinBackbone` (Core) follows it.
  Mask2Former instance / panoptic (#723): `IUniversalSegmenter` over graph `segment_queries`, host post-processing in `Mask2FormerPostProcessing` (a port of
  transformers' processor, including `compute_segments`' id reuse for fused classes); kind stays `image-segmentation-semantic` and `UniversalSegmenterFactory`
  (registered after `SemanticSegmenterFactory`; the provider searches factories last-first) also serves `ISemanticSegmenter` / `IObjectDetector` requests.
  References: `vision-reference.py` on the coco-instance / coco-panoptic folders with the ADE sample PNG (`UniversalSegmenterTests`).
  ResNet backbones (#790, `mask2former.backbone.type` `resnet` → Core `ResNetBackbone`, batch norms folded at import): no public checkpoint, so `tools/make-tiny-mask2former-resnet.py`
  writes random ones (artifact `models/tiny-mask2former-resnet-issue-790.tar.gz`, into `~/models/vision`).
  DiNAT (#971, `backbone.type` `dinat` → Core `DinatBackbone`; classifier `dinat`): transformers' DiNAT needs NATTEN's old `natten2dqkrpb` / `natten2dav`; fedora-blackwell has
  `~/venvs/natten` (python 3.11, torch 2.4 CPU, natten 0.17.1 built from the PyPI sdist with `NATTEN_WITH_CUDA=0`, transformers 4.46.3; the shi-labs wheel index has an expired
  certificate). `tools/make-tiny-mask2former-dinat.py` writes the random Mask2Former-on-DiNAT checkpoint; refs: artifact `refs/dinat-refs-issue-971.tar.gz` (into `~/models/vision`).
  The attention is the op `NeighborhoodAttention2D` (#1280; CPU `NeighborhoodAttentionOp`, GPU `GraphLowerer.NeighborhoodAttention.cs`): window rules only in
  `Sharplight.Graph.NeighborhoodWindows` (NATTEN's starts, checked by `NeighborhoodWindowsTests`). Grids smaller than kernel × dilation are padded by the caller
  (`DinatBackbone.Block`), and the op rejects them. Op tests: Cpu.Tests and Vulkan.Tests `NeighborhoodAttentionTests`. The GPU form is query tiles (#1152,
  `natten_tiled`: a residue class's tile streams its window union through shared memory row by row; the per-query kernel only for head sizes not a multiple
  of 4); op timing at DiNAT-L's shapes: Vulkan.Tests `BenchTests.NeighborhoodAttention` (`SHARPLIGHT_BENCH=1`).
  Aspect-preserving input of Mask2Former / OneFormer on Swin (#1863): the importer stores the processor's `resize.shortest_edge` / `longest_edge`, the adapter
  puts them into the encoder config `aspectResize` (`Sharplight.Vision.AspectResize`: transformers' `get_size_with_aspect_ratio`, dimensions `height` / `width`);
  the semantic and universal clients run each image on graphs rebuilt for its size (`DefinitionFor`, last 2 sizes compiled), square images on the built square.
  `SwinBackbone` pads like transformers' `maybe_pad` (pixels to x4, odd grids before merging). DiNAT / ResNet backbones keep the square. Non-square references:
  `vision-reference.py MODEL IMAGE --suffix=-aspect` (fedora-blackwell `~/venvs/audioref`, transformers 5.25), `OneFormerAspectTests`.
  OneFormer (#970, `OneFormerHfMapping` → canonical `oneformer`, built by `Mask2FormerAdapter`): the task token's 77 CLIP ids are tokenized at import (needs the repo's
  `vocab.json` + `merges.txt`); `segment_semantic` bakes in the semantic token, `segment_queries` takes input `task` (ids per task in the encoder's component config
  `taskInputs`, set by `UniversalSegmenterClient`). Its processor post-processes from the mask resolution (no resample to the input size) and its instances are
  `compute_segments` segments (`QueryOutputs.Direct`, `OneFormerInstances`). The Mac mini has `~/models/vision/oneformer-ade20k-swin-tiny` with the reference
  (`vision-reference.py` with `~/venvs/diffusers` on a 512 px image; artifact `refs/oneformer-swin-tiny-ref-issue-970.tar.gz`).
  Swin-L references (#1047, artifact `refs/oneformer-swin-large-refs-issue-1047.tar.gz`, extract into `~/models/vision`): `vision-reference.py` (fedora-ws
  `~/venvs/ppocr`, transformers 5.25; needs `HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN=`, the processor fetches its class-info JSON) on a square image of the
  processor's shortest edge (ADE20K 640, COCO 800, Cityscapes 1024), so transformers' aspect-keeping resize sees the same pixels as the fixed-square graph. OneFormer's
  raw outputs are ill-conditioned for some images / task tokens (the masked attention's 0.5 cut: transformers itself moves 1e-2 under 1e-5 input noise on Cityscapes),
  so judge a deviation by the post-processed outputs and by perturbing the reference's input before calling it a bug.
  PaddleOCR PP-OCRv5 (#725): `pp_ocr_det` / `pp_ocr_rec` (`PpOcrAdapter`; a detector loads only with its recognizer: auxiliary `text-recognizer`, auto-found as the
  sibling folder with `_rec` for `_det`; `PpOcrPairAdapter` merges both into one source so `DefinitionFor` rebuilds per size work). Graphs are rebuilt per detector input size
  and recognizer width bucket (`PaddleOcrRecognizerClient`). References `tools/paddleocr-reference.py <det> <rec> ~/models/vision/ppocr-refs` (`~/venvs/internvl` + torchvision +
  opencv-python-headless); `PaddleOcrTests`, `TextDetectionPostProcessingTests` (fixtures from `tests/Sharplight.Vision.Tests/tools/make_text_detection_fixtures.py`).
  Server detector (#804): `pp_ocr_det.backbone` `hgnet_v2` → LKPAN + PFHead in `PpOcrAdapter.DetectorBuilder`; the Mac mini has both server checkpoints in `~/models/vision` (`~/venvs/diffusers` has transformers 5.25 with `pp_ocrv5_server_det`).
  PP-OCRv6 recognizers (#859): `pp_ocrv6_{tiny,small}_rec` → `pp_ocr_rec` on `PpLcNetV4Backbone` (heads `svtr_v6` / `conv` by metadata `pp_ocr_rec.head`); weights and refs
  on the Mac mini (`~/models/vision/PP-OCRv6_*_rec_safetensors`, `tools/paddleocr-reference.py` with `~/venvs/diffusers` reuses the existing PNGs; artifact `refs/ppocr-v6-rec-refs-issue-859.tar.gz`, into `~/models/vision`). PP-OCRv6 small / tiny detectors (#860): `pp_ocrv6_small_det` → `pp_ocr_det` with `backbone` `pp_lcnet_v4` and `neck` `rse_fpn_dw` (`PpOcrHfWeights.LcNetV4Metadata` / `ValidateLcNetV4` are shared with the recognizer); their checkpoints and refs are on the Mac mini too (artifact `refs/ppocr-v6-det-refs-issue-860.tar.gz`). Medium (#861): `pp_ocrv6_medium_det` → `backbone` `pp_lcnet_v4` + `neck` `lkpan` (`PpOcrDetHfMapping.MapLkpan`, shared with the server)
  + `head` `db`; fedora-ws has the checkpoints and refs in `~/models/vision` (venv `~/venvs/ppocr`: transformers 5.25 + torchvision + opencv; artifact `refs/ppocr-v6-medium-det-refs-issue-861.tar.gz`).
  Text-line orientation (#806): `pp_lcnet` → `pp_lcnet_cls` (`PpLcNetClassifierAdapter`, weights `cls.*`), merged by `PpOcrPairAdapter` as auxiliary `text-line-orientation`
  (auto-found: a sibling `*textline_ori*` folder / HF cache repo); references `tools/paddleocr-textline-ori-reference.py` (Mac mini venv `~/venvs/diffusers` + torchvision).
  DPT variants (#724): `dpt-hybrid-midas` / `dpt-dinov2-small-nyu` ship only `pytorch_model.bin` on main; use the Hub bot's safetensors (catalog revisions).
  `vision-reference.py --size 518` for the DINOv2 DPT heads (it forces `do_resize`: they pad the unresized image in transformers). `tools/make-tiny-dpt-batchnorm.py` writes the fusion batch-norm case; references + tiny model: artifact `models/dpt-variants-refs-issue-724.tar.gz` (into `~/models/vision`).
  DPT on Swin-v2 (#793): `Swinv2Backbone` (Core; cosine attention, continuous position bias, post-norm, windows clamped by the grid, unlike `SwinBackbone`'s `always_partition`);
  references `vision-reference.py` without `--size`, artifact `refs/dpt-swinv2-refs-issue-793.tar.gz` (reference JSON + sample PNG per `dpt-swinv2-*` folder, into `~/models/vision`).
  GOT-OCR 2.0 (#726): `GotOcr2HfMapping` = Qwen2 + the SAM stage of `SamTowerGraph` with `sam.encoder` `linear` (projector only, no newline /
  separator rows), `sam.global_view` `stretch`, `max_tiles` 0; the release has no chat template, the importer writes GotOcr2Processor's prompt.
  References `tools/got-ocr2-reference.py ~/models/vision/GOT-OCR-2.0-hf` (Mac mini venv `~/venvs/diffusers`, transformers 5.25, ~20 s on the CPU).
  Studio (#803): chat models with `recognition.tasks` get `ModelCapabilities.TextRecognition` and serve `ITextRecognizer` from `EngineLoadedModel`
  as greedy chat requests on their engine (`EngineChatTextRecognizer`, not the engine's own-session `LanguageModelTextRecognizerClient`); the Vision picker
  offers them in OCR mode (`ModelPickerViewModel.Offers`). 68a2a82ba96a has `~/models/vision/GOT-OCR-2.0-hf` with the #726 references (`VisionRealModelTests`).
  Before load (#858): `ModelInspector` marks HF folders by config.json `model_type` (`HfRecognitionTasks`, the importer's own task table) and the tasks travel
  `InspectedModel` → `LibraryEntry` → `ModelLoadRequest.RecognitionTasks` → `EngineLoadedModel.RecognitionTasks`. GGUF GLM-OCR (#969, `GgufRecognitionTasks`): a `glm4` file with M-RoPE sections and "OCR" in
  `general.name` / basename / finetune / its file name gets the tasks at import and its `glm4v` mmproj as companion (ggml-org's files have no name);
  `ModelInspector` marks it when that mmproj is beside it. fedora-ws has `~/models/gguf/GLM-OCR-GGUF` (Q8_0 pair + the #858 refs; `GlmOcrTests.Gguf_pair_*`). The Mac mini
  has `~/models/vision-r10/glm-ocr` with references (artifact `refs/glm-ocr-refs-issue-858.tar.gz`, Georgia font: not the Linux refs' DejaVu image).

- Robot actions (#29, `robot-action`, `Sharplight.Robotics.IRobotActionPredictor`): OpenVLA is `OpenVlaHfMapping` (Llama-2 via `DecoderHfMapping` with
  transformers' `LlamaConfig` defaults: the checkpoint's `text_config` only has model type and padded vocabulary) + `OpenVlaAdapter` / `PrismaticVisionGraph`
  (two `ImageTowerGraph` towers cut after their second-to-last block, patch rows concatenated, `projector.fc1..3`) + `OpenVlaActionPredictor` (image rows after the
  start token through the decoder's embedding-row multimodal graph, greedy action tokens). timm's SigLIP-So400m runs exact GELU (timm 0.9; the HF SigLIP is tanh).
  Tower width and depth come from the weights, the head size (64 / 72) from the timm id. Assets on fedora-ws: `~/models/vla/{openvla-7b,tiny-openvla}` with
  `sharplight-reference/`, reference venv `~/venvs/vla` (tools/vla-reference/README.md). The shared bicubic resize rounds 6 of 150,528 values of the
  640 x 480 scene one level away from Pillow's fixed point (ties); on the reference's own planes the tiny model's projector rows match to 1e-6.
  OpenVLA-OFT and openvla-v01 (#1807, model-support/1807.md): OFT checkpoints are recognized by `action_head--<step>_checkpoint.pt` beside the shards
  (`IHfArchitectureMapping.SideCheckpoints` adds PyTorch side files to the checkpoint under a prefix); the platform constants openvla-oft takes from its
  command line (chunk 8 / 25 / 5, q99 vs min-max bounds, camera count) come from the dataset keys (`OftPlatform`), the statistics from
  `dataset_statistics.json`. `OpenVlaOftGraph` runs the Llama bidirectionally with the head's rows reordered to the front (only RoPE positions matter
  without a mask; symbolic axes can only be sliced from 0) — openvla-oft's head reads the rows from the prompt's last token on (one row before the
  placeholders). `OpenVlaOftImagePreprocessing` is TensorFlow's `crop_and_resize` center crop, byte-exact. Letterboxing (v01) pads to a square before
  the resize (`PrismaticImageEncoder.Letterbox`), unlike `ImageResizeMode.Contain`. Assets on fedora-ws: `~/models/vla/{openvla-oft-libero,
  openvla-v01-7b,tiny-openvla-oft,tiny-openvla-v01}`, openvla-oft clone `~/src/openvla-oft`, TF venv `~/venvs/tfcrop`.
  OFT variants (#1912, model-support/1912.md): FiLM's `vision_backbone--*.pt` replaces the shards' towers (peft LoRA merged at import with alpha
  min(rank, 16); `layers.{l}.film.scale/shift`), `PrismaticVisionGraph` then takes `film_tokens` (prompt + stop token, averaged over
  `token_embedding.weight`, which the vision component shares) and modulates after the attention residual (`TowerBlocks.Layers(afterAttention)`).
  `OftPlatform` falls back to the checkpoint path for datasets without a platform keyword. `~/venvs/vla` has peft 0.11.1 for the FiLM reference.
  Assets: `~/models/vla/{openvla-oft-bridge,openvla-oft-xarm-film-bridge,tiny-openvla-oft-film,tiny-openvla-oft-aloha}`.
  MiniVLA (#1911, model-support/1911.md): Prismatic *training* runs (`PrismaticVlaHfMapping`, model type `prismatic_vla` for a `config.json` with a
  `vla` object; the importer opens `checkpoints/step-*.pt` instead of shards) map onto the same `openvla` adapter; what HF OpenVLA hard-codes comes from
  openvla-mini's registries in the mapping (base VLMs, action tokenizers). Qwen2.5's text config is built from the checkpoint's shapes (opened once more in
  `MapHyperParameters`), the head size from the backbone id. VQ actions decode on the host (`ResidualVqActionDecoder`); new decoder config keys
  `promptSpecialTokens`, `promptLowercase`, `actionVq`, feature-extractor `cameras` / `imageCount` for the token path. FSDP checkpoints pickle tensors
  via `_rebuild_from_type_v2` (accepted by `RestrictedUnpickler` only as a plain `torch.Tensor`). Assets on fedora-ws: `~/models/vla/{minivla-vq-libero90,
  minivla-libero90,tiny-minivla}` (Qwen tokenizer in `tokenizer/`, VQ-VAE in `vq/`) and, in the catalog's install layout (tokenizer files and the
  `pretrain_*` folder in the run folder, #1930), `~/models/vla/{minivla-history2-vq-libero90,minivla-wrist-vq-libero90,minivla-vq-bridge}`, clones `~/src/openvla-mini`, `~/src/vq_bet_official`, venv `~/venvs/minivla`.
  pi0 (#1805, model-support/1805.md): `Pi0HfMapping` (LeRobot `config.json` with `"type": "pi0"`, model type `lerobot_pi0`; statistics from the processors'
  state files, which `SafetensorsCheckpoint` skips as shards; PaliGemma's tokenizer files must be in the folder or `tokenizer/`) + `Pi0Adapter` / `Pi0Graph`
  (`pi0_vision` per camera; `pi0_sample` = prefix KV + the unrolled Euler steps in one run; the blockwise suffix mask is two unmasked attentions, because
  only a graph input's outermost dimension may be symbolic) + `Pi0ActionPredictor` (LeRobot's resize-with-pad and normalization on the host). Empty
  cameras are left out of the prefix (LeRobot masks them from every attention, so the result is the same). Assets on fedora-ws: `~/models/vla/{tiny-pi0,
  pi0-libero}` with `sharplight-reference/`, reference venv `~/venvs/pi0` (lerobot 0.7, transformers 5.22; tools/vla-reference/README.md).
  pi0-FAST (#1906, model-support/1906.md): `Pi0FastHfMapping` (`"type": "pi0_fast"`, model type `lerobot_pi0_fast`; the Gemma via `Gemma1HfMapping` over a
  text config derived from the tensors; the FAST tokenizer from `action_tokenizer/` or a folder named like `action_tokenizer_name` inside / beside the
  policy) + `Pi0FastAdapter` (the canonical decoder with `decoder.embedding_input` + `decoder.embedding_lookahead`: the image + prompt prefix is one
  bidirectional block of `MultimodalPrompt.Lookahead`; pi0's vision graph; f32 KV cache by default: f16 rounding flips pi0fast-base's late tokens,
  #1926) + `Pi0FastActionPredictor` (the session gets max(BatchTokens, prefix) rows per pass so the prefix fits one pass) + `FastActionTokenizer`.
  LeRobot's `from_pretrained` copies `lm_head` into `embed_tokens` only when the file lists `lm_head` after it (never: alphabetical), so fine-tunes keep
  the two untied. Assets on 9031898e6dc8: `~/models/vla/{tiny-pi0-fast,pi0fast-libero,pi0fast-base}` with `sharplight-reference/`, `~/venvs/pi0`.
- Time-series models (Sharplight.TimeSeries.Tests, #25): Hub downloads `amazon/chronos-bolt-*` / `amazon/chronos-t5-*` in
  `~/models/timeseries/<name>`, references from `tools/timeseries-reference/reference_chronos.py <name>...` (venv with torch CPU +
  chronos-forecasting; writes `~/models/timeseries/refs/<name>.json`). fedora-ws has the four chronos-bolt sizes, all five chronos-t5 sizes (tiny/mini/base #119), refs for all of them and the
  venv `~/venvs/timeseries` (#118; the stored HF token is expired, so download public models with `HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN= hf download ...`). `ChronosBoltTests.Batch_speed` (explicit) measures 64 series one by one vs batched; see the output with `-showLiveOutput`. Chronos-T5 parity runs greedy (top-k 1); sampling is seeded, not torch-RNG equal.
  TimesFM (#89): `google/timesfm-2.0-500m-pytorch`, `google/timesfm-2.5-200m-pytorch` and `-transformers` in the same folder, references from
  `reference_timesfm.py` (venv with torch CPU, transformers >= 5 and the timesfm package from GitHub; fedora-blackwell has it in `~/venvs/timeseries`).
  Moirai (#90): `Salesforce/moirai-2.0-R-small`, `moirai-1.1-R-{small,base,large}` (config.json + model.safetensors), references from
  `reference_moirai.py` (uni2ts installed `--no-deps` from GitHub plus its imports, jax included for jaxtyping's PyTree; fedora-blackwell: `~/venvs/uni2ts`).
  Moirai 1.1 samples a mixture: parity is on the distribution parameters, sampled quantiles are compared in probability space.
  #108: `reference_moirai.py --auto <moirai-1.x>` writes `refs/<name>-auto.json` (uni2ts' `patch_size="auto"` validation losses); Moirai-MoE
  (`moirai-moe-1.0-R-{small,base}`, arch `moirai_moe`, detected by `encoder.centroid` in the safetensors header) references take ~15 min for the
  4000 torch sample paths (`MOIRAI_MOE_SAMPLES=20` for a quick parameter-only run). Spans inputs are (first row, row count), not (start, end).
  Chronos-2 (#91): `amazon/chronos-2`, references from `reference_chronos2.py` (chronos-forecasting >= 2.0; fedora-blackwell: `~/venvs/chronos2`);
  multivariate requests and covariates go through `ITimeSeriesForecaster.ForecastAsync(TimeSeriesForecastRequest)`.
  Moirai 1.1 / 2.0 multivariate (#112, model-support 29.1): graphs rebuilt with adapter dimension `variateColumns` (one-hot `variates` input carrying the
  variate attention bias); references `reference_moirai.py --multivariate <name>` → `refs/<name>-multivariate.json` (patches a uni2ts multi-target recursion bug).
  Moirai-MoE multivariate and 1.1 multivariate `AutoPatchSize` (#218, 29.2): `--multivariate moirai-moe-*` (fast with `MOIRAI_MOE_SAMPLES=20`), `--auto --multivariate` → `refs/<name>-auto-multivariate.json`; the refs are in artifact `refs/moirai-multivariate-issue-218.tar.gz`.
  HTTP (#92): `POST /v1/timeseries/forecast` (`TimeSeriesApi`, Sharplight.Serving.Tests `TimeSeriesApiTests` / `TimeSeriesRealTests`); independent series go through
  `ForecastSeriesBatchAsync` — Chronos-Bolt's graph has a symbolic series axis `S` (old `.slm` files keep the rank-2 graph, one series per pass).
  Chronos-T5 masks missing values (#93) through the encode graph's `key_bias` input (`encoder.key_bias`) and gives the cross-attention only the observed
  encoder rows; the fused `Attention` op's f32 mask combines with `position_bias` / ALiBi on GPU (kernels `main` / `fa`), not with causal or a window.
  Chronos-T5 sample paths decode batched (#116): `TokenPathBatching` rewrites the stored `decode` graph (KV caches in slot form, cross-attention states
  shared by up to N series); each path draws from its own seeded generator, so seeded paths don't depend on the pass grouping (`SamplePathsAsync(…, lanesPerPass)`). Lanes (≤ 256) and contexts (≤ 8) come from a state budget of 256 MiB, 1 GiB on a discrete GPU (#122).

- 3D (`3d-generation`, #188): the task contract is `Sharplight.ThreeD.IMeshGenerator` → `MeshGenerationResult` (a `Mesh3D`: triangles or a point cloud, vertex colours; `MeshFiles`
  writes PLY / OBJ / GLB to a stream and reads PLY), and Studio's 3D page (*Images* → *3D*, `ThreeDPageViewModel`, software `MeshViewer`) is done. TripoSR (#27,
  model-support section 36): `TripoSrImporter` (Import.PyTorch, `config.yaml` + `model.ckpt` in `~/models/3d/TripoSR`), `TripoSrAdapter` (graphs `triplane`,
  `triplane_density` per grid resolution via the adapter dimension `resolution`, `triplane_points`), `TriplaneMeshGeneratorClient` (host lattice sampling,
  `MarchingCubes`); references `tools/triposr-reference.py` (needs transformers 4.x: 5.x renamed the ViT modules; the 68a2a82ba96a and fedora-ws venvs are `~/venvs/triposr`; fedora-ws has the authors' checkout in `~/src/TripoSR`).
  The photo case (#288: BiRefNet matte → `ForegroundAlpha`) reads `~/models/3d/TripoSR/sharplight-photo/` (artifact `models/triposr-photo-reference-issue-288.tar.gz`) and `~/models/vision/BiRefNet`
  (`ZhengPeng7/BiRefNet`: config.json, model.safetensors and birefnet.py, which the importer reads the settings from; on fedora-ws and fedora-blackwell).
  Background removal (#231): callers pass a matte as `MeshGenerationView.ForegroundAlpha` (bytes); Studio's 3D page runs a resident
  `image-segmentation-semantic` matting model (BiRefNet / RMBG-2.0) first; the border-colour heuristic is only the fallback.
  RGBA input files (#287): `ImageCodec.Decode(bytes, out alpha)` / `ImageFiles.Read(path, out alpha)` return the transparency (null when all-opaque;
  the platform decoders re-encode to PNG and keep it), `ImageInputViewModel.Alpha` holds it, and the 3D page passes it as `ForegroundAlpha`
  instead of running the background model.
  Hunyuan3D 2.0 / 2mini (#228, section 43): `Hunyuan3DImporter` (Import.HuggingFace), `Hunyuan3DAdapter` (graphs `shape_condition` / `shape_denoise` /
  `shape_decode` / `shape_query`), `ShapeDiffusionMeshGeneratorClient` (`ShapeVolume` refines the grid coarse to fine). Time-embedding period is 1000, not 10000.
  Weights in `~/models/3d/Hunyuan3D-2{mini,}/hunyuan3d-dit-*` (fedora-ws; license excludes the EU / UK / KR: never in the catalog or the artifact store),
  references `tools/hunyuan3d-reference.py` (fedora-ws venv `~/venvs/hunyuan3d`, checkout `~/src/Hunyuan3D-2`).
  2mv / 2.1 (#457): multi-view (`MeshGenerationView.Side`, view embedding added on the host, denoiser rebuilt per view count via the adapter
  dimension `views`) and 2.1's `HunYuanDiTPlain` (`dit.type` `plain`: skips, `MoeBlock` experts; time embedding period 10000 on t in [0, 1]).
  68a2a82ba96a has `~/models/3d/Hunyuan3D-2mv/hunyuan3d-dit-v2-mv` and `Hunyuan3D-2.1/hunyuan3d-dit-v2-1` with references, the venv `~/venvs/hunyuan3d`
  (`HUNYUAN3D_CUDA=1` for f32 references on the GPU) and both authors' checkouts in `~/src`.
  VGGT (#229, model-support section 42): multi-view reconstruction through `ISceneReconstructor` (an `IMeshGenerator` too; `MeshGenerationRequest.Views`,
  `MeshGenerationCapabilities.MaxImages`), `VggtHfMapping` (config.json without model type: `img_size` / `patch_size` / `embed_dim`) → `VggtAdapter`
  (graph `reconstruct` rebuilt per view count / height / width via adapter dimensions), `MultiViewReconstructionClient` (host activations, cameras,
  point cloud). Weights in `~/models/3d/VGGT-1B` on 68a2a82ba96a and fedora-blackwell, references `tools/vggt-reference.py` (venv `~/venvs/triposr`, authors' checkout
  `~/src/vggt`), artifact `models/vggt-reference-issue-229.tar.gz` (into `~/models/3d/VGGT-1B`); Studio's 3D page adds *Add views…* for such models.
  Tracking (#448, section 42 "Tracking"): `TrackQueries` → `SceneReconstructionResult.Tracks`; feature maps as an extra `reconstruct` output (dimension `tracking`),
  the loop on the host (`MultiViewTracking`), graph `track_update` per view / query count. Low-confidence tracks are chaotic (the authors' CPU and GPU runs
  differ by up to 16 px): compare confident tracks only. References `--queries`, artifact `models/vggt-track-reference-issue-448.tar.gz`.
  Studio (#810): the 3D page's *Track points* (`ThreeDPageViewModel.PlaceTrackPoint`, `TrackDrawing`, `TrackPointsView`, `MeshViewer.Markers`); tests use
  `Fakes/FakeSceneReconstructor` (an `ISceneReconstructor` returning `Tracks`).

- Biological sequence models (#28, docs/model-support/28.md): ESM-2 (`EsmHfMapping` → canonical decoder, bidirectional) with kind `bio-sequence`
  (`IBioSequenceModel`, `BioSequenceModelClient`). The graph contract is `predict_masked` → `token_features` [T, V + H] (logits, then hidden), built by
  `DecoderGraphBuilder` when `bio.alphabet` is set and `mlm_head.*` exists (`MaskedLmHead`); token dropout is `MaskedTokenDropout` (keys
  `decoder.token_dropout.mask_id` / `.ratio`). Tokenizer model `greedy` (`GreedyMatchTokenizer`) for EsmTokenizer vocab.txt files. Checkpoints in
  `~/models/hf/esm2_t{6_8M,12_35M,30_150M,33_650M}_UR50D` on 9031898e6dc8; references: `Fixtures/make_bio_reference.py` with any venv that has
  torch + transformers (set `OMP_NUM_THREADS=16` on big machines: unbounded torch threads made the 8M reference take 9 minutes on 120 cores).
  #1828 (docs/model-support/1828.md): ESM-1b / ESM-1v (absolute positions; `decoder.embedding_norm.after_positions`), ESM classifier fine-tunes
  (`classifier.pre` with `tanh`, `token_classifier`) and contact maps: `predict_contacts` → `attention_qk` [T, channels · 2·D] (every layer's
  scaled queries and keys; the graph IR has no [T, T] values), the maps and the regression on the host (`Tasks/Bio/BioContactHead`). On
  fedora-blackwell: `~/models/hf/{esm1b_t33_650M_UR50S,esm1v_t33_650M_UR90S_1,esm2_t12_35M_UR50D,esm2_t12_35M_UR50D-finetuned-*}`; references
  with `~/.venvs/hfmain` (transformers 5.27 dev; the script loads EsmForMaskedLM with eager attention for `predict_contacts`).
  #1831 (docs/model-support/1831.md): ESM C (`EsmcHfMapping`, model type `esmc`, the biohub/ESMC-* repositories; the old `esm`-package `.pth`
  releases hold the same weights and are not read). Its head pads the logits to 64 rows for 33 tokens: `BioSequenceModelClient` normalizes over every
  row and exposes only the tokenizer's tokens. Its tokenizer.json (BPE without merges / pre-tokenizer) becomes `greedy` too
  (`IsCharacterVocabularyBpe`). References with the `esm` pip package (`pip install esm torch`; no transformers class), checkpoints in
  `~/models/hf/ESMC-{300M,600M}` on fedora-ws.
  #1852 (docs/model-support/1852.md): ESM3-open's sequence track (`Esm3Importer`, Import.PyTorch, the `esm` package's `.pth`) on the same decoder:
  the other tracks' default embeddings are folded into `token_embedding`, block 0's geometric attention is zero without coordinates and dropped.
  Reference: `make_bio_reference.py` with a venv holding `esm` (fedora-ws `~/venvs/esm3`, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`); model in
  `~/models/hf/esm3-sm-open-v1` (repository layout, trunk only).
  #1829 (docs/model-support/1829.md): DNA models — `bio.alphabet` comes from the vocabulary (`HfBioAlphabet`), the encoder builds `predict_masked`
  too (DNABERT / DNABERT-2), `bio.kmer` makes the client write overlapping k-mers. Their remote code (Nucleotide Transformer `modeling_esm.py`,
  DNABERT-2 `bert_layers.py`) does not load with transformers 5's `from_pretrained`: `Fixtures/make_dna_reference.py` builds the classes directly with
  shims and switches DNABERT-2's Triton attention off; run it with `python -I` from a scratch folder (fedora-ws: `~/.venvs/vllm`, transformers 5.22).
  The Nucleotide Transformer v1 (#1856, docs/model-support/1856.md) is a plain HF `esm` checkpoint: the script takes transformers' `EsmForMaskedLM`
  for configs without `auto_map` (fedora-ws: `~/venvs/nemo`, transformers 5.25). Its configs have no `hidden_act`; `EsmHfMapping` uses GELU (erf)
  regardless, as transformers' `EsmIntermediate` does. Models in `~/models/hf/{nucleotide-transformer-v2-{50m,100m,250m,500m}-multi-species,
  nucleotide-transformer-{500m-human-ref,500m-1000g,2.5b-1000g,2.5b-multi-species},DNABERT-2-117M,DNA_bert_6}` on fedora-ws. DNA fixtures keep
  each row's 32 most likely entries (4,096+ entry vocabularies would make the full rows megabytes).
  #1849 (docs/model-support/1849.md): Evo 1 (StripedHyena, canonical `striped_hyena`) is a causal language model with `bio.alphabet` "dna": no
  `predict_masked`; `BioSequenceModelFactory` gives it `CausalBioSequenceModelClient` (decode graph over a sequence: likelihoods,
  log-likelihood-ratio variant scores, mean-hidden embeddings). #1866: it runs a sequence in chunks of `MaxBatchTokens` rows that continue the
  states (n_past = rows done; the last logits row of a chunk predicts the next chunk's first token) and compiles the KV caches for
  `TaskLoadOptions.ContextLength` when longer than one chunk (hosting sets 4096 on every task model, so it only extends) — opt-in because Evo 131k's 3 attention blocks need ~6.4 GB at f16 for 131,072 tokens. New interface members get default implementations so the Studio / server fakes
  keep compiling. Its Hyena long convolution is the `ModalScan` op (GPU kernel `modal.slang` since #1864, one thread per channel; `HalfPrecisionMatrices` keeps `hyena.poles` / `.residues` / `.conv.weight` / `.filter.weight` f32). References: `Fixtures/make_evo_reference.py` (own
  venv: torch CPU + safetensors + einops, no transformers / flash-attn; it streams the 7B block by block in f32 with ~16 GB free); the remote code
  comes from `~/models/hf/evo-1-131k-base` (the 8k repo has none). Tiny model: artifact `models/tiny-random-evo-issue-1849.tar.gz`.
  #1850 (docs/model-support/1850.md): Evo 2 imports from vortex `.pt` checkpoints (`Evo2Importer`, Import.PyTorch; config from the evo2 YAML
  beside it or `Evo2Config`'s copy of the published ones) onto the same `striped_hyena` (+ kind `hyena_fir`). Reference: `Fixtures/make_evo2_reference.py`
  (vortex clone + own venv: torch CPU, einops, pyyaml, rich, tqdm; stubs vortex.ops, FP8 projections in f32). vortex rotates with the stored bf16
  `inv_freq`: keep `attention.rope_factors`.
  #1851 (docs/model-support/1851.md): ESMFold (`facebook/esmfold_v1`, kind `protein-structure`, `IProteinStructurePredictor`). The ESM-2 3B trunk is the
  graph `predict_structure` (`ProteinFoldingHead`: softmax(`esm_s_combine`) mix of `_tapValues` + final norm, then `esm_s_mlp`). Everything after it
  (folding trunk, structure module, heads; weights `esmfold.*`, ~693M f32 params) is host code in `Tasks/Bio/Folding`, because [L, L, C] pair
  tensors don't fit the graph IR. Pitfalls:
  - vocab.txt is in AF2 order; the ESM token of each residue comes from `vocab_list` (`bio.folding.residue_tokens`).
  - pLDDT is exposed ×100.
  - Recycled outputs differ from transformers by ~0.5 Å through distogram bin flips. Compare one pass exactly (the fixture's `no_recycles` entry)
    and the default passes loosely.
  Checkpoint in `~/models/hf/esmfold_v1` on fedora-blackwell (15.7 GB); reference `Fixtures/make_esmfold_reference.py` with `~/.venvs/hfmain`
  (needs no openfold: transformers vendors it).
- Longest input of text embedders / rerankers (#2707): `EncoderLoadDefaults.ResolveSequenceLength` (model maximum, lowered by `TaskLoadOptions.MaxSequenceLength`), not
  the batch tokens; `TextEmbedderClient.Compile(longest:)` compiles `max(batch, longest)` rows and `PackedBatchRunner.PackTokens` keeps batches of several inputs at
  the batch tokens (a longer one runs alone). Other packed encoders (classifiers, sparse / multi-vector, bio) still take `ResolveMaxLength(def, 0, MaxBatchTokens)`;
  sparse must stay capped (its [T, vocab] logits). Hosting sizes text embedders / rerankers from their graphs (`TaskFootprint`, `TextEmbedderClient.EstimateFootprint`).
  Tests: Embeddings `LongInputTests`.
- Retrieval (#26, docs/model-support.md section 35): ColBERT (`multi-vector-embedding`, `IMultiVectorEmbedder`, also an `ITextReranker`) and
  SPLADE (`sparse-embedding`, `ISparseEmbedder`) on the encoder graphs; references from `tests/Sharplight.Embeddings.Tests/Fixtures/make_retrieval_reference.py`
  (fedora-ws venv `~/venvs/retrieval`: torch, transformers, sentence-transformers 5.3, pylate 1.6), models in `~/models/hf/{colbertv2.0,
  answerai-colbert-small-v1,GTE-ModernColBERT-v1,splade-cocondenser-ensembledistil,Splade_PP_en_v1}`. Studio's Search page indexes with
  either (#220: `ISearchEncoder` per kind, `.slsx` version 2 stores sparse pairs / f16 token vectors; ColBERT also fills the *Rerank* picker). Vulkan sees every GPU of the machine
  even with `CUDA_VISIBLE_DEVICES` empty: in a session without a GPU pin it to llvmpipe (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`).
  ColPali / ColQwen2 (#221, section 35.2): `VisualRetrievalHfMapping` (`vlm.*` through the PaliGemma / Qwen2-VL mappings), `IVisualDocumentEmbedder`,
  the `embed` graph with media inputs when `late_interaction.image_prompt` is set (no decode graphs). `VisualRetrievalTests`, references
  `make_visual_retrieval_reference.py` (fedora-blackwell venv `~/venvs/colpali`, models `~/models/hf/{colpali-v1.3-hf,colqwen2-v1.0-hf}`; a full ColPali
  reference run takes about a minute). transformers' ColQwen2 numbers image rows consecutively without `position_ids`; we use M-RoPE as trained.
  ColQwen2.5 (#529): `colqwen2.5-v0.2-hf` = Sahil-Kabir/colqwen2.5-v0.2-hf, bit-identical to `Fixtures/merge_colqwen_adapter.py` on vidore's base + LoRA
  (68a2a82ba96a: `~/venvs/colpali`, models in `~/models/hf`; fedora-blackwell has the merged folder too, Vulkan rows #562); one row of its page 0 hinges on the resampler (transformers itself: 0.49), so the test allows it.
  ColModernVBERT (#560): `ColModernVBertHfMapping` (release folder `colmodernvbert-merged` and, via `Fixtures/convert_colmodernvbert.py`, `colmodernvbert-hf`,
  which has the references; fedora-ws, venv `~/venvs/vlprep`). ModernBERT's embedding norm also applies to the image rows (`decoder.embedding_norm.media`).
  ColQwen3 (#561): TomoroAI's remote-code `colqwen3` (`tomoro-colqwen3-embed-4b` on 68a2a82ba96a) maps through `VisualRetrievalHfMapping` as `qwen3_vl`;
  the DeepStack blocks ride in the packed `embed` graph's media rows (`DecoderGraphBuilder.VisualDeepstackLayers`). Its reference rebuilds the remote code on
  transformers' `Qwen3VLModel` without running it (`ColQwen3Reference`). `qwen3_vl`-typed retrievers (#571, section 35.2.1: SauerkrautLM-ColQwen3,
  tomaarsen's ColQwen3-VL-Embedding, goodman2001/colqwen3-v0.2) are routed by `HfArchitectureMappings.Find(HfConfig)` (`IsQwen3VlRetriever`: a
  `MultiVectorMask` in modules.json or a `ColQwen3` architecture); sentence-transformers chat-template prompts are rendered at import (`HfMessagePrompts`).
  Their references need sentence-transformers ≥ 6 (installed in 68a2a82ba96a's `~/venvs/colpali`).
  Page images (#528): `{"image": ...}` items on both routes (`MultiVectorInputs`), Studio's Search page indexes image files
  (`ISearchEncoder.EncodesImages`; a chunk is an image when its file name is one) and, since #534, PDFs as one rendered page per
  chunk (`PdfPageRenderer`: own `LibraryImport`s of PDFium from the bblanchon.PDFium.<OS> package picked by `StudioPdfium`, one process-wide lock;
  `IndexedChunk.IsPageImage` / `SearchHitRecord.PageImage`, `.slsx` version 3 adds a flags byte per chunk; thumbnails and *Ask* render the page again). `sharplight-studio --pdf-check`
  (#720) checks the library next to the executable; studio.yml runs `packaging/smoke/studio-pdfium-check.sh` on every RID's publish output and packages. fedora-ws has colqwen2-v1.0-hf too.
  The packaged macOS Studio (#844, docs/studio.md "PDFium check") keeps only Mach-O files in `Contents/MacOS`: everything else lives in
  `Contents/Resources/app` behind symlinks (and links back to the Mach-O files), so `AppContext.BaseDirectory` there is `Contents/Resources/app/`, not the
  executable's folder: find files beside the app through it (never `Path.GetDirectoryName(Environment.ProcessPath)`) and never write into the bundle.
  *Ask* attaches page images to vision chat models (#533: `AnswerPrompt.Build`, `ILoadedModel.CountImageTokensAsync` loads the model and counts exactly).
  HTTP (#222): both on `/v1/embeddings` (sparse `{indices, values}`, ColBERT per-token arrays; `RetrievalApi`), ColBERT also on Jina's
  `/v1/multi-vector` and as a `reranker`; hosted `embedding` models without `task` auto-detect the kind. `RetrievalKindsApiTests` (fakes),
  `RetrievalKindsRealTests` (the two real models on the CPU; fedora-blackwell has colbertv2.0 and splade-cocondenser-ensembledistil too).
  More sparse models (#223, section 35.1): DistilBERT, RoBERTa `lm_head`, ModernBERT MLM heads (`SparseHead`), sentence-transformers Routers
  with inference-free queries (`sparse_query.weight`, `SparseEmbeddingOptions.InputType` = `Query`) and Linkup SparseUp (per-token top-k pooled on the
  host). `make_retrieval_reference.py MODELS OUT name...` runs only the named models (no pylate needed for SPLADE); 68a2a82ba96a has the
  venv `~/venvs/retrieval` (sentence-transformers 6.3, no pylate) and all the test models in `~/models/hf`.
- Reranker speed (#2059, docs/benchmarks/2059.md): `TextRerankerClient` packs every pair of a call into passes of up to 8,192 tokens. Its classify
  graph gets `f16_products` on the Attention nodes (`TextRerankerClient.HalfAttentionProducts`, `PerformanceOptions.F16RerankerAttention`;
  strict precision's split-f16 attention cost 40 % of a call), and it reads the vocabulary-wide output rows of decoder rerankers from one pooled block.
  Measure with `RerankLatencyTests` (`SHARPLIGHT_EMBED_BENCH=1`, `SHARPLIGHT_RERANK_PROFILE=1`).
- Shared reranker prefix (#2074, docs/benchmarks/2074.md): decoder rerankers (Qwen3-Reranker) compute the judging prompt, instruction and query
  (up to `<Document>:`, ~70 tokens) once per pass. `TextRerankerClient.SharedPrefixSpans` widens the classify graph's `RowSpans` input to prefix
  spans [T, 4] (`Graph.PrefixSpans`: prefix first row, count, own first row, count; an `Attention` input form, CPU general path, GPU `main` / `fa`
  with `SPAN_PREFIX`, `fe` never takes them), `PackedBatchRunner` leads every pass with the prefix rows (`Run(..., prefix)`,
  `PackedSequence.AfterPrefix`: positions continue after the prefix). A pair whose tokens do not start with the prefix tokens (a tokenizer merging
  across the boundary) runs whole in the same pass. Cross-encoders read the query bidirectionally, so they keep [T, 2] spans.
  `SHARPLIGHT_RERANK_SHARED_PREFIX=0` = every pair whole (A/B). Tests: `SharedPrefixRerankTests`, `PackedSequenceTests.AttentionWithPrefixSpans` (Cpu, Vulkan / CUDA).

- DeBERTa-v2 / v3 (#196, docs/model-support.md section 38): disentangled attention is an optional last `Attention` input (f32 [T, H, 2W] c2p | p2c
  rows plus the `disentangled_index` attribute, `DisentangledAttention`; checked on RTX 4090 Vulkan + CUDA, #273). It runs on the CPU's tiled attention, which
  takes packed spans since #275 (`SHARPLIGHT_CPU_NO_TILED_SPANS=1` = the general path), and on GPU `fe` (`DIS_BIAS`, spans since #397; `SHARPLIGHT_ATTN_FE=0` = `fa`,
  `SHARPLIGHT_ATTN_DIS_FLASH=0` = `main`; CUDA and NVIDIA Vulkan, benchmarks §221, §225). `DebertaTests.Throughput` (explicit; GPU row alone: `-preEnumerateTheories
  -displayName '*vulkan")'`; `SHARPLIGHT_VK_PROFILE=2` prints GPU times, use them on a loaded host). Token
  classifiers get the `classify_tokens` graph. References: `Fixtures/make_deberta_reference.py` (Embeddings.Tests; fedora-blackwell venv
  `~/venvs/llama4`, transformers 5.24), real models in `~/models/hf/{deberta-v3-base,deberta-v3-xsmall,DeBERTa-v3-base-mnli-fever-anli,EdgeCoder-31M}`,
  tiny ones in artifact `models/tiny-deberta-v2-issue-196.tar.gz` (into `~/models/hf`); the conv-layer / split_by_punct tiny models and
  deberta-v2-xlarge (safetensors) of #276 in `models/deberta-v2-conv-issue-276.tar.gz`; its legacy (non-zip) `pytorch_model.bin` loads too since #772
  (`MaxPickleBytes` bounds only the legacy pickles, read from a growing window of the file start; storages through the mapped view, no 2 GB cap).

- Classification (#274, docs/model-support.md section 39): `ITextClassifier` / `IZeroShotTextClassifier` / `ITokenClassifier`
  (`Sharplight.Classification`) over `classify` / `classify_tokens`, scored and aggregated like the transformers pipelines; token offsets
  are found by matching decoded tokens in the text (`TokenOffsets`; the tokenizers have no offset mapping). References:
  `Fixtures/make_classification_reference.py` (Embeddings.Tests, `~/venvs/llama4`), which also writes the tiny
  `tiny-random-{bert,roberta,modernbert}-ner` models (tokenizers from `~/models/hf/{wikineural-multilingual-ner,roberta-base-go_emotions}`
  and `~/scratch/tok/modernbert`); assets in artifact `models/classification-issue-274.tar.gz`. Checked on RTX PRO 6000 Vulkan + CUDA (#281). HTTP `/v1/classify{,/zero-shot,/tokens}`.

- GLiNER (#771, docs/model-support.md section 44): `GlinerImporter` (gliner_config.json folders, DeBERTa backbone through `DebertaV2HfMapping`,
  the backbone tokenizer from a sibling folder / the HF cache) → `encoder` + `GlinerSpanHead` (`extract_entities`, 64 type rows per sequence)
  → `IEntityExtractor` / `POST /v1/classify/entities`. References `Fixtures/make_gliner_reference.py` (68a2a82ba96a venv `~/venvs/gliner`:
  gliner 0.2.30, torch CPU; `--tiny` writes the tiny models); models in `~/models/hf/gliner`, artifact `models/gliner-issue-771.tar.gz`.
  Batching (#1015): the windows of all texts share passes; span (token-level: word) rows go in groups of `WellKnown.EntityGroupRows` (32) of
  one sequence, so per-sequence types meet them in one `BatchMatMul` without a [rows, 64, D] gather; the BiLSTM runs per sequence through the
  `Lstm` op's optional `spans` input. The GPU kernel reads the recurrent weights as their [H, 4H] transpose (made at upload; f16 under
  `MatrixPrecision.Reduced`, #1858, benchmarks/1858.md) — keep that layout when touching `lstm.slang`. On CUDA, and on NVIDIA Vulkan with f16 weights (#1921), launches with at most one sequence per SM run the K split (KS = 2, 512 threads; #1894, benchmarks/1894.md, 1921.md). Head buffers are bounded by one full window, or (#1859, `EntityExtractorClient.HeadGroups`) by 64 windows of 64 words while the widest head activation (span MLP [rows, 4D] f32; token-level scorer [words, 64, 4D] f32) stays within `HeadBytes` (128 MB) — measured: no extra device memory up to 512 groups on gliner_small, +188 / +566 MB at 768 / 1024; `SHARPLIGHT_GLINER_HEAD_GROUPS=N` overrides it for measurements. A batched pass must give the one-by-one
  results (`GlinerTests.Batched_texts_give_the_entities_of_one_by_one`). `.slm` files with packaged graphs from before #1015 lack the new inputs.

- Span scoring (decision models, `ISpanScorer`, #1086): HTTP `POST /v1/score/spans` (#1115, `SpanScoringApi`) takes the prompt as segments in the
  model's own format. Typed questions (#1150): `DecisionPrompts` renders llama.cpp-style `{state, questions}` per `DecisionPromptFormat` (Clef /
  Decision 2.0, from `span_head_type`); its spec is llama.cpp's `conversion/clef.py` / `vllm_decision2.py` "systemone" templates and
  `tools/server/server-decision.cpp` (option order, validation, confidence; b12774 source in `~/src/llama.cpp-b12774` on the Mac mini), served as
  `POST /v1/systemone` (`DecisionApi`). Tests: Families.Tests `DecisionPromptTests` (token ids of the tiny models' reference prompts; the tiny
  models come from `tests/Sharplight.Families.Tests/tools/mk_tiny_{clef,vllm_decision2}.py` with the repos' `joint_schema_model.py` /
  `decision2/_vendor/dev2model` and the Qwen3.5-0.8B / Qwen3-0.6B tokenizers in `~/models/hf`, transformers 5.25: `~/venvs/diffusers` on the
  Mac mini), Serving.Tests `DecisionApiTests`. Images (#1204): with a vision tower the Qwen3.5 adapter adds `score_spans_multimodal` (mixed token /
  embedding rows as `decode_multimodal`); `SpanScoringRunner` then compiles that graph instead of `score_spans` (text prompts upload zero rows),
  `SpanScorerClient` compiles the vision encoder at the first image and maps the spans through `IMultimodalArchitecture.Assemble` (the layout
  must keep the text tokens in order). Tests: Families.Tests `ClefImageTests` (tiny-random-clef + a random tower as mmproj: layout, positions, spans) and
  `ClefImageReferenceTests` (#1249: `hf/tiny-random-clef-vl`, a Qwen3_5ForConditionalGeneration with its own tower and processor_config.json
  from `tools/mk_tiny_clef_vl.py`; scores of records with 1-2 PNG images from Clef's `encode_record` + `_encode_media`, CPU within ~1e-5;
  artifact `models/tiny-random-clef-vl-issue-1249.tar.gz`, extract into `~/models/hf`). Media "\n": Clef's `_encode_media`, llama.cpp
  b12774's `systemone` template (conversion/clef.py, read by `fill_task_joint`) and `DecisionPrompts` all put the markers and one "\n" right
  after "STATE:\n", before the state. Calibration (#1203): GGUF `decision.temperature.*` / `decision.score_bias.<n>.<level>`
  (`DecisionGgufCalibration`, clef and vllm-decision2) and Decision 2.0's `score_bias.json` (`HfDecisionPackage`) import as canonical
  `span_head.temperature.<name>` / `span_head.score_bias.<n>` (float[n]); the adapters copy them to the properties `decision_temperature.<name>` /
  `decision_score_bias.<n>` (so `.slm` keeps them), `SpanScorerClient` reads them into `DecisionCalibration` and `DecisionPrompts.Answer`
  applies them as `server-decision.cpp` `format_answer` (bias, then temperature). Clef's converter writes no temperatures; the only shipped
  calibration so far is Decision 2.0's score bias. The tiny vllm-decision2 GGUF (`~/models/gguf/tiny-random-vllm-decision2-f32.gguf`) is
  llama.cpp's `convert_hf_to_gguf.py --outtype f32` of the tiny HF package (artifact `models/tiny-random-vllm-decision2-f32-issue-1203.gguf`). Tests: Core.Tests `DecisionCalibrationTests`,
  Import.Gguf.Tests `DecisionGgufCalibrationTests`, `DecisionPromptTests` (HF, GGUF and `.slm`: softmax(reference scores + offsets)).
  Not `/v1/score`: vLLM uses that for
  cross-encoder pairs. Structure errors (no question, a question without options) are checked before the scorer runs, with the
  association rule of `SpanScorerClient.Encode`. Tests: Serving.Tests `SpanScoringApiTests` (`FakeSpanScorer`).
  #833: catalog entries for the four v2.1 releases install the backbone's config.json + spm.model as a `besideVariantFolder` companion (sibling folder
  named like its repository; `ModelPuller`), Studio's Classify page has an *Entity extraction* mode, hosted `task` models without `task` detect
  `entity-extraction` / `token-classification` by graph (`TaskKindClients.DetectTaskKind`). The Mac mini has gliner_medium / _large + backbones in
  `~/models/hf/gliner` and gliner 0.2.30 in `~/venvs/gliner-pkgs` (`PYTHONPATH=~/venvs/gliner-pkgs ~/venvs/diffusers/bin/python make_gliner_reference.py ...`).
  Token-level models (#831, `span_mode` `token_level`, knowledgator gliner-multitask-*): `GlinerSpanHead.TokenScores` (output [W, 3·64]) and the
  host `TokenDecoder` port `EntityExtractorClient.DecodeTokens`; the Mac mini has `gliner-multitask-large-v0.5`, `gliner-multitask-v1.0` (#1017, DeBERTa-v2-xlarge with the ConvLayer, 3.6 GB) and `tiny-random-gliner-token`
  (`make_gliner_reference.py --tiny-token <tiny-random-deberta-v2-v3>`) in `~/models/hf/gliner`, artifact `models/gliner-token-issue-831.tar.gz`;
  fedora-ws has both too (the full Hub snapshot with `model.{bf16,fp16}.safetensors` beside `pytorch_model.bin`: `GlinerImporter.CheckpointFile` picks one file).
  Bi-encoders (#832, section 44.1): label encoder in the checkpoint → `gliner.labels.*` weights + metadata, graph `encode_entity_types`,
  `extract_entities` takes `type_embeddings` [64, D]; no LSTM for bi-encoders (gliner never runs it); `IEntityExtractor.PrepareEntityTypesAsync`
  caches type embeddings. fedora-blackwell has the venv `~/venvs/gliner` too; run the reference script from `~/models/hf/gliner` (the tiny
  bi-encoder names its label encoder by folder); gliner-bi-small-v1.0 needs `all-MiniLM-L6-v2` as a sibling folder.
  ModernBERT / Ettin text encoders (#1167, gliner-bi-*-v2.0, modern-gliner-bi-*-v1.0): the canonical bidirectional `decoder`, GLiNER graphs from
  `DecoderGraphBuilder` / `DecoderAdapter`; `gliner.word_prefix_space` for tokenizers with ByteLevel `add_prefix_space` (since #1212 the byte-level
  BPE applies that flag itself, `tokenizer.byte_level_prefix_space`; the GLiNER key stays for older packages). fedora-ws has the six models and `all-MiniLM-L12-v2` in `~/models/hf/gliner`.
- Bio sequence HTTP (#1832, #1847): `/v1/bio/embeddings|predict|variants|contacts` (`BioSequenceApi`, host task models only), Sharplight.Serving.Tests `BioSequenceApiRealTests`
  (ESM-2 8M from `~/models/hf/esm2_t6_8M_UR50D`, reference fixture linked from Embeddings.Tests) and `BioSequenceApiTests` (fake model; contacts).
- ESMFold's folding trunk on GPUs (#1870): `Architectures/FoldingTrunkGraph` builds the 48 blocks with static shapes for one padded length (multiple
  of 64; `DeviceFoldingTrunk` keeps compiled lengths while Σ P² ≤ 2 · 512², #1920 — a new length costs 3-4 s of host lowering (since #1951 plus a one-time NVRTC compile of the structure module's shape-specialized kernels per machine and length), the
  weights are shared between lengths). Since #1920 the graph is a whole pass: recycling norms + distogram /
  relative-position embeddings (i32 `Gather` inputs), `trunk2sm`, the structure module's `layer_norm_z` + IPA `linear_b`, and the aligned-error
  head; the recycled raw s / z come back in the padded layout and go in again untouched (`EsmFold.RunOnDevice`). Since #1951 the structure
  module's blocks, angle net and atom14 are in the same graph (`Architectures/FoldingStructureGraph`): frames as quaternion [P, 4] + translation
  [P, 3, 1] (rotation = outer(q) [P, 16] · constant [16, 9] / |q|²), IPA logits one f32 `BatchMatMul` of augmented [q | w_h·q_p] · [k | k_p]ᵀ
  plus −½ w_h ‖k_p‖² per key (the ‖q_p‖² term drops in the softmax), materialized weights [h, P, P] (the pair aggregation needs them: one
  [h, P] · [P, C_z] product per residue), residue-type tables as host inputs (`FoldingStructureGraph.ResidueTables`: default frames, one-hot
  atom groups, homogeneous literature positions × mask); a pass outputs atom14 [P, 42] and the state [P, 384]; host: distogram bins, pLDDT.
  The host path (CPU) keeps the same arithmetic in `EsmFold.Run` / `StructureModule`; `FoldingTrunkGraphTests` compares every graph output
  over two passes (the structure module against `StructureModule.Run` on the graph's own inputs). Padded keys get a -30000 bias, the triangle multiplications
  a pair mask, so the real rows equal the unpadded host trunk (`FoldingTrunkGraphTests`: random weights, CPU and GPU graph vs `FoldingTrunkBlock`,
  ~1e-6). The folding head's weights (`esmfold.*`) are exempt from `HalfOnGpu` (`HalfPrecisionMatrices`): f16 weights moved recycled structures by
  1.7 Å Cα. `SHARPLIGHT_FOLDING_DEVICE_TRUNK=0|1` forces host / graph. Timing: `ProteinStructureTimingTests` (opt-in `SHARPLIGHT_FOLD_BENCH=1`).
  The sequence and triangle attentions are one batched `Attention` op each with a per-head mask [H, R, L] (#1919, `BatchedAttention.HasHeadMask`:
  row i of the pair is sequence i, the pair bias + key-padding bias [h, j, k] is shared by every i), so the [i, h, j, k] logits are never written
  and q / k / v stay in the linears' [i·j, h, d] rows.
- Protein structure HTTP (#1871): `/v1/bio/structure` (same `BioSequenceApi`, `IProteinStructurePredictor` host task models), Sharplight.Serving.Tests
  `BioStructureApiTests` (fake helix predictor) and `BioStructureApiRealTests` (`~/models/hf/esmfold_v1`: config.json + the 8.4 GB `pytorch_model.bin`, the
  only weights file on the Hub; one pass of the 33-residue sequence of Embeddings.Tests' `esmfold_v1.json` on the CPU, skipped without it).
