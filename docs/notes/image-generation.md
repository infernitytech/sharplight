# Image and video generation

Agent notes moved from CLAUDE.md (#1065). Diffusion tiny assets, CogVideoX, Mochi, the bundled FFmpeg of Sharplight.Video. Coverage: docs/model-support.md sections 15 and 18.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- Denoiser precision (#2558, docs/benchmarks/2558.md): build a denoiser's graph (the transformer / U-Net a sampler evaluates per step) with
  `DenoiserGraphs.Builder(name, weights)`, not `new GraphBuilder`: its MatMuls get `quantized_activations` = false, so quantized weights
  run the f16 tensor-core GEMMs instead of the int8 (q8_1) / FP4 activation forms (MiniMax H3 t2va +4-5 dB). Don't use `f32_activations` /
  `F32MatMulActivations` for that: it also bars the f16 GEMMs, and K-quant products fall to the f32 SIMT `gemm_wide` (2.4-2.6x the step).
  `PerformanceOptions.QuantizedDenoiserActivations` opts back in. Speech flow-matching estimators (F5, Chatterbox, token2wav) are not marked.
- Image generation tiny assets (#18, docs/model-support.md section 15): `tools/make-tiny-{diffusion-models,sd3,zimage,flux,flux2}.py`, `make-tiny-lora.py`,
  `make-flux-controlnet-references.py`; FLUX.1 / SD3 tokenizers are gated, so pass `--tokenizers` a folder with `tokenizer/` (openai/clip-vit-large-patch14)
  and `tokenizer_2/` (google/t5-v1_1-xxl), FLUX.2 Klein's `--tokenizer` a folder with Qwen3-0.6B's tokenizer in `tokenizer/`. 68a2a82ba96a has the venv
  `~/venvs/diffusers` (diffusers 0.43, torch CPU, peft) and the assets; artifact `models/tiny-imagegen-lora-controlnet-issue-18.tar.gz` (into `~/models`).
  Tiny references must be well-conditioned (#1537): check that diffusers' float32 and float64 images agree far above the test's threshold
  (the old SDXL tiny LoRA: ~47 dB, which made its 40 dB test pass or fail per machine). Tiny SDXL + its LoRA: artifact `models/tiny-sdxl-lora-issue-1537.tar.gz`.
  `ImageGeneration.Tests` run CUDA cases only with `SHARPLIGHT_TEST_CUDA=1`. FLUX ControlNets (`FluxControlNetCheckpoint`) take the control image's VAE
  latents (`DiffusionGraphs.ControlLatent`, component config `controlLatent`), UNet ControlNets its pixels. Union / XLabs / multi-ControlNet (#721):
  `tools/make-flux-controlnet-kinds-references.py` (writes `controlnet-{union,xlabs,multi}/` and a 3-dual-block `dev3/` next to `controlnet/`;
  `TinyFluxControlNetKindsTests`); further ControlNets come by roles `controlnet:2`, ... and live under `controlnet2.*` (`ControlNetHyperParameters.PrefixOf`).
  diffusers' FLUX multi pipeline with one net and several images needs per-image `control_guidance_start` / `_end` lists, else it runs only the first image.
  UNet multi-ControlNet (#841): `tools/make-tiny-multi-controlnet-references.py` writes `controlnet/`, `controlnet2/` and `controlnet-reference/` into
  `~/models/sd/tiny-random-sd` (seconds on the CPU; `TinyMultiControlNetTests`); the set's `denoise_control` takes [N, 3·K, H, W] / [N, K] (`controlPerRow`).
  SD3 ControlNets (#784, `Sd3ControlNetCheckpoint`, `TinySd3ControlNetTests`): `tools/make-sd3-controlnet-references.py` writes `sd3/controlnet-instantx/`,
  `sd35/controlnet-large{,2}/` and `sd35/controlnet-multi/` under `~/models/sd3/tiny-random-sd3` (fedora-blackwell has `~/venvs/diffusers` too). diffusers
  scales the control latents without the VAE shift and zeroes the ControlNet's pooled text when `force_zeros_for_pooled_projection` (default true).
  Inpainting ControlNets (#842, `extra_conditioning_channels` 1, `sd3/controlnet-inpaint/`, artifact `models/tiny-sd3-controlnet-inpaint-issue-842.tar.gz` into `~/models`): `control_latent` carries 16 latent + 1 mask channels; the
  request's Image + Mask are the condition (`DiffusionRun.ControlMask`); the inpainting pipeline always shifts and always zeroes pooled text.
  Real SD3 ControlNets (#840, `Sd3ControlNetRealTests`, docs/model-support/840.md): `tools/make-sd3-controlnet-real-references.py` (f32 on CUDA,
  `--mask` for the inpainting pipeline); 9031898e6dc8 has `~/models/sd3/stable-diffusion-3-medium-diffusers` (ungated mirror),
  `stable-diffusion-3.5-large-companions` + `-gguf` (Q8_0), the ControlNets and `*-reference` folders in `~/models/sd3/controlnet`, and the venv
  `~/venvs/diffusers-cuda` (torch cu130, diffusers 0.43); references: artifact `models/sd3-controlnet-real-refs-issue-840.tar.gz` (into
  `~/models/sd3/controlnet`). Graph checks need realistic inputs (prompt embeddings, noised control latents): on random ones SD3 ControlNets
  move the prediction by ~1e-4 only. `--control-encoding half-byte-range` (#1744) writes the SD3.5 Large Canny card's encoding
  (`ControlImageEncoding.HalfByteRange`, case `large-canny-card`, folder `sd35-large-canny-card-reference`, artifact
  `models/sd3-controlnet-real-refs-issue-1744.tar.gz`).
  Real-weight checks (#719): 68a2a82ba96a has FLUX.1-dev (city96 Q8_0 GGUF + companions in `~/models/flux/gguf{,-dev}`, the dev folder without
  transformer weights), InstantX's Canny ControlNet, SD3.5 Medium, Z-Image-Turbo and FLUX.2 Klein 4B folders and `~/models/lora/<id>` (RealLoraTests);
  its HF token reaches the gated BFL repos, not stabilityai's (use the ungated SD3.5 mirror). `~/venvs/diffusers-cuda` (torch cu132, diffusers 0.43)
  writes the references on the GPU: f32 on the CPU is too slow (diffusers dequantizes GGUFs on every call) and the runner's cgroup caps RAM at 125 GB.
  The references (no weights) are artifact `models/imagegen-real-refs-issue-719.tar.gz` (into `~/models`).
  fedora-blackwell has the same layout (#769, Vulkan and CUDA run there): the ungated SD3.5 mirror names its VAE folder `vae copy` (rename it
  `vae`); `hf download --include` with several patterns left out the root `model_index.json` of all three folders (fetch it by name); ae.safetensors from FLUX.1-schnell, clip_l from comfyanonymous/flux_text_encoders,
  the Z-Image GGUF from unsloth/Z-Image-Turbo-GGUF. Vulkan runs need `SHARPLIGHT_VK_DEVICES=0` (the NVIDIA GPU; RADV / llvmpipe are listed too).

- CogVideoX (#19, docs/model-support.md 18): tiny pipelines from `tools/make-tiny-cogvideox.py --variant 2b|5b` (~/venvs/diffusers; the T5
  tokenizer folder is copied from `~/models/video/CogVideoX-2b/tokenizer`, spiece.model only, as released), real-model references from
  `tools/make-cogvideox-references.py` (f32 on CUDA; ~35 GB host RAM for the 5B, so nothing big beside it). fedora-blackwell has CogVideoX-2b / -5b
  and their references in `~/models/video`. Graphs with branches that depend only on an input (the VAE's latent-derived norm maps) need
  `GraphBuilder.After` to keep the scheduler from computing them all up front (100 GB → 26 GB activations there).
  I2V / 1.5 (#765): `--variant 5b-i2v|1.5|1.5-i2v` (artifact `models/cogvideox-tiny-i2v-15-issue-765.tar.gz`; `--tokenizer` = any copy of the
  spiece.model folder, e.g. the tiny 2b's). The references replace diffusers' posterior sampling of the start image by its mean (the engine's
  choice); `make-cogvideox-references.py --device cpu` dry-runs on tiny folders. Vulkan on the Mac mini: build the test project with
  `-p:SharplightBundleMoltenVK=true`; `TinyCogVideoXTests` also has `metal` cases. Their flaky VAE decode (#827) was rows_split's GroupNorm reading
  its workgroup sum after a barrier on both Apple paths (fixed by #967 and the Metal keep-locals option).
  Real I2V / 1.5 checkpoints (#826): fedora-blackwell has CogVideoX-5b-I2V, CogVideoX1.5-5B, CogVideoX1.5-5B-I2V and
  `cogvideox-{5b-i2v,1.5-5b,1.5-5b-i2v}-reference` in `~/models/video` (artifact `references/cogvideox-i2v-15-references-issue-826.tar.gz`).
  The 1.5 references are at 720×480 × 49 frames: diffusers' f32 VAE decode at 1360×768 does not fit 95 GB. Each reference takes ~45-50 GB
  host RAM and ~4-7 min. To run one variant of `CogVideoXTests` alone, point `SHARPLIGHT_VIDEO_ROOT` at a folder of symlinks to just its
  model and reference folders (the 2b / 5b cases otherwise run too).
  #767: `tools/make-tiny-cogvideox-extras.py` (after make-tiny-cogvideox.py) adds the single files (diffusers / ComfyUI / SAT names, GGUF), a
  `tiled/` folder whose VAE sample size gives 48 × 40 tiles and the dynamic-guidance / tiled references (no artifact needed: it runs in seconds).
  Spatial decode tiles are rebuilt per tile size through the adapter dimension `VideoDiffusionGraphs.DecodeTileDimension` (VAE graphs only,
  unclamped frames: diffusers blends tiles before clamping). Preview factors: `tools/fit-cogvideox-latent-rgb.py` (fits any VAE the same way).
  HunyuanVideo / LTX 0.9.0 / Mochi previews use ComfyUI's factors unchanged (`VideoLatentRgbFactors`, #837: its `process_in` space is our
  model space); Wan (one table for the first latent frame, one for the later ones: `VideoConfigKeys.LaterFrameRgbFactors`) and the LTX 0.9.5+
  VAE are refitted (#1010) with `tools/fit-video-latent-rgb.py FAMILY VAE_FOLDER IMAGE_DIR --factors <C# array body>` (static clips of photos, e.g.
  Imagenette 320 px; prints the given table's error on the first / later latent frames, training and held-out, and the fitted tables).
  `VideoPreviewColourTests` compares the last step's previews with the decoded frames on the real models (CUDA / Vulkan; no references needed).
  `VideoPreviewTests` checks one preview per latent frame on the tiny pipelines (tiny HunyuanVideo / LTX: `tools/make-tiny-hunyuan-video.py`
  with the tokenizers of hunyuanvideo-community/HunyuanVideo, `make-tiny-ltx.py --tokenizer <any T5 spiece folder>`, seconds each).

- Mochi 1 (#764, docs/model-support.md 18): tiny pipeline from `tools/make-tiny-mochi.py` (~/venvs/diffusers; `--tokenizer` = genmo/mochi-1-preview's
  `tokenizer/` folder, in `~/models/video/mochi-1-preview/tokenizer` on the Mac mini and fedora-blackwell), real-model references `tools/make-mochi-references.py` (f32 on CUDA,
  ~45 GB VRAM / ~70 GB host; `--resident`: everything on the GPU, 70.4 GiB peak, 19.5 GB host, #824). genmo/mochi-1-preview is gone from the
  Hub (404, #824): download the identical community copy `Hallex1/mochi-1-preview` with `--exclude '*.bf16*' --exclude '*-of-00002.safetensors'`
  (references: artifact `models/mochi-1-preview-refs-issue-824.tar.gz`). Mochi's scheduler is inverted: the `denoise` graph takes σ · 1000 and returns ε − x₀ (negated), so the generic flow
  Euler runs it. `DiffusersFolder.AddComponent` skips `.fp16` / `.bf16` variant shards when plain ones sit beside them.

- Sharplight.Video.Tests (BundledFfmpegTests) needs the bundled FFmpeg libraries in `native/ffmpeg/out/<rid>/` (gitignored, so needed
  once per checkout): without any of them it skips, but fails in CI (`CI` set) or with `SHARPLIGHT_REQUIRE_BUNDLED_FFMPEG=1` (#377). Fastest route for linux-x64:
  `multiclaude artifact get builds/sharplight-native-ffmpeg-9.0.2-linux-x64.tar.gz native/ffmpeg/out -x`
  (built by `native/ffmpeg/build.sh`; rebuild and re-upload when the FFmpeg pins in third_party/sources.json change).
  To build it yourself (~10 min): `ZIG=$(native/sharplight_audio/install-zig.sh ~/.local/share/sharplight/zig | tail -1)
  native/ffmpeg/build.sh linux-x64 --jobs 16` (needs cmake, ninja, a host cc (for nasm), pkg-config, python3-venv).
- FFmpeg.AutoGen and `sws_scale` (#1185): never call `ffmpeg.sws_scale`; call `FfmpegPlanes.Scale`. The binding is a delegate taking `byte*[]`,
  and the .NET 11 rc.3 delegate marshaller passes pointer-element arrays wrongly (element 0 mangled, the rest zero, nothing copied back; `int[]` is
  fine). That gave "bad src/dst image pointers", black frames (6.4 dB round trips) and segfaults in Video.Tests on rc.3, while 11.0.0 GA was fine.
  `FfmpegPlanes.Scale` pins the arrays and calls the export through a `delegate* unmanaged`, which works on both. Avoid any other FFmpeg.AutoGen
  binding with a `T*[]` parameter the same way (`FfmpegLoader.Export`). Build plane / stride arrays with `FfmpegPlanes.Data` / `Strides` / `Packed`:
  always 4 entries (FFmpeg reads 4 planes), and a frame's planes are read through its address, not FFmpeg.AutoGen's by-value `byte_ptrArray8` →
  `byte*[]` conversion; indexing in place (`frame->data[0] = ...`) is fine. To check a runtime-specific failure, run the built test dll on another
  runtime: unpack the runtime tarball and `DOTNET_ROOT=<dir> <dir>/dotnet exec --fx-version <version> Sharplight.Video.Tests.dll`.

- Prepared at load (#1474, docs/benchmarks/1474.md): `IImageGenerator` / `IVideoGenerator` `PrepareAsync` is compile-only — it compiles the graphs
  of a plain text-to-image (text-to-video) request at the native / default size through the same `Compiled` cache the request uses (so the key
  must match: native size = `null` dimensions) and runs nothing. A new graph a plain request needs at the native size belongs in `Prepare`
  too, or `WarmUpTests.FirstImageCompilesNothing` fails. Requests at other sizes, with input / control / reference images or the tiny
  autoencoder compile their graphs on first use. Models that alternate stages (`_releaseTextEncoders`, `_holdOneStage`) compile only the
  text encoders, since the first request releases everything else before encoding.
- MiniMax H3 (#2289, docs/model-support/2289.md): transformer only so far. Tiny transformers and diffusers references from
  `~/venvs/diffusers/bin/python tools/make-tiny-minimax-h3.py` (seconds; diffusers ≥ 0.43 has the classes) into
  `~/models/video/tiny-random-minimax-h3` (`Env.TinyMiniMaxH3`; artifact `models/tiny-random-minimax-h3-issue-2289.tar.gz`). The tool converts
  diffusers' state dict to the original layout the files use (`to_q/k/v` → `qkv_proj`, `ff.net.0.proj` [value; gate] → `mlp.fc1` [gate; value]).
  The graph's row order differs from diffusers' packed order on purpose (positions are an input, attention has no mask): compare through the
  `text_indices` / `video_indices` / `audio_indices` of `reference/index.json`. The released GGUFs carry no metadata: hyper-parameters come from
  shapes, rotary frequencies from the length of `rope.inv_freq`, the variant from the file name.
  Text encoder (#2338, docs/model-support/2338.md): the released Qwen3-VL-32B files are cut to 50 layers in transformers' names (also the GGUF,
  no metadata) and load through `MiniMaxH3TextEncoderCheckpoint` with the embedded Qwen3-VL tokenizer; tiny model and transformers references
  from `~/venvs/diffusers-cuda/bin/python tools/make-tiny-minimax-h3-text-encoder.py` into `~/models/video/tiny-random-minimax-h3-te`
  (`Env.TinyMiniMaxH3TextEncoder`; artifact `models/tiny-random-minimax-h3-te-issue-2338.tar.gz`; the tokenizer comes from
  `~/models/hf/Qwen3-VL-32B-Instruct-tokenizer`). gguf-py cannot quantize K-quants: the tool writes random valid blocks and gives the reference
  their dequantized values.
  Pictures in the encoder (#2357, docs/model-support/2357.md): the tiny tower must look like Qwen3-VL's where the shapes say nothing (27 blocks,
  16 heads, DeepStack [8, 16, 24]; other depths are refused), and the cut must lie above the DeepStack layers (transformers' `hidden_states[k]`
  for k ≤ 3 omit layer k−1's DeepStack block); the tool now writes 5 layers cut after 4 and picture cases built by diffusers'
  `_build_presentation` (artifact `models/tiny-random-minimax-h3-te-issue-2357.tar.gz`).
  Reference videos (#2367, docs/model-support/2367.md): the tool adds a video case through diffusers' own `_gather_vision_features` (frame
  sampling) with Qwen3-VL's video processor built from its release config (`VIDEO_PROCESSOR`: 4,096 … 25,165,824 pixels over all frames;
  the 32B tokenizer folder has no video_preprocessor_config.json); artifact `models/tiny-random-minimax-h3-te-issue-2367.tar.gz` (earlier
  files unchanged). Qwen3-VL's video resize is not Qwen2-VL's (`VisionPreprocessor.ProcessQwen3VideoFrames`, not `ProcessVideo`): its bounds
  cover the whole clip and the frame count enters `smart_resize`.
  Precision of the picture rows (#2557, docs/benchmarks/2557.md): large pictures have rows on a knife edge — an f16 / TF32 rounding of the
  tower's inputs grows a massive-activation row in the language model (ref2va row 283). The generator compiles the tower at
  `MatrixPrecision.Full` (`TaskModel.CompileComponentFullPrecision`), and transformers references must keep cuDNN TF32 off (PyTorch's default is on
  for the patch-embedding conv). Per-layer comparisons: `tools/minimax-h3-text-encoder-states.py`. The text encoder's int8 activations
  are #2982.
- MiniMax H3 video VAE (#2336, docs/model-support/2336.md): tiny VAE and references from `tools/make-tiny-minimax-h3-vae.py` into
  `tiny-random-minimax-h3/video_vae` (needs the tiny transformer beside it: the tests load the VAE as the transformer's `vae` companion;
  artifact `models/tiny-random-minimax-h3-issue-2336.tar.gz` has both, `models/minimax-h3-vae-reference-issue-2336.tar.gz` the released VAE's
  references). With
  `--real <MiniMaxAI vae folder>` it writes references of the released VAE into `~/models/video/minimax-h3-vae/reference`, which
  `ReleasedVaeMatchesDiffusers` compares with Comfy-Org's f16 file there (CPU, minutes). The graphs are per spatial tile and temporal chunk;
  tiling / chunking / blends live in `MiniMaxH3VideoVae` (host), so the generator compiles the three graphs once per tile size. Tiling changes
  the output (the decoder attends over the whole tile), so it is on by default, as in the release.
- MiniMax H3 audio VAE (#2337, docs/model-support/2337.md): a companion file (role `audio-vae`, `MiniMaxH3CompanionAdapter`), mono graphs —
  stereo is two runs. Tiny VAE + references from `~/venvs/diffusers/bin/python tools/make-tiny-minimax-h3-audio-vae.py` (own tool and test class
  `TinyMiniMaxH3AudioVaeTests`, so the parallel VAE / text-encoder issues don't touch the same lines) into `tiny-random-minimax-h3/audio-vae`; `--real`
  writes references of the released fp32 file. Loading the released file in diffusers needs its folded weights split back into `weight_g` = ‖w‖ /
  `weight_v` = w (the tool does it). The decode graph's `edges` and the encode graph's `spans` are inputs the caller fills.
- MiniMax H3 generator (#2339, docs/model-support/2339.md): `MiniMaxH3VideoGenerator` (Core/Architectures, its factory registered after the
  composite adapter). The end-to-end check is `TinyMiniMaxH3PipelineTests` on `~/venvs/diffusers/bin/python tools/make-tiny-minimax-h3-pipeline.py`
  (~20 s; a ComfyUI-layout tree `~/models/video/tiny-random-minimax-h3-pipeline`, `Env.TinyMiniMaxH3Pipeline`; artifact
  `models/tiny-random-minimax-h3-pipeline-issue-2376.tar.gz` (#2376: reference videos presented to the text encoder; the -2339 archive has the
  older ref2va_video reference); needs `~/models/hf/Qwen3-VL-32B-Instruct-tokenizer` like the text-encoder tool — its
  `video_preprocessor_config.json` too, else the tool falls back to the same values).
  The reference is assembled from diffusers' own blocks, not `MiniMaxH3ModularPipeline(...)`, because the engine must be fed the same noise:
  the test hooks `Noise` (streams `audio`, `posterior:i`, `condition:i`) and `ReferenceImageShortEdge` / `CanvasShortEdge` / `CanvasMaxPixels`
  (tiny canvases) are internal members of the generator. `VideoGenerationOptions.Steps` = sigma grid points (evaluations + 1). The tiny text
  encoder must have a 24- or 27-block tower (head count and DeepStack layers are not in the file); a stale `tiny-random-minimax-h3-te` from
  before #2357 fails `TinyMiniMaxH3TextEncoderTests` with "vision tower has 2 blocks" — rerun its tool.
- MiniMax H3 released weights (#2341, docs/model-support/2341.md): files in a ComfyUI tree `~/models/video/MiniMax-H3`
  (`diffusion_models/`, `text_encoders/`, `vae/`; MiniMaxAI's repo in `diffusers/` for configs). References:
  `~/venvs/diffusers/bin/python tools/minimax-h3-released-reference.py --quant Q4_K|Q8_0 [--cases t2va,fl2va,ref2va] [--offload]` into
  `reference-<quant>/` (Q4_K all resident ~40 GiB, the Qwen3-VL reference encoder alone ~53 GiB first; Q8_0 needs `--offload`); then
  `SHARPLIGHT_TEST_CUDA=1 SHARPLIGHT_MINIMAX_H3_QUANT=<quant>` `MiniMaxH3ReleasedTests` (`SHARPLIGHT_MINIMAX_H3_DUMP=<dir>` writes frames
  and arrays). The generator's internal `Inspect` hook hands the test every intermediate (context, predictions, latents). The published
  files are stacked `[q; k; v]` — `--layout-check` compares diffusers' `stacked` / `interleaved` converters if that is ever in doubt.
