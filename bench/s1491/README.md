# #1491 vision transformer matrix: Sharplight vs ONNX Runtime vs TensorRT on ONNX ViTs

Two widely used vision transformers as ONNX files, each at fp32 / fp16 / int8, on every engine x backend of one machine
(fedora-blackwell: RTX PRO 6000 Blackwell Max-Q 96 GB, Ryzen 9 9950X), at batch 1 / 8 / 32. The model of the matrix is #1292's
LLM matrix: a manifest, one runner, same inputs for every engine, a quality gate, two passes and `best_pass.py`, the report as
charts (docs/benchmarks/1491.md). Metal rows (Sharplight Metal vs ORT CoreML EP / CPU on the Mac mini) are #1493.

| file | what |
| --- | --- |
| `models.tsv` | the ONNX files: Hub repo, revision and SHA-256 per file; the two int8 QDQ files are made by `prepare.py` |
| `prepare.py` | downloads and checks the files, picks the test / calibration images, writes inputs, ORT CPU fp32 references, the QDQ files, ORT CPU's own same-file quality (`ref/quality.json`) and the OnnxBench manifests |
| `common.py` | shared by every venv: manifest, paths, timing statistics (median, nearest-rank p90), quality gate |
| `ort_cell.py` | one ONNX Runtime cell: CPU EP, CUDA EP or TensorRT EP |
| `trt_cell.py` | one native TensorRT cell (Python API, engine built from the ONNX file; build time recorded separately) |
| `matrix.py` | runs every cell of this host, one process per cell, GPU / CPU quiet gate (the `s234_gate.sh` rule), writes `cells/*.json` and `status.tsv` |
| `best_pass.py` | merges passes: per model x precision x engine the pass with the most gate-passing cells, then the higher geometric mean |
| `report.py` | docs/benchmarks/1491.md's charts, tables, tally, gap list and build times (line charts of `bench/s1292/simple_report.py`) |
| `run.sh` | `prepare`, `pass1`, `pass2`, `merge` |
| `test_s1491.py` | unit tests of the gate, timing, best_pass and the report (`python3 bench/s1491/test_s1491.py`) |

## Models and files (searched on huggingface.co, 2026-12-05)

| model | file | source |
| --- | --- | --- |
| ViT-B/16 (`google/vit-base-patch16-224`, ImageNet-1k classifier, 224 x 224, 197 tokens) | fp32 / fp16 / int8 dynamic | `Xenova/vit-base-patch16-224` (`onnx/model.onnx`, `model_fp16.onnx`, `model_quantized.onnx`) |
| | int8 static QDQ | made by `prepare.py` from the fp32 file |
| DINOv2 ViT-L/14 (`facebook/dinov2-large`, 304 M parameters, 224 x 224, 257 tokens; output `last_hidden_state`) | fp32 / fp16 / int8 dynamic | `onnx-community/dinov2-large` (`onnx/model.onnx`, `model_fp16.onnx`, `model_int8.onnx`) |
| | int8 static QDQ | made by `prepare.py` |

Both Hub exports have a dynamic batch, so no Optimum export was needed; of the two larger candidates DINOv2-L was taken because its
ready export is a single image tower with fp32 / fp16 / int8 files of the same revision. Revisions and SHA-256 are in `models.tsv`; `prepare.py` refuses
a file whose hash differs. DINOv2 runs at its preprocessor's 224 x 224 crop (shortest edge 256, bicubic, center crop), ViT at 224 x 224.

The int8 files:

- **int8 dynamic** (`int8-dyn`): the Hub's `quantize_dynamic` files (DynamicQuantizeLinear + MatMulInteger / ConvInteger, int8 weights,
  per-batch activation scales). TensorRT cannot parse them (n/a).
- **int8 static QDQ** (`int8-qdq`): `quantize_static`, QDQ format, symmetric int8 activations (per tensor) and weights (per channel),
  MinMax calibration on 100 Imagenette val images (disjoint from the 32 test images), on every weight GEMM except the MLP down
  projections (their GELU-output input has outliers a per-tensor scale can't hold; quantizing them gives cosine 0.60 (ViT-B) / -0.02
  (DINOv2-L) against fp32). Attention's activation x activation MatMuls and the biases stay float. This is the int8 file
  TensorRT and the ORT TensorRT EP run (explicit quantization).

Images: `$IMAGENET_VAL` (default `~/data/imagenette/imagenette2-320/val`, the Imagenette subset of ImageNet val, 10 classes); the test
images are round-robin over the classes, batch B uses the first B of them (`ref/images.txt`).

## Engines

| engine | backends | how |
| --- | --- | --- |
| Sharplight | CUDA, Vulkan, CPU | `bench/onnx/OnnxBench` (this checkout, Release): import, compile, run; GPU cells with `--fast-precision` (below) |
| ONNX Runtime 1.32.0 (`onnxruntime-gpu`, Python API) | CUDA EP, TensorRT EP, CPU EP | `ort_cell.py`; no Vulkan EP exists: n/a |
| TensorRT 10.16 (`tensorrt-cu13` wheels, Python API) | CUDA | `trt_cell.py`; the same parse + build `trtexec --onnx ... [--fp16 \| --int8]` does |

- **Precision class**: ORT's CUDA EP and TensorRT run every f32 GEMM on TF32 tensor cores by default (all of the fp32 file, and the
  parts of the fp16 / int8 files that stay f32, e.g. DINOv2's fp16 file keeps its MLP down projections in f32). So every Sharplight GPU
  cell runs its TF32-class `MatrixPrecision.Fast` (`--fast-precision`; same quality gate); `matrix.py --sharplight-strict` measures the
  default Strict (split-f16 GEMMs at ~fp32 accuracy: batch 8 1.0-2.0x slower on these files, e.g. DINOv2-L fp16 23.5 vs 16.4 ms). CPU:
  plain fp32 everywhere.
- **fp16**: Sharplight, ORT CUDA EP and ORT CPU EP run the fp16 file. TensorRT and the ORT TensorRT EP build fp16 the TensorRT way: the
  fp32 file with the FP16 builder flag (`trt_fp16_enable`). Both exports spell LayerNorm as Pow / ReduceMean (pre-opset-17), which
  overflows in fp16 inside TensorRT (ViT-B cosine -0.07): `trt_cell.py` pins the Pow / Reduce / eps-Add / Sqrt layers to fp32 (what
  TensorRT's warning asks for; 125 / 245 layers) and the EP gets `trt_layer_norm_fp32_fallback`.
- **TensorRT 11.5** (the newest wheel) builds strongly typed networks only: no FP16 / INT8 flags, the fp16 engine must come from the fp16
  file, and there the same LayerNorm overflow breaks ViT-B (cosine -0.07). Its fp32 engine was 1 % faster than 10.16's at batch 8. The
  ORT TensorRT EP links TensorRT 10 too, so both TensorRT rows use 10.16.
- **int8**: everybody runs the same file. TensorRT / TensorRT EP: the QDQ file with the INT8 flag (no FP16 flag, so the float layers
  stay fp32 as in the other engines).
- One engine per batch size for TensorRT and the TensorRT EP (profile min = opt = max), no engine / timing cache: the build times are
  cold builds.

## Protocol

- Same input tensors for every engine (the `ref/<model>.b<B>.in0.bin` files).
- Timed: one inference with the input resident on the device and the output copied to the host (ORT: IOBinding with a CUDA OrtValue
  input; TensorRT: `execute_async_v3` + async D2H copy + stream sync; Sharplight: `Run` + `GetOutput`). Warm-up: the first (parity)
  run plus 2 s; then up to 200 timed runs within 120 s on the GPU (60 s on the CPU), at least 30 on the GPU and 10 on the CPU (pass 1: 30; a DINOv2-L batch-32 run takes 2-8 s on the CPU). Median, nearest-rank p90 and
  images/s = batch / median.
- Quality gate on every cell's own output (`common.gate`, per image): cosine against ORT CPU fp32 >= 0.9999 (fp32) / 0.999 (fp16) /
  0.95 (int8) and, for the ViT classifier, top-1 agreement 100 % (fp32 / fp16) / 85 % (int8). An int8 file that is worse than that on
  ORT CPU itself (DINOv2-L dynamic: 0.82, QDQ: 0.94) gets ORT CPU's own result minus 0.06 as its bar: the engine must be as good as
  ORT CPU on the same file, within the spread of such a lossy file. #1696 measured that spread on DINOv2-L's dynamic file: under 1e-4
  input noise ORT CPU's own worst-image cosine has sd 0.018 / 0.027 at batch 8 / 32, and Sharplight CPU's 0.822 ± 0.012 / 0.802 ± 0.018
  match it. The first margin, 0.02, failed Sharplight CPU's unperturbed 0.766 at batch 8. `matrix.py --out DIR --regate` re-applies a
  changed gate to stored cells. A cell that fails is `failed` in `status.tsv` and an x in the charts, never a speed.
- Quiet gate (`s234_gate.sh`'s rule): a GPU cell starts when the GPU's utilization stayed <= 6 % over 5 s, and repeats (up to 3 tries)
  when other processes used more than 6 % of the SMs while it ran (`nvidia-smi pmon`); CPU cells wait (at most 3 min) for a 1-minute
  load average <= 16 (the host gate the humans set for #1452 on this shared machine). Every cell keeps its foreign SM %, median SM clock, power and load in `cells/*.json`. GPU clocks are not locked
  (no root), as in the earlier bench tools: the cell JSON records the clock it ran at.
- Two passes; `best_pass.py` keeps per model x precision x engine the better pass (most gate-passing cells, then the higher
  geometric mean over the batches), as #1292 does.

## Setup and running

```bash
uv venv ~/venvs/vitbench -p 3.12
uv pip install -p ~/venvs/vitbench onnxruntime-gpu==1.32.0 tensorrt-cu13==10.16.1.11 onnx pillow huggingface_hub
# Imagenette (10-class ImageNet subset): https://github.com/fastai/imagenette -> imagenette2-320.tgz, extract to ~/data/imagenette
SHARPLIGHT_SCRATCH=~/scratch bench/s1491/run.sh                 # prepare, pass1, pass2, merge -> bench/results/s1491/<host>
python3 bench/s1491/report.py bench/results/s1491/<host> --md docs/benchmarks/1491.md --svg-dir docs/benchmarks/1491
```

`MATRIX_ARGS="--models vit-b16 --engines tensorrt,ort-trt"` re-runs a subset; merge it into the host folder with `best_pass.py`.
`matrix.py --dry-run` prints the plan. The int8 QDQ calibration of DINOv2-L peaks at ~20 GB RAM (`run.sh prepare` caps it at 45 GB);
ORT's percentile / entropy calibrators keep every histogram and need > 50 GB there, hence MinMax.

Profiles of the gap cells (batch 8): `ONNXBENCH_PROFILE_TOP=40 OnnxBench <manifest> cuda --batch 8 --profile` (Sharplight per-kernel
times), `kernel_profile.py <model> <precision> ort-cuda|ort-trt|tensorrt 8` (CUPTI kernel records through the `cupti-python`
wheel; no nsys on the host) for the references; see docs/benchmarks/1491.md "Gaps".
