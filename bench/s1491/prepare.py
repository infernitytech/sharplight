#!/usr/bin/env python3
"""#1491 preparation (venv with onnxruntime, onnx, pillow, huggingface_hub; run once per host, ~5 min):
  1. downloads the Hub files of models.tsv at their pinned revisions and checks their SHA-256;
  2. picks the 32 test images and the 100 calibration images from Imagenette val ($IMAGENET_VAL, round-robin over the classes, disjoint)
     and writes the batch-1 / 8 / 32 inputs (the first B test images, preprocessed as the model's preprocessor_config.json says);
  3. writes the ORT CPU fp32 output of every input: the quality reference of every cell (common.gate);
  4. makes the static int8 QDQ files (the int8 file TensorRT and the ORT TensorRT EP can run): onnxruntime.quantization.quantize_static,
     QDQ format, symmetric int8 activations (per tensor) and weights (per output channel), MinMax calibration on the 100 calibration
     images, on the weight GEMMs (MatMul / Gemm / Conv with a constant weight) except those that narrow the width (K > N: the MLP down
     projections). Their input, the GELU output, has outliers a per-tensor int8 scale can't hold: quantizing them too drops the
     cosine to fp32 to 0.60 (ViT-B/16) and -0.02 (DINOv2-L); without them it is 0.99 / 0.94. The activation x activation MatMuls of
     attention stay float, and so do the biases (TensorRT's parser rejects an int32 bias DequantizeLinear). The ViT export is opset 11, raised to 17 first (per-channel DequantizeLinear needs opset 13). Percentile /
     entropy calibration keep every histogram and need > 50 GB for DINOv2-L, so MinMax;
  5. records ORT CPU's own quality on every file against fp32 (ref/quality.json: the relative part of common.gate);
  6. writes an OnnxBench manifest per file (ref/<model>-<precision>.json, data files linked to the model's inputs / references).
Temporary files of the quantizer go to $TMPDIR (default $SHARPLIGHT_SCRATCH/s1491/tmp: DINOv2-L's augmented model is > 1 GB).
usage: prepare.py [--models vit-b16,dinov2-l14] [--skip-download] [--skip-qdq]"""
import argparse
import glob
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

IMAGENET_VAL = os.path.expanduser(os.environ.get("IMAGENET_VAL", "~/data/imagenette/imagenette2-320/val"))
N_TEST, N_CALIB = 32, 100


def image_lists():
    """(test, calibration) image paths: round-robin over the sorted classes, so both sets cover every class; disjoint."""
    classes = sorted(d for d in os.listdir(IMAGENET_VAL) if os.path.isdir(os.path.join(IMAGENET_VAL, d)))
    files = [sorted(glob.glob(os.path.join(IMAGENET_VAL, c, "*.JPEG"))) for c in classes]
    order = [f[i] for i in range(max(map(len, files))) for f in files if i < len(f)]
    return order[:N_TEST], order[N_TEST:N_TEST + N_CALIB]


def preprocess(model, path):
    """One image as the HF image processor of the model does it (resize, center crop, rescale, normalize), f32 CHW."""
    from PIL import Image
    r = common.row(model, "fp32")
    with open(os.path.join(os.path.dirname(os.path.dirname(common.onnx_path(r))), "preprocessor_config.json")) as f:
        cfg = json.load(f)
    img = Image.open(path).convert("RGB")
    size, resample = cfg["size"], cfg.get("resample", 2)
    if "shortest_edge" in size:
        s = size["shortest_edge"]
        w, h = img.size
        nw, nh = (s, int(s * h / w)) if w <= h else (int(s * w / h), s)
        img = img.resize((nw, nh), resample)
    else:
        img = img.resize((size["width"], size["height"]), resample)
    if cfg.get("do_center_crop"):
        ch, cw = cfg["crop_size"]["height"], cfg["crop_size"]["width"]
        w, h = img.size
        left, top = int(round((w - cw) / 2)), int(round((h - ch) / 2))
        img = img.crop((left, top, left + cw, top + ch))
    x = np.asarray(img, dtype=np.float32) * np.float32(cfg.get("rescale_factor", 1 / 255))
    x = (x - np.array(cfg["image_mean"], np.float32)) / np.array(cfg["image_std"], np.float32)
    return x.transpose(2, 0, 1).astype(np.float32)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def download(rows):
    from huggingface_hub import hf_hub_download
    for r in rows:
        if r["repo"] == "local":
            continue
        local = os.path.join(common.S1491, r["repo"].split("/")[1])
        for name in (r["path"], "config.json", "preprocessor_config.json"):
            if name != r["path"] and os.path.exists(os.path.join(local, name)):
                continue
            hf_hub_download(r["repo"], name, revision=r["revision"], local_dir=local)
        got = sha256(common.onnx_path(r))
        status = "ok" if got == r["sha256"] else f"MISMATCH (got {got})"
        print(f"{r['model']} {r['precision']}: {r['repo']}@{r['revision'][:9]} {r['path']} sha256 {status}")
        if got != r["sha256"]:
            sys.exit(1)


class Calibration:
    """CalibrationDataReader over the calibration images, batch 1 (ORT's calibrators collect per batch)."""

    def __init__(self, model, paths):
        self.items = iter([{"pixel_values": preprocess(model, p)[None]} for p in paths])

    def get_next(self):
        return next(self.items, None)


def weight_gemms(path):
    """Names of the MatMul / Gemm / Conv nodes with a constant weight that keep or widen the width (module docstring, step 4)."""
    import onnx
    g = onnx.load(path, load_external_data=False).graph
    shapes = {i.name: list(i.dims) for i in g.initializer}
    shapes.update({n.output[0]: list(a.t.dims) for n in g.node if n.op_type == "Constant" for a in n.attribute if a.name == "value"})
    out = []
    for n in g.node:
        w = next((i for i in n.input[1:2] if i in shapes), None)
        if n.op_type not in ("MatMul", "Gemm", "Conv") or w is None:
            continue
        dims = shapes[w]
        if n.op_type == "MatMul" and len(dims) == 2 and dims[0] > dims[1]:
            continue  # [K, N] with K > N: an MLP down projection
        out.append(n.name)
    return out


def make_qdq(model, calib):
    import onnx
    from onnx import version_converter
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    src = common.onnx_path(common.row(model, "fp32"))
    dst = common.onnx_path(common.row(model, "int8-qdq"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    pre = os.path.join(tempfile.gettempdir(), f"s1491-{model}-fp32-pre.onnx")
    quant_pre_process(src, pre, skip_symbolic_shape=True)
    m = onnx.load(pre)
    if m.opset_import[0].version < 13:
        onnx.save(version_converter.convert_version(m, 17), pre)
    del m
    nodes = weight_gemms(pre)
    # Chunks of 7 images: ORT 1.32 raises "No data is collected" when the image count is a multiple of the chunk size.
    quantize_static(pre, dst, Calibration(model, calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm", "Conv"],
                    nodes_to_quantize=nodes, calibrate_method=CalibrationMethod.MinMax,
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True, "CalibMaxIntermediateOutputs": 7,
                                   "QuantizeBias": False})
    os.remove(pre)
    print(f"{model}: {os.path.relpath(dst, common.S1491)} ({len(nodes)} GEMMs quantized) sha256 {sha256(dst)}")


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.basename(src), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(common.models()))
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-qdq", action="store_true")
    a = ap.parse_args()
    import onnxruntime as ort
    if "TMPDIR" not in os.environ:
        tempfile.tempdir = os.path.join(os.environ.get("SHARPLIGHT_SCRATCH", "/tmp/sharplight"), "s1491", "tmp")
        os.makedirs(tempfile.tempdir, exist_ok=True)
    models = a.models.split(",")
    rows = [r for r in common.manifest() if r["model"] in models]
    if not a.skip_download:
        download(rows)
    test, calib = image_lists()
    os.makedirs(common.REF, exist_ok=True)
    with open(os.path.join(common.REF, "images.txt"), "w") as f:
        f.write("".join(os.path.relpath(p, IMAGENET_VAL) + "\n" for p in test))
    for model in models:
        size = common.row(model, "fp32")["size"]
        x = np.stack([preprocess(model, p) for p in test])
        assert x.shape[1:] == (3, size, size), x.shape
        sess = ort.InferenceSession(common.onnx_path(common.row(model, "fp32")), providers=["CPUExecutionProvider"])
        out_name = sess.get_outputs()[0].name
        for b in common.BATCHES:
            x[:b].tofile(common.input_path(model, b))
            y = sess.run([out_name], {"pixel_values": x[:b]})[0].astype(np.float32)
            y.tofile(common.reference_path(model, b))
        print(f"{model}: inputs + ORT CPU fp32 references for batches {common.BATCHES} ({out_name} {list(y.shape)})")
        if not a.skip_qdq:
            make_qdq(model, calib)
        quality = {}
        if os.path.exists(common.QUALITY):
            with open(common.QUALITY) as f:
                quality = json.load(f)
        for r in rows:
            if r["model"] != model:
                continue
            s = ort.InferenceSession(common.onnx_path(r), providers=["CPUExecutionProvider"])
            for b in common.BATCHES:
                g = common.gate(model, r["precision"], b, s.run([out_name], {"pixel_values": x[:b]})[0], own=False)
                quality[f"{model}-{r['precision']}.b{b}"] = {"cosMin": g["cosMin"], "top1": g["top1"]}
            print(f"{model} {r['precision']}: ORT CPU vs fp32 at batch 32: cosine {g['cosMin']}, top-1 {g['top1']}")
            del s
            m = common.bench_manifest_path(model, r["precision"])
            with open(m, "w") as f:
                json.dump({"model": os.path.relpath(common.onnx_path(r), common.ROOT), "batches": list(common.BATCHES),
                           "inputs": [{"name": "pixel_values", "shape": [-1, 3, size, size]}], "outputs": [{"name": out_name}],
                           "rtol": 1.0, "rms": 1.0}, f)
            for b in common.BATCHES:
                link(common.input_path(model, b), f"{m[:-5]}.b{b}.in0.bin")
                link(common.reference_path(model, b), f"{m[:-5]}.b{b}.out0.bin")
        with open(common.QUALITY, "w") as f:
            json.dump(quality, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
