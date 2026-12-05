#!/usr/bin/env python3
"""#1696: spread of an int8 ONNX file's quality under input perturbations far below image precision.

Dynamically quantized files (DynamicQuantizeLinear + MatMulInteger) of models with large activation outliers (DINOv2-L) are
chaotic: one rounding flip of a per-tensor uint8 activation moves later layers' scales and the flips cascade, so the worst-image
cosine to fp32 of a single input batch is one draw from a wide distribution (DINOv2-L batch 8: 0.78-0.85 for ORT CPU itself under
1e-4 input noise). This script draws that distribution for ORT CPU (graph optimizations on and off) and Sharplight (OnnxBench), so
engines are compared by distribution instead of by one draw.

usage: int8_spread.py --fp32 model.onnx --int8 model_int8.onnx --input x.bin --batch 8 [--shape 3,224,224] [--seeds 16]
                      [--noise 1e-4] [--engines ort-all,ort-none,sharplight-cpu] [--onnxbench path] [--work dir]
Engines: ort-all / ort-none (ORT CPU, graph optimizations on / off), sharplight-<provider> (cpu, cuda, vulkan, metal; GPUs with
--fast-precision as in #1491's matrix; #1716).
The input is a raw f32 file of [batch, *shape]; the fp32 reference is ORT CPU on the unperturbed input. Needs onnxruntime + numpy.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np


def worst_cosine(y, ref, batch):
    y, ref = y.reshape(batch, -1).astype(np.float64), ref.reshape(batch, -1).astype(np.float64)
    c = [(u @ v) / np.linalg.norm(u) / np.linalg.norm(v) for u, v in zip(y, ref)]
    return float(min(c)), float(np.mean(c))


def ort_session(path, optimize):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def sharplight_run(args, x, seed, engine):
    """One OnnxBench run (engine sharplight-<provider>: cpu, cuda, vulkan, metal) of the int8 file on x; returns its first output.
    GPU providers run with --fast-precision, as the #1491 matrix does."""
    provider = engine.split("-", 1)[1]
    work = os.path.join(args.work, f"{provider}-s{seed}")
    os.makedirs(work, exist_ok=True)
    root = os.path.dirname(os.path.abspath(args.int8))
    manifest = {"model": os.path.basename(args.int8), "batches": [args.batch],
                "inputs": [{"name": args.input_name, "shape": [-1] + args.shape, "elem": 1}], "outputs": [{"name": args.output_name}],
                "rtol": 1, "atol": 1, "fixbatch": True, "rms": None, "mode": None, "constants": {}, "hints": {}}
    with open(os.path.join(work, "m.json"), "w") as f:
        json.dump(manifest, f)
    x.tofile(os.path.join(work, f"m.b{args.batch}.in0.bin"))
    np.zeros(1, np.float32).tofile(os.path.join(work, f"m.b{args.batch}.out0.bin"))
    dump = os.path.join(work, "out")
    shutil.rmtree(dump, ignore_errors=True)
    env = dict(os.environ, SHARPLIGHT_ONNX_MODELS=root, ONNXBENCH_DUMP_OUTPUTS=dump)
    extra = [] if provider == "cpu" else ["--fast-precision"]
    subprocess.run([args.onnxbench, os.path.join(work, "m.json"), provider, "--batch", str(args.batch), "--runs", "1", *extra], env=env,
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return np.fromfile(os.path.join(dump, "out0.f32"), np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fp32", required=True)
    p.add_argument("--int8", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--shape", default="3,224,224")
    p.add_argument("--input-name", default="pixel_values")
    p.add_argument("--output-name", default="last_hidden_state")
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--noise", type=float, default=1e-4)
    p.add_argument("--engines", default="ort-all,ort-none,sharplight-cpu")
    here = os.path.dirname(os.path.abspath(__file__))
    p.add_argument("--onnxbench", default=os.path.join(here, "OnnxBench/bin/Release/net11.0/OnnxBench"))
    p.add_argument("--work", default=os.path.join(os.environ.get("SHARPLIGHT_SCRATCH", "/tmp/sharplight"), "int8_spread"))
    args = p.parse_args()
    args.shape = [int(s) for s in args.shape.split(",")]
    engines = args.engines.split(",")

    x0 = np.fromfile(args.input, np.float32).reshape([args.batch] + args.shape)
    ref = ort_session(args.fp32, True).run([args.output_name], {args.input_name: x0})[0]
    sessions = {e: ort_session(args.int8, e == "ort-all") for e in engines if e.startswith("ort-")}
    results = {e: [] for e in engines}
    for seed in range(-1, args.seeds):   # seed -1 = the unperturbed input
        x = x0 if seed < 0 else (x0 + np.random.default_rng(seed).standard_normal(x0.shape).astype(np.float32) * np.float32(args.noise))
        x = x.astype(np.float32)
        for e in engines:
            y = sessions[e].run([args.output_name], {args.input_name: x})[0] if e in sessions else sharplight_run(args, x, seed, e)
            results[e].append(worst_cosine(y, ref, args.batch))
            print(f"seed {seed:3d} {e:16s} worst {results[e][-1][0]:.4f} mean {results[e][-1][1]:.4f}", flush=True)

    print(f"\nworst-image cosine to fp32, batch {args.batch}, {args.seeds} perturbations of {args.noise:g} (+ the unperturbed input):")
    print(f"{'engine':16s} {'unperturbed':>11s} {'mean':>7s} {'sd':>7s} {'min':>7s} {'max':>7s}")
    for e, r in results.items():
        w = np.array([t[0] for t in r])
        print(f"{e:16s} {w[0]:11.4f} {w[1:].mean():7.4f} {w[1:].std():7.4f} {w[1:].min():7.4f} {w[1:].max():7.4f}")


if __name__ == "__main__":
    sys.exit(main())
