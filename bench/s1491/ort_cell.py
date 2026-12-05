#!/usr/bin/env python3
"""One ONNX Runtime cell of the #1491 matrix (venv with onnxruntime-gpu and the tensorrt 10 wheels for the TensorRT EP).
usage: ort_cell.py <model> <precision> <cpu|cuda|trt> <batch> [--runs 200] [--budget-s 120] [--warmup-s 2] [--out FILE]
Prints one "RESULT {json}" line: session (and for the TensorRT EP engine build) time, median / p90 / min latency, images/s and the
quality gate against ORT CPU fp32 (common.gate).

Timed: one inference with the input already resident (CUDA / TensorRT EP: an OrtValue on the GPU through IOBinding) and the output
copied to the host, as OnnxBench (Sharplight) and trt_cell.py (TensorRT) time it. Session options are ORT's defaults (all graph
optimizations; CUDA EP: its default TF32 for fp32 MatMuls). TensorRT EP: as trt_cell.py builds
TensorRT natively - the fp16 cell is the fp32 file with trt_fp16_enable (and trt_layer_norm_fp32_fallback, the EP's switch
for the LayerNorm overflow trt_cell.py avoids with precision constraints), the int8 cell the QDQ file with trt_int8_enable (explicit
quantization); an engine for exactly this batch (profile min = opt = max), no engine cache, so `buildS` (session creation + first
run) is the engine build; nodes TensorRT cannot take run on the CUDA EP.
CPU EP: intra-op threads = physical cores (--threads; 16 on the 9950X). ORT's default (0) was 1.8x slower on this host
(ViT-B/16 fp32 batch 8: 320 vs 175 ms; 32 threads 251 ms), so pass 1 / 2's ORT CPU cells were re-run with it."""
import argparse
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

KEEP = None  # kernel_profile.py: a dict that receives the inference closure instead of timing it



def physical_cores():
    """Distinct (physical id, core id) pairs of /proc/cpuinfo; os.cpu_count() where that file is missing."""
    try:
        cores, phys = set(), "0"
        with open("/proc/cpuinfo") as f:
            for line in f:
                key, _, value = line.partition(":")
                key = key.strip()
                if key == "physical id":
                    phys = value.strip()
                elif key == "core id":
                    cores.add((phys, value.strip()))
        return len(cores) or os.cpu_count()
    except OSError:
        return os.cpu_count()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("precision")
    ap.add_argument("provider", choices=["cpu", "cuda", "trt"])
    ap.add_argument("batch", type=int)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--budget-s", type=float, default=120)
    ap.add_argument("--min-runs", type=int, default=30)
    ap.add_argument("--warmup-s", type=float, default=2)
    ap.add_argument("--threads", type=int, default=physical_cores(), help="CPU EP intra-op threads (default: physical cores)")
    ap.add_argument("--out", help="write the output tensor (f32) here")
    a = ap.parse_args()
    res = {"engine": f"ort-{a.provider}", "model": a.model, "precision": a.precision, "batch": a.batch}
    try:
        run(a, res)
    except Exception as e:  # noqa: BLE001 - every failure becomes the cell's status
        res["stage"] = res.get("stage", "start")
        res["error"] = (type(e).__name__ + ": " + str(e)).replace("\n", " ")[:1500]
    common.emit(res)


def run(a, res):
    import onnxruntime as ort
    if a.provider != "cpu":
        ort.preload_dlls()  # CUDA / cuDNN libraries of the nvidia-* wheels in the venv
    if a.provider == "trt":
        import tensorrt  # noqa: F401  loads libnvinfer.so.10 of the tensorrt wheels, which the TensorRT EP library links
    res["ortVersion"] = ort.__version__
    r = common.row(a.model, "fp32" if (a.provider, a.precision) == ("trt", "fp16") else a.precision)
    x = common.load_input(a.model, a.batch, r["size"])
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if a.provider == "cpu":
        so.intra_op_num_threads = a.threads
        res["threads"] = a.threads
    shape = f"pixel_values:{a.batch}x3x{r['size']}x{r['size']}"
    cache = tempfile.mkdtemp(prefix="s1491-trt-")
    if a.provider == "cpu":
        providers = ["CPUExecutionProvider"]
    elif a.provider == "cuda":
        providers = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    else:
        trt = {"device_id": 0, "trt_fp16_enable": a.precision == "fp16", "trt_int8_enable": a.precision == "int8-qdq",
               "trt_engine_cache_enable": False, "trt_timing_cache_enable": False, "trt_max_workspace_size": 8 << 30,
               "trt_profile_min_shapes": shape, "trt_profile_opt_shapes": shape, "trt_profile_max_shapes": shape,
               "trt_dump_ep_context_model": False, "trt_layer_norm_fp32_fallback": True}
        providers = [("TensorrtExecutionProvider", trt), ("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    res["stage"] = "session"
    t0 = time.perf_counter()
    sess = ort.InferenceSession(common.onnx_path(r), so, providers=providers)
    res["providers"] = sess.get_providers()
    if a.provider == "trt" and "TensorrtExecutionProvider" not in res["providers"]:
        raise RuntimeError("TensorRT EP not available (session fell back to " + ", ".join(res["providers"]) + ")")
    if a.provider == "cuda" and "CUDAExecutionProvider" not in res["providers"]:
        raise RuntimeError("CUDA EP not available")
    out_name = sess.get_outputs()[0].name
    if a.provider == "cpu":
        def infer():
            return sess.run([out_name], {"pixel_values": x})[0]
    else:
        binding = sess.io_binding()
        xv = ort.OrtValue.ortvalue_from_numpy(x, "cuda", 0)
        binding.bind_ortvalue_input("pixel_values", xv)

        def infer():
            binding.bind_output(out_name, "cpu")
            sess.run_with_iobinding(binding)
            return binding.copy_outputs_to_cpu()[0]
    res["stage"] = "run"
    y = infer()
    res["buildS" if a.provider == "trt" else "loadS"] = round(time.perf_counter() - t0, 2)
    if KEEP is not None:
        KEEP["infer"] = infer
        return
    res.update(common.gate(a.model, a.precision, a.batch, y))
    if a.out:
        np.asarray(y, np.float32).tofile(a.out)
    end = time.perf_counter() + a.warmup_s
    warm = 0
    while time.perf_counter() < end or warm < 3:
        infer()
        warm += 1
    res["warmupRuns"] = warm
    times = []
    start = time.perf_counter()
    while len(times) < a.runs and (len(times) < a.min_runs or time.perf_counter() - start < a.budget_s):
        t = time.perf_counter()
        infer()
        times.append((time.perf_counter() - t) * 1000)
    res.update(common.timing(times, a.batch))
    res["stage"] = "ok"


if __name__ == "__main__":
    main()
