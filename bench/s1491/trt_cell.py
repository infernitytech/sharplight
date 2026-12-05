#!/usr/bin/env python3
"""One native TensorRT cell of the #1491 matrix (the ORT venv: tensorrt-cu13 10.16 wheels, nvidia-cuda-runtime).
usage: trt_cell.py <model> <precision> <batch> [--runs 200] [--budget-s 120] [--warmup-s 2] [--out FILE]
Prints one "RESULT {json}" line: ONNX parse + engine build time (`buildS`, separate from inference), engine size, median / p90 / min
latency, images/s and the quality gate against ORT CPU fp32 (common.gate).

Engines are built as `trtexec --fp16` / `--int8` would, through the Python API: the fp32 cell from the fp32 file (TensorRT's default
TF32), the fp16 cell from the fp32 file with the FP16 builder flag (TensorRT keeps the layers that need it in fp32), the int8 cell from
the QDQ file with the INT8 flag (explicit quantization; the layers outside the QDQ pairs stay fp32 as in the other engines). One
optimization profile with min = opt = max = this batch; builder optimization level 3 (default); no timing cache, so every build is
cold. The int8 dynamic file (DynamicQuantizeLinear / MatMulInteger / ConvInteger) does not parse in TensorRT: matrix.py records it n/a.

TensorRT 10 is the newest line with these flags: TensorRT 11.5 builds strongly typed networks only, i.e. the fp16 engine from the fp16
file, and there the decomposed LayerNorm (Pow / ReduceMean in fp16) overflows (ViT-B/16 cosine -0.07 to fp32; README). The ORT
TensorRT EP of onnxruntime-gpu 1.32 links TensorRT 10 as well.

Timed: execute_async_v3 with the input already on the GPU, then the output copied to pinned host memory and the stream synchronized."""
import argparse
import ctypes
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

KEEP = None  # kernel_profile.py: a dict that receives the inference closure instead of timing it


def cudart():
    import nvidia
    for base in nvidia.__path__:
        for p in sorted(glob.glob(os.path.join(base, "cu*", "lib", "libcudart.so*"))):
            return ctypes.CDLL(p)
    return ctypes.CDLL("libcudart.so")


class Cuda:
    def __init__(self):
        self.lib = cudart()

    def check(self, rc, what):
        if rc != 0:
            raise RuntimeError(f"{what}: cudaError {rc}")

    def malloc(self, n):
        p = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n)), "cudaMalloc")
        return p.value

    def host(self, n):
        p = ctypes.c_void_p()
        self.check(self.lib.cudaMallocHost(ctypes.byref(p), ctypes.c_size_t(n)), "cudaMallocHost")
        return p.value

    def stream(self):
        s = ctypes.c_void_p()
        self.check(self.lib.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
        return s.value

    def h2d(self, dst, src, n):
        self.check(self.lib.cudaMemcpy(ctypes.c_void_p(dst), ctypes.c_void_p(src), ctypes.c_size_t(n), 1), "cudaMemcpy H2D")

    def d2h_async(self, dst, src, n, stream):
        self.check(self.lib.cudaMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(src), ctypes.c_size_t(n), 2,
                                            ctypes.c_void_p(stream)), "cudaMemcpyAsync D2H")

    def sync(self, stream):
        self.check(self.lib.cudaStreamSynchronize(ctypes.c_void_p(stream)), "cudaStreamSynchronize")


def keep_norm_fp32(trt, network):
    """Pins the variance part of the decomposed LayerNorms to fp32 (what TensorRT's own warning asks for when the export predates opset
    17's LayerNormalization): every Pow and Reduce layer, and the Add (+ eps) / unary (Sqrt) layers fed by a Reduce. In fp16,
    Pow(x - mean, 2) of the residual stream overflows (ViT-B/16 cosine -0.07 to fp32 without this). Returns the pinned layer count."""
    fed = set()  # outputs of Reduce layers and of the eps Adds after them
    n = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        inputs = {layer.get_input(k).name for k in range(layer.num_inputs) if layer.get_input(k) is not None}
        op = None
        if layer.type == trt.LayerType.ELEMENTWISE:
            layer.__class__ = trt.IElementWiseLayer  # the Python API's down-cast of ILayer
            op = layer.op
        pin = layer.type == trt.LayerType.REDUCE or op == trt.ElementWiseOperation.POW
        after_reduce = bool(inputs & fed) and (op == trt.ElementWiseOperation.SUM or layer.type == trt.LayerType.UNARY)
        if pin or after_reduce:
            layer.precision = trt.float32
            for k in range(layer.num_outputs):
                layer.set_output_type(k, trt.float32)
                if layer.type == trt.LayerType.REDUCE or op == trt.ElementWiseOperation.SUM:
                    fed.add(layer.get_output(k).name)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("precision")
    ap.add_argument("batch", type=int)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--budget-s", type=float, default=120)
    ap.add_argument("--min-runs", type=int, default=30)
    ap.add_argument("--warmup-s", type=float, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = {"engine": "tensorrt", "model": a.model, "precision": a.precision, "batch": a.batch}
    try:
        run(a, res)
    except Exception as e:  # noqa: BLE001
        res["error"] = (type(e).__name__ + ": " + str(e)).replace("\n", " ")[:1500]
    common.emit(res)


def run(a, res):
    import tensorrt as trt
    res["trtVersion"] = trt.__version__
    r = common.row(a.model, "fp32" if a.precision == "fp16" else a.precision)
    x = np.ascontiguousarray(common.load_input(a.model, a.batch, r["size"]))
    logger = trt.Logger(trt.Logger.ERROR)
    res["stage"] = "build"
    t0 = time.perf_counter()
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(common.onnx_path(r)):
        errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed: {errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    if a.precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
        res["fp32Layers"] = keep_norm_fp32(trt, network)
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    elif a.precision == "int8-qdq":
        config.set_flag(trt.BuilderFlag.INT8)
    profile = builder.create_optimization_profile()
    name = network.get_input(0).name
    profile.set_shape(name, x.shape, x.shape, x.shape)
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("engine build failed")
    res["buildS"] = round(time.perf_counter() - t0, 2)
    res["engineMB"] = round(plan.nbytes / 2**20, 1)
    res["stage"] = "run"
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()
    ctx.set_input_shape(name, x.shape)
    cu = Cuda()
    stream = cu.stream()
    out_name = next(engine.get_tensor_name(i) for i in range(engine.num_io_tensors)
                    if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT)
    out_shape = tuple(ctx.get_tensor_shape(out_name))
    out_dtype = trt.nptype(engine.get_tensor_dtype(out_name))
    out_bytes = int(np.prod(out_shape)) * np.dtype(out_dtype).itemsize
    if trt.nptype(engine.get_tensor_dtype(name)) != np.float32:
        raise RuntimeError(f"input type {engine.get_tensor_dtype(name)}")
    d_in, d_out, h_out = cu.malloc(x.nbytes), cu.malloc(out_bytes), cu.host(out_bytes)
    cu.h2d(d_in, x.ctypes.data, x.nbytes)
    ctx.set_tensor_address(name, d_in)
    ctx.set_tensor_address(out_name, d_out)
    host = np.ctypeslib.as_array(ctypes.cast(h_out, ctypes.POINTER(ctypes.c_uint8)), shape=(out_bytes,))

    def infer():
        if not ctx.execute_async_v3(stream):
            raise RuntimeError("execute_async_v3 failed")
        cu.d2h_async(h_out, d_out, out_bytes, stream)
        cu.sync(stream)

    infer()
    y = host.view(out_dtype).reshape(out_shape).astype(np.float32)
    if KEEP is not None:
        KEEP["infer"], KEEP["refs"] = infer, (engine, ctx, plan)
        return
    res.update(common.gate(a.model, a.precision, a.batch, y))
    if a.out:
        y.tofile(a.out)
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
