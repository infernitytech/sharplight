#!/usr/bin/env python3
"""GPU kernel profile of one ONNX Runtime (CUDA / TensorRT EP) or native TensorRT cell for the #1491 gap analysis (no nsys on the
host: CUPTI activity records through the `cupti-python` wheel in the ORT venv).
usage: kernel_profile.py <model> <precision> <ort-cuda|ort-trt|tensorrt> <batch> [--runs 20] [--top 25]
Builds the session / engine as ort_cell.py / trt_cell.py do, warms up, records every kernel of --runs inferences and prints the
GPU time per inference by category (gemm, attention, layernorm, gelu / elementwise, softmax, conv (patch embedding), copy / other)
and the top kernels. Sharplight's side is OnnxBench's own profile: `OnnxBench <manifest> cuda --batch 8 --profile`."""
import argparse
import collections
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

# First match wins (lower-cased kernel names of cuBLAS / cuDNN / ORT contrib ops / TensorRT tactics and Myelin fusions).
CATEGORIES = [
    ("attention", r"fmha|flash|attention|mha|_attn|softmax_gemm|bmm1|xmma_fused"),
    ("softmax", r"softmax"),
    ("layernorm", r"layernorm|layer_norm|skiplayernorm|norm"),
    ("conv", r"conv|implicit_gemm|im2col|cudnn"),
    ("gemm", r"gemm|cutlass|xmma|sm\d+_|ampere|hopper|blackwell|matmul|cublas|gemv|dot"),
    ("gelu", r"gelu|erf|bias_gelu|fastgelu"),
    ("quantize", r"quantiz|qdq|int8|dequant"),
    ("elementwise / reduce", r"elementwise|reduce|add|mul|div|sub|pow|sqrt|cast|transpose|concat|slice|gather|myelin|generic|pointwise"),
]


def category(name):
    n = name.lower()
    for cat, pattern in CATEGORIES:
        if re.search(pattern, n):
            return cat
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("precision")
    ap.add_argument("engine", choices=["ort-cuda", "ort-trt", "tensorrt"])
    ap.add_argument("batch", type=int)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    infer = make_infer(a)
    for _ in range(10):
        infer()
    from cupti import cupti
    kernels = []

    def requested():
        return 16 << 20, 0

    def completed(activities):
        for act in activities:
            if act.kind == cupti.ActivityKind.CONCURRENT_KERNEL:
                kernels.append((act.name, act.end - act.start))

    cupti.activity_register_callbacks(requested, completed)
    cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)
    for _ in range(a.runs):
        infer()
    cupti.activity_flush_all(1)
    cupti.activity_disable(cupti.ActivityKind.CONCURRENT_KERNEL)
    by_cat = collections.Counter()
    by_name = collections.Counter()
    count = collections.Counter()
    for name, ns in kernels:
        by_cat[category(name)] += ns
        by_name[name] += ns
        count[name] += 1
    total = sum(by_cat.values())
    print(f"{a.engine} {a.model}-{a.precision} b{a.batch}: {total / a.runs / 1e3:.1f} us GPU per inference, "
          f"{len(kernels) / a.runs:.0f} kernels per inference")
    for cat, ns in by_cat.most_common():
        print(f"  {cat:22s} {ns / a.runs / 1e3:9.1f} us  {100 * ns / total:5.1f} %")
    print("top kernels (us per inference, launches per inference):")
    for name, ns in by_name.most_common(a.top):
        print(f"  {ns / a.runs / 1e3:9.1f} us {count[name] / a.runs:5.1f}x  [{category(name)}] {name[:150]}")


def make_infer(a):
    """The cell's inference closure, built the way ort_cell.py / trt_cell.py build it (stdout of their setup suppressed)."""
    if a.engine == "tensorrt":
        import trt_cell
        holder = {}
        args = argparse.Namespace(model=a.model, precision=a.precision, batch=a.batch, runs=0, budget_s=0, min_runs=0, warmup_s=0,
                                  out=None)
        trt_cell.KEEP = holder
        trt_cell.run(args, {})
        return holder["infer"]
    import ort_cell
    holder = {}
    args = argparse.Namespace(model=a.model, precision=a.precision, provider=a.engine.split("-")[1], batch=a.batch, runs=0, budget_s=0,
                              min_runs=0, warmup_s=0, out=None)
    ort_cell.KEEP = holder
    ort_cell.run(args, {})
    return holder["infer"]


if __name__ == "__main__":
    main()
