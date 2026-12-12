#!/usr/bin/env python3
"""#2440 tables: Sharplight vs TensorRT / ORT on the #1491 ViT matrix (new folder vs #1491's) and on the §98 ONNX set (parity_bench jsonl).

usage:
  summary.py matrix <new host dir> <#1491 host dir>       markdown: images/s per cell, best Sharplight GPU engine / best TensorRT
                                                           (competitor cells from the new dir when it has them, else #1491's)
  summary.py onnx <gpu.jsonl> [...]                        markdown: median ms per model x batch x engine (the best round's median),
                                                           ratios fast / TF32 TRT EP and best Sharplight (any precision class) / fp16 TRT EP;
                                                           times are ms (lower is better), so a ratio < 1 means Sharplight is faster
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "onnx"))
import parity_bench  # noqa: E402  (MODELS order)

MODELS = {"vit-b16": "ViT-B/16", "dinov2-l14": "DINOv2-L"}
PRECISIONS = {"fp32": "fp32", "fp16": "fp16", "int8-qdq": "int8 QDQ", "int8-dyn": "int8 dynamic"}
SL = ("sharplight-cuda", "sharplight-vulkan")
TRT = ("tensorrt", "ort-trt")


def status(d):
    rows = {}
    with open(os.path.join(d, "status.tsv")) as f:
        for ln in f:
            t = ln.rstrip("\n").split("\t")
            if t[0] == "model" or len(t) < 6:
                continue
            rows[(t[0], t[1], t[2], int(t[3]))] = float(t[5]) if t[4] == "ok" and t[5] else None
    return rows


def best(rows, key, engines):
    vals = [(rows.get(key + (e,)), e) for e in engines]
    vals = [v for v in vals if v[0]]
    return max(vals) if vals else (None, None)


def fmt(v):
    return f"{v:,.0f}" if v and v >= 100 else f"{v:.1f}" if v else "n/a"


def matrix(new_dir, old_dir):
    new, old = status(new_dir), status(old_dir)
    print("| model | file | batch | Sharplight CUDA | Sharplight Vulkan | (#1491 best) | ORT CUDA EP | ORT TensorRT EP | TensorRT "
          "| Sharplight / TRT | (#1491) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    ratios = {}
    for p, pn in PRECISIONS.items():
        for m, mn in MODELS.items():
            for b in (1, 8, 32):
                get = lambda rows, e: rows.get((m, p, e, b))  # noqa: E731
                sl, _ = best({(e,): get(new, e) for e in SL}, (), SL)
                sl_old, _ = best({(e,): get(old, e) for e in SL}, (), SL)
                comp = lambda e: get(new, e) or get(old, e)  # noqa: E731  competitor cells: re-measured (trtcheck) or #1491's
                trt, _ = best({(e,): comp(e) for e in TRT}, (), TRT)
                trt_old, _ = best({(e,): get(old, e) for e in TRT}, (), TRT)
                r = f"**{sl / trt:.2f}x**" if sl and trt and sl >= trt else f"{sl / trt:.2f}x" if sl and trt else "—"
                r_old = f"{sl_old / trt_old:.2f}x" if sl_old and trt_old else "—"
                if sl and trt:
                    ratios.setdefault(p, []).append(sl / trt)
                print(f"| {mn} | {pn} | {b} | {fmt(get(new, 'sharplight-cuda'))} | {fmt(get(new, 'sharplight-vulkan'))} | {fmt(sl_old)} "
                      f"| {fmt(comp('ort-cuda'))} | {fmt(comp('ort-trt'))} | {fmt(comp('tensorrt'))} | {r} | {r_old} |")
    print()
    for p, rs in ratios.items():
        g = math.exp(sum(map(math.log, rs)) / len(rs))
        print(f"- {PRECISIONS[p]}: Sharplight / TensorRT {min(rs):.2f}-{max(rs):.2f}x, geometric mean {g:.2f}x over {len(rs)} cells")


def onnx(paths):
    agg = {}
    for path in paths:
        for line in open(path):
            j = json.loads(line)
            if j.get("foreignSm", 0) > 6:  # the gate's limit: a cell disturbed by other GPU work after its retries doesn't count
                continue
            a = agg.setdefault((j["model"], j["batch"], j["engine"]), {"med": [], "rms": [], "foreign": [], "err": None})
            if j.get("stage") == "ok":
                a["med"].append(j["medMs"])
                if j.get("worstRms") is not None:
                    a["rms"].append(j["worstRms"])
                if "parityOk" in j and not j["parityOk"]:
                    a["err"] = "parity"
                a["foreign"].append(j.get("foreignSm", 0))
            else:
                a["err"] = j.get("stage")

    def med(k):  # best round's median (rounds of different files are interleaved runs of the same cell)
        a = agg.get(k)
        return min(a["med"]) if a and a["med"] else None

    engines = ["sl-cuda", "sl-cuda-fast", "sl-vulkan-fast", "sl-cuda-rp", "sl-vulkan-rp", "ort-cuda", "ort-trt", "ort-trt-fp16"]
    print("| model | batch | " + " | ".join(engines) + " | SL fast rel. RMS | SL rp rel. RMS | TRT fp16 rel. RMS | fast / TRT (TF32) | best SL / TRT fp16 |")
    print("|---|---:|" + "---:|" * (len(engines) + 5))

    def worst(name, b, es):
        v = [x for e in es for x in agg.get((name, b, e), {}).get("rms", [])]
        return f"{max(v):.1e}" if v else "—"

    for name, (_, batches) in parity_bench.MODELS.items():
        for b in batches:
            if not any((name, b, e) in agg for e in engines):
                continue
            cells = []
            for e in engines:
                v, a = med((name, b, e)), agg.get((name, b, e))
                # (!) = the strict engine outside OnnxBench's f32 tolerance; fast / rp engines are judged by their rel. RMS columns
                cells.append("—" if a is None else f"{v:.2f}" + (" (!)" if a["err"] == "parity" and e == "sl-cuda" else "") if v
                             else a["err"] or "fail")
            fast = min([x for x in (med((name, b, "sl-cuda-fast")), med((name, b, "sl-vulkan-fast"))) if x], default=None)
            any_sl = min([x for x in (med((name, b, e)) for e in engines if e.startswith("sl-")) if x], default=None)
            trt, trt16 = med((name, b, "ort-trt")), med((name, b, "ort-trt-fp16"))
            r1 = f"{fast / trt:.2f}x" if fast and trt else "—"
            r2 = f"{any_sl / trt16:.2f}x" if any_sl and trt16 else "—"
            print(f"| {name} | {b} | " + " | ".join(cells) + f" | {worst(name, b, ('sl-cuda-fast', 'sl-vulkan-fast'))} | {worst(name, b, ('sl-cuda-rp', 'sl-vulkan-rp'))} "
                  f"| {worst(name, b, ('ort-trt-fp16',))} | {r1} | {r2} |")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "matrix":
        matrix(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 3 and sys.argv[1] == "onnx":
        onnx(sys.argv[2:])
    else:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
