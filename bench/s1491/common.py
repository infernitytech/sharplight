"""Shared pieces of the #1491 vision transformer matrix (numpy only, so every venv can import it): models.tsv, file locations,
timing statistics and the quality gate against ORT CPU fp32.

Layout under $SHARPLIGHT_ONNX_MODELS (default ~/models/onnx):
  s1491/<repo name>/<path>            the Hub files of models.tsv at their pinned revision (prepare.py)
  s1491/qdq/<model>-int8-qdq.onnx     the static int8 QDQ files made by prepare.py (calibrated on 100 Imagenette val images)
  s1491/ref/<model>.b<B>.in0.bin      the batch-B input (f32, NCHW): the first B of the 32 test images
  s1491/ref/<model>.b<B>.out0.bin     ORT CPU fp32 output of that input: the quality reference of every cell
  s1491/ref/<model>-<precision>.json  OnnxBench manifest of one file (its .b<B>.in0.bin / .out0.bin are links to the above)
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BATCHES = (1, 8, 32)
ROOT = os.path.expanduser(os.environ.get("SHARPLIGHT_ONNX_MODELS", "~/models/onnx"))
S1491 = os.path.join(ROOT, "s1491")
REF = os.path.join(S1491, "ref")
QUALITY = os.path.join(REF, "quality.json")
PRECISIONS = ("fp32", "fp16", "int8-qdq", "int8-dyn")

# Quality gate per precision (every image of the batch): cosine of the output (logits / embeddings of one image) against ORT CPU
# fp32 at least `cos`, and for classifiers the share of images whose top-1 class equals the reference's at least `top1`. An int8
# file can be worse than that on its own (DINOv2-L's Hub int8 file reaches cosine 0.81 on ORT CPU): then the bar is ORT CPU's own
# result on the same file (ref/quality.json, prepare.py) minus `margin` - an engine must be as good as ORT CPU on that file, within
# the spread such a lossy file shows anyway: under 1e-4 input noise ORT CPU's own worst-image cosine on DINOv2-L's dynamic int8 file
# moves by sd 0.018 (batch 8) / 0.027 (batch 32), and the unperturbed value can sit 0.04 off the mean (#1696), hence 0.06.
GATE = {
    "fp32": {"cos": 0.9999, "top1": 1.0, "margin": 0.0},
    "fp16": {"cos": 0.999, "top1": 1.0, "margin": 0.0},
    "int8-qdq": {"cos": 0.95, "top1": 0.85, "margin": 0.06},
    "int8-dyn": {"cos": 0.95, "top1": 0.85, "margin": 0.06},
}


def thresholds(model, precision, batch, own=True):
    """(cosine, top-1) bars of a cell: GATE, lowered to ORT CPU's own same-file result minus the margin where that is lower."""
    g = GATE[precision]
    cos, top1 = g["cos"], g["top1"]
    if own and g["margin"] and os.path.exists(QUALITY):
        with open(QUALITY) as f:
            q = json.load(f).get(f"{model}-{precision}.b{batch}")
        if q:
            cos = min(cos, round(q["cosMin"] - g["margin"], 4))
            if q.get("top1") is not None:
                top1 = min(top1, round(q["top1"] - g["margin"], 4))
    return cos, top1


def manifest():
    """models.tsv as a list of dicts (model, precision, repo, revision, path, size, title)."""
    rows = []
    with open(os.path.join(HERE, "models.tsv")) as f:
        cols = None
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if cols is None:
                cols = parts
                continue
            r = dict(zip(cols, parts))
            r["size"] = int(r["size"])
            rows.append(r)
    return rows


def row(model, precision):
    return next(r for r in manifest() if r["model"] == model and r["precision"] == precision)


def models():
    return list(dict.fromkeys(r["model"] for r in manifest()))


def onnx_path(r):
    """Local file of a manifest row: Hub rows under s1491/<repo name>/, local rows (repo `local`) under s1491/."""
    if r["repo"] == "local":
        return os.path.join(S1491, r["path"])
    return os.path.join(S1491, r["repo"].split("/")[1], r["path"])


def input_path(model, batch):
    return os.path.join(REF, f"{model}.b{batch}.in0.bin")


def reference_path(model, batch):
    return os.path.join(REF, f"{model}.b{batch}.out0.bin")


def bench_manifest_path(model, precision):
    return os.path.join(REF, f"{model}-{precision}.json")


def load_input(model, batch, size):
    return np.fromfile(input_path(model, batch), dtype=np.float32).reshape(batch, 3, size, size)


def percentile(sorted_ms, q):
    """Nearest-rank percentile of an ascending list (OnnxBench's p90Ms uses the same rule)."""
    k = min(len(sorted_ms), max(1, math.ceil(q / 100 * len(sorted_ms))))
    return sorted_ms[k - 1]


def timing(times_ms, batch):
    t = sorted(times_ms)
    med = t[len(t) // 2] if len(t) % 2 else (t[len(t) // 2 - 1] + t[len(t) // 2]) / 2
    return {"runs": len(t), "medMs": round(med, 4), "p90Ms": round(percentile(t, 90), 4), "minMs": round(t[0], 4),
            "imagesPerS": round(batch * 1000 / med, 2)}


def regate(res):
    """Re-applies the current thresholds to a cell JSON's stored cosMin / top1 (after a GATE change; matrix.py --regate)."""
    if res.get("cosMin") is None:
        return res
    need_cos, need_top1 = thresholds(res["model"], res["precision"], res["batch"])
    ok = res["cosMin"] >= need_cos and (res.get("top1") is None or res["top1"] >= need_top1)
    res["gateOk"] = bool(ok)
    res["gateNote"] = "" if ok else (f"quality gate: cosine {res['cosMin']}" + (f", top-1 {res['top1']}" if res.get("top1") is not None
                                                                              else "") + f" (needs >= {need_cos}"
                                     + (f", top-1 >= {need_top1}" if res.get("top1") is not None else "") + ")")
    return res


def gate(model, precision, batch, output, own=True):
    """Quality of one output tensor against the ORT CPU fp32 reference: {cosMin, top1, gateOk, gateNote}."""
    ref = np.fromfile(reference_path(model, batch), dtype=np.float32).reshape(batch, -1).astype(np.float64)
    out = np.asarray(output, dtype=np.float64)
    if out.size != ref.size:
        return {"cosMin": None, "top1": None, "gateOk": False, "gateNote": f"output size {out.size} vs reference {ref.size}"}
    out = out.reshape(batch, -1)
    if not np.all(np.isfinite(out)):
        return {"cosMin": None, "top1": None, "gateOk": False, "gateNote": "non-finite output"}
    cos = np.sum(out * ref, axis=1) / (np.linalg.norm(out, axis=1) * np.linalg.norm(ref, axis=1) + 1e-30)
    res = {"cosMin": round(float(np.min(cos)), 6)}
    need_cos, need_top1 = thresholds(model, precision, batch, own)
    ok = res["cosMin"] >= need_cos
    if ref.shape[1] == 1000:  # classifier logits
        res["top1"] = round(float(np.mean(np.argmax(out, axis=1) == np.argmax(ref, axis=1))), 4)
        ok = ok and res["top1"] >= need_top1
    else:
        res["top1"] = None
    res["gateOk"] = bool(ok)
    res["gateNote"] = "" if ok else (f"quality gate: cosine {res['cosMin']}" + (f", top-1 {res['top1']}" if res["top1"] is not None
                                                                                else "") + f" (needs >= {need_cos}"
                                     + (f", top-1 >= {need_top1}" if res["top1"] is not None else "") + ")")
    return res


def emit(result):
    print("RESULT " + json.dumps(result), flush=True)
