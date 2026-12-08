#!/usr/bin/env python3
"""#1491 matrix driver: every model x precision x engine x batch cell of this host, one process per cell, gated on foreign GPU / CPU load.
usage: matrix.py [--out DIR] [--engines LIST] [--models LIST] [--precisions LIST] [--batches 1,8,32] [--runs 200] [--budget-s 120]
                 [--cpu-budget-s 60] [--limit 6] [--max-load 16] [--tries 3] [--dry-run]
Engines (ENGINES below): Sharplight CUDA / Vulkan / CPU (bench/onnx/OnnxBench), ONNX Runtime CUDA EP / TensorRT EP / CPU EP
(ort_cell.py) and native TensorRT (trt_cell.py). Cells that can't run by construction are written as n/a with the reason (NA below).
On macOS (#1493, Mac mini M6) the engines are MAC_ENGINES: Sharplight Metal / CPU (arm64) and ORT CoreML EP / CPU EP (arm64); the
CPU engines get their own ids (`-arm64`) so the report can put both hosts' folders side by side. There is no nvidia-smi: the GPU
quiet gate and the per-second samples read the GPU's "Device Utilization %" (ioreg, AGX accelerator), which can't tell our process
from others, so Mac GPU cells are gated before they start (<= --limit % over 5 s) and never retried as disturbed.

Per cell: wait until the GPU is quiet (GPU cells: other processes' SM use <= --limit % over 5 s, nvidia-smi pmon) and the host's
1-minute load average is <= --max-load (CPU cells; at most --quiet-wait-s, then the cell runs anyway and keeps the load it saw), run the
cell with nvidia-smi pmon + clock / power sampling, and repeat it (up to --tries) when other processes used more than --limit % of the
SMs while it ran (the s234_gate.sh rule; the cell keeps its last try and is marked `disturbed`). The quality gate (common.gate) is
applied to every engine's output; a cell that fails it has status `failed` and is shown as failed in the report, not as fast.
Output in --out (default bench/results/s1491/<host>): cells/<engine>_<model>-<precision>_b<batch>.json (+ .log),
status.tsv (model, precision, engine, batch, status ok|failed|fail|n/a|disturbed, images/s, median ms, p90 ms, note) and env.txt."""
import argparse
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common  # noqa: E402

ENGINES = ["sharplight-cuda", "sharplight-vulkan", "sharplight-cpu", "ort-cuda", "ort-trt", "ort-cpu", "tensorrt"]
MAC_ENGINES = ["sharplight-metal", "sharplight-cpu-arm64", "ort-coreml", "ort-cpu-arm64"]
ALL_ENGINES = ENGINES + MAC_ENGINES
MAC = sys.platform == "darwin"
NO_TENSORRT_MAC = "TensorRT is NVIDIA-only (no TensorRT EP / native TensorRT on macOS)"
# (engine, precision or None = all): reason the cell can't run.
NA = {
    ("tensorrt", "int8-dyn"): "TensorRT does not parse DynamicQuantizeLinear / MatMulInteger / ConvInteger",
    ("ort-trt", "int8-dyn"): "the TensorRT EP rejects the file (its integer-op outputs have no shapes: 'run shape inference first')",
}
NO_VULKAN = "ONNX Runtime has no Vulkan EP (TensorRT is CUDA only)"
ONNXBENCH = os.environ.get("ONNXBENCH", os.path.join(BENCH, "onnx", "OnnxBench", "bin", "Release", "net11.0", "OnnxBench"))
ORT_PY = os.path.expanduser(os.environ.get("ORT_PY", "~/venvs/vitbench/bin/python"))


def host():
    return socket.gethostname().split(".")[0]


def is_cpu(engine):
    return "cpu" in engine.split("-")


def backend(engine):
    """OnnxBench provider / ort_cell.py provider of an engine id (sharplight-cpu-arm64 -> cpu, ort-coreml -> coreml)."""
    return engine.split("-")[1]


def mac_gpu_util():
    """The Apple GPU's "Device Utilization %" (ioreg, AGX accelerator; every process together), or None."""
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator", "-w", "0"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    i = out.find('"Device Utilization %"=')
    if i < 0:
        return None
    digits = out[i + 23:i + 27].split(",")[0].split("}")[0]
    return float(digits) if digits.strip().isdigit() else None


def gpu_index():
    return os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"


class Monitor:
    """nvidia-smi pmon (per-process SM %) and clock / power sampling while a cell runs."""

    def __init__(self, path):
        self.path = path
        self.procs = []

    def __enter__(self):
        self.load_before = os.getloadavg()[0]
        if MAC:
            self.samples, self.stop = [], threading.Event()

            def sample():
                while not self.stop.wait(1):
                    u = mac_gpu_util()
                    if u is not None:
                        self.samples.append(u)
            self.thread = threading.Thread(target=sample, daemon=True)
            self.thread.start()
            return self
        g = gpu_index()
        self.pmon = open(self.path + ".pmon.txt", "w")
        self.smi = open(self.path + ".smi.txt", "w")
        self.procs = [subprocess.Popen(["nvidia-smi", "pmon", "-i", g, "-s", "u", "-d", "1"], stdout=self.pmon, stderr=subprocess.STDOUT),
                      subprocess.Popen(["nvidia-smi", "-i", g, "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,"
                                        "utilization.gpu,clocks_event_reasons.active", "--format=csv,noheader", "-l", "1"],
                                       stdout=self.smi, stderr=subprocess.STDOUT)]
        self.load_before = os.getloadavg()[0]
        return self

    def __exit__(self, *exc):
        if MAC:
            self.stop.set()
            self.thread.join()
            self.load_after = os.getloadavg()[0]
            return
        for p in self.procs:
            p.terminate()
            p.wait()
        self.pmon.close()
        self.smi.close()
        self.load_after = os.getloadavg()[0]

    def summary(self, own_pids):
        """{foreignSm (mean % over the seconds the cell's process used the GPU, or all seconds), foreignSmMax, smClockMHz (median),
        powerW (median), load}. Mac: gpuUtil (median Device Utilization % while the cell ran, ours included) instead of the SM figures."""
        if MAC:
            u = sorted(self.samples)
            return {"foreignSm": 0, "gpuUtil": u[len(u) // 2] if u else None, "loadBefore": round(self.load_before, 1),
                    "loadAfter": round(self.load_after, 1)}
        secs, cur, seen = [], {}, set()
        with open(self.path + ".pmon.txt") as f:
            for line in f:
                t = line.split()
                if line.startswith("#") or len(t) < 4 or not t[1].isdigit():
                    continue
                if t[1] in seen:
                    secs.append(cur)
                    cur, seen = {}, set()
                seen.add(t[1])
                sm = 0 if t[3] == "-" else int(t[3])
                k = "own" if int(t[1]) in own_pids else "foreign"
                cur[k] = cur.get(k, 0) + sm
        secs.append(cur)
        busy = [s for s in secs if s.get("own", 0) >= 10] or secs
        foreign = [s.get("foreign", 0) for s in busy]
        clocks, power = [], []
        with open(self.path + ".smi.txt") as f:
            for line in f:
                p = [x.strip() for x in line.split(",")]
                if len(p) >= 4 and p[1].endswith("MHz"):
                    clocks.append(float(p[1].split()[0]))
                    try:
                        power.append(float(p[3].split()[0]))
                    except ValueError:
                        pass
        return {"foreignSm": round(sum(foreign) / len(foreign), 1) if foreign else 0, "foreignSmMax": max(foreign, default=0),
                "smClockMHz": statistics.median(clocks) if clocks else None, "powerW": statistics.median(power) if power else None,
                "loadBefore": round(self.load_before, 1), "loadAfter": round(self.load_after, 1)}


def foreign_now(seconds=5):
    """Mean GPU utilization % over a few seconds while nothing of ours runs (nvidia-smi --query-gpu; `pmon -c` can hang)."""
    vals = []
    for _ in range(seconds):
        if MAC:
            u = mac_gpu_util()
            if u is not None:
                vals.append(u)
            time.sleep(1)
            continue
        try:
            out = subprocess.run(["nvidia-smi", "-i", gpu_index(), "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            vals.append(float(out))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        time.sleep(1)
    return sum(vals) / len(vals) if vals else 0.0


def wait_quiet(gpu, a):
    """Waits for a quiet GPU (gpu cells) or host (cpu cells); returns the note of what it saw when it gave up, else ''."""
    end = time.time() + a.quiet_wait_s
    while True:
        f = foreign_now() if gpu else 0
        load = os.getloadavg()[0]
        if f <= a.limit and (gpu or load <= a.max_load):
            return ""
        if time.time() > end:
            return f"never quiet (foreign SM {f:.0f} %, load {load:.1f})"
        time.sleep(10)


def command(engine, model, precision, batch, a, out_file):
    runs = ["--runs", str(a.runs), "--budget-s", str(a.cpu_budget_s if is_cpu(engine) else a.budget_s), "--min-runs",
            str(a.cpu_min_runs if is_cpu(engine) else a.min_runs), "--warmup-s", str(a.warmup_s)]
    if engine.startswith("sharplight-"):
        # GPU: ORT's CUDA EP and TensorRT run every f32 GEMM (all of fp32, the f32 parts of the fp16 / int8 files) on TF32 by default,
        # so Sharplight runs its TF32-class MatrixPrecision.Fast there (--sharplight-strict keeps the default Strict: split-f16 GEMMs
        # at ~fp32 accuracy, 1.3-2x slower on these files).
        # Metal (#1493): the same Fast class; ORT's CoreML EP runs MLProgram in fp16 on the GPU / ANE where CoreML wants.
        fast = ["--fast-precision"] if not is_cpu(engine) and not a.sharplight_strict else []
        return [ONNXBENCH, common.bench_manifest_path(model, precision), backend(engine), "--batch", str(batch)] + fast + runs
    if engine.startswith("ort-"):
        return [ORT_PY, os.path.join(HERE, "ort_cell.py"), model, precision, backend(engine), str(batch), "--out", out_file] + runs
    return [ORT_PY, os.path.join(HERE, "trt_cell.py"), model, precision, str(batch), "--out", out_file] + runs


def run_cell(engine, model, precision, batch, a, cells):
    name = f"{engine}_{model}-{precision}_b{batch}"
    base = os.path.join(cells, name)
    dump = tempfile.mkdtemp(prefix="s1491-out-")
    out_file = os.path.join(dump, "out0.f32")
    env = dict(os.environ, SHARPLIGHT_ONNX_MODELS=common.ROOT, ONNXBENCH_DUMP_OUTPUTS=dump)
    gpu = not is_cpu(engine)
    res = {}
    for attempt in range(1, a.tries + 1):
        quiet = wait_quiet(gpu, a)
        cmd = command(engine, model, precision, batch, a, out_file)
        t0 = time.time()
        with open(base + ".log", "w") as log, Monitor(base) as mon:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True, env=env, cwd=HERE)
            pids = {p.pid}

            def children():  # dotnet / python children of the cell process (pmon names the process that owns the context)
                while p.poll() is None:
                    try:
                        for c in subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split():
                            pids.add(int(c))
                    except (OSError, ValueError):
                        pass
                    time.sleep(2)

            threading.Thread(target=children, daemon=True).start()
            try:
                stdout, _ = p.communicate(timeout=a.timeout_s)
            except subprocess.TimeoutExpired:
                p.kill()
                stdout, _ = p.communicate()
                stdout += "\nRESULT " + json.dumps({"error": f"timeout after {a.timeout_s} s"})
            log.write(stdout)
        line = next((ln for ln in reversed(stdout.splitlines()) if ln.startswith("RESULT ")), None)
        res = json.loads(line[7:]) if line else {"error": f"no RESULT line (exit {p.returncode})"}
        res.update(mon.summary(pids))
        res.update({"cell": name, "engine": engine, "model": model, "precision": precision, "batch": batch, "attempt": attempt,
                    "wallS": round(time.time() - t0, 1), "quietNote": quiet})
        if engine.startswith("sharplight-"):
            normalize_sharplight(res, model, precision, batch, out_file)
        if res.get("error") or res.get("foreignSm", 0) <= a.limit or not gpu or MAC:
            break
    shutil.rmtree(dump, ignore_errors=True)
    if MAC and p.returncode == -9 and not line:
        # macOS kills a process that exhausts memory + swap (jetsam, SIGKILL): the cell doesn't fit the 16 GB Mac mini (#1493)
        res["status"] = "n/a"
        res["note"] = "does not fit: killed by macOS under memory pressure (16 GB unified memory, SIGKILL)"
        res.pop("error", None)
    elif res.get("error"):
        res["status"] = "fail"
    elif not res.get("gateOk"):
        res["status"] = "failed"
    elif gpu and res.get("foreignSm", 0) > a.limit:
        res["status"] = "disturbed"
    else:
        res["status"] = "ok"
    with open(base + ".json", "w") as f:
        json.dump(res, f, indent=1)
    return res


def normalize_sharplight(res, model, precision, batch, out_file):
    """OnnxBench's RESULT keys -> the matrix's (timing over all timed runs, gate on the dumped output)."""
    if res.get("stage") != "ok":
        res["error"] = res.get("error") or f"stopped at {res.get('stage')}"
        return
    import numpy as np
    res["imagesPerS"] = round(batch * 1000 / res["medMs"], 2)
    res["loadS"] = round((res.get("importMs", 0) + res.get("compileMs", 0)) / 1000, 2)
    if os.path.exists(out_file):
        res.update(common.gate(model, precision, batch, np.fromfile(out_file, dtype=np.float32)))
    else:
        res["error"] = "no output dump"


def regate_dir(out):
    """common.regate over every cell JSON of a results folder, then its status.tsv line (status ok <-> failed)."""
    import glob
    for path in sorted(glob.glob(os.path.join(out, "cells", "*.json"))):
        with open(path) as f:
            res = json.load(f)
        if res.get("status") not in ("ok", "failed", "disturbed") or res.get("cosMin") is None:
            continue
        before = res["status"]
        common.regate(res)
        if res["gateOk"]:
            res["status"] = "disturbed" if before == "disturbed" else "ok"
        else:
            res["status"] = "failed"
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        record_status(out, res)
        if res["status"] != before:
            print(f"{res['cell']}: {before} -> {res['status']} (cosine {res['cosMin']})")


def record_status(out, res):
    path = os.path.join(out, "status.tsv")
    key = (res["model"], res["precision"], res["engine"], str(res["batch"]))
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            rows = [ln.rstrip("\n").split("\t") for ln in f if ln.strip() and not ln.startswith("model\t")]
    rows = [r for r in rows if tuple(r[:4]) != key]
    note = res.get("error") or res.get("gateNote") or res.get("note") or ""
    if res["status"] == "disturbed":
        note = f"foreign SM {res.get('foreignSm')} % while it ran"
    rows.append(list(key) + [res["status"], str(res.get("imagesPerS", "")), str(res.get("medMs", "")), str(res.get("p90Ms", "")),
                             note.replace("\t", " ").replace("\n", " ")[:300]])
    order = {e: i for i, e in enumerate(ALL_ENGINES)}
    rows.sort(key=lambda r: (r[0], common.PRECISIONS.index(r[1]) if r[1] in common.PRECISIONS else 9, order.get(r[2], 99), int(r[3])))
    with open(path, "w") as f:
        f.write("model\tprecision\tengine\tbatch\tstatus\timages_per_s\tmedian_ms\tp90_ms\tnote\n")
        f.writelines("\t".join(r) + "\n" for r in rows)


def write_env(out):
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return "?"
    if MAC:
        lines = [f"host {host()} {platform.platform()}",
                 "gpu " + run(["sh", "-c", "system_profiler SPDisplaysDataType | grep -E 'Chipset Model|Total Number of Cores|Metal' | "
                               "sed 's/^ *//' | paste -sd ';' -"]),
                 "cpu " + run(["sysctl", "-n", "machdep.cpu.brand_string"]) + ", " + run(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
                 + " P + " + run(["sysctl", "-n", "hw.perflevel1.physicalcpu"]) + " E cores, "
                 + str(round(int(run(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30)) + " GB",
                 "sharplight " + run(["git", "-C", HERE, "rev-parse", "--short=9", "HEAD"]),
                 "onnxruntime " + run([ORT_PY, "-c", "import onnxruntime; print(onnxruntime.__version__, onnxruntime.get_available_providers())"]),
                 "dotnet " + run(["dotnet", "--version"]),
                 "date " + time.strftime("%Y-%m-%d %H:%M %Z")]
        with open(os.path.join(out, "env.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        return
    lines = [f"host {host()} {platform.platform()}",
             "gpu " + run(["nvidia-smi", "-i", gpu_index(), "--query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm",
                           "--format=csv,noheader"]),
             "cpu " + run(["sh", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"]),
             "sharplight " + run(["git", "-C", HERE, "rev-parse", "--short=9", "HEAD"]),
             "onnxruntime / tensorrt " + run([ORT_PY, "-c", "import onnxruntime, tensorrt; print(onnxruntime.__version__, tensorrt.__version__)"]),
             "dotnet " + run(["dotnet", "--version"]),
             "date " + time.strftime("%Y-%m-%d %H:%M %Z")]
    with open(os.path.join(out, "env.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BENCH, "results", "s1491", host()))
    ap.add_argument("--engines", default=",".join(MAC_ENGINES if MAC else ENGINES))
    ap.add_argument("--models", default=",".join(common.models()))
    ap.add_argument("--precisions", default=",".join(common.PRECISIONS))
    ap.add_argument("--batches", default=",".join(map(str, common.BATCHES)))
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--min-runs", type=int, default=30)
    ap.add_argument("--cpu-min-runs", type=int, default=10, help="CPU cells: DINOv2-L batch 32 runs 2-8 s on ORT CPU")
    ap.add_argument("--budget-s", type=float, default=120)
    ap.add_argument("--cpu-budget-s", type=float, default=60)
    ap.add_argument("--warmup-s", type=float, default=2)
    ap.add_argument("--limit", type=float, default=6, help="foreign SM %% a GPU cell tolerates (s234_gate.sh)")
    ap.add_argument("--max-load", type=float, default=4 if MAC else 16, help="1-minute load average a CPU cell waits for (Mac mini: 4)")
    ap.add_argument("--quiet-wait-s", type=float, default=180)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--timeout-s", type=float, default=1800)
    ap.add_argument("--sharplight-strict", action="store_true", help="Sharplight GPU cells at the default Strict precision")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--regate", action="store_true", help="re-apply the current quality gate to --out's cell JSONs and status.tsv, run nothing")
    a = ap.parse_args()
    if a.regate:
        regate_dir(a.out)
        return
    cells = os.path.join(a.out, "cells")
    os.makedirs(cells, exist_ok=True)
    if not a.dry_run:
        write_env(a.out)
    engines = a.engines.split(",")
    # GPU cells first, CPU cells last (they wait for a quiet host, and other agents' builds come and go).
    plan = [(m, p, e, b) for cpu in (False, True) for m in a.models.split(",") for p in a.precisions.split(",") for e in engines
            if is_cpu(e) == cpu for b in map(int, a.batches.split(","))]
    for model, precision, engine, batch in plan:
        reason = NA.get((engine, precision))
        if reason:
            res = {"model": model, "precision": precision, "engine": engine, "batch": batch, "status": "n/a", "note": reason}
        elif a.dry_run:
            print("plan:", " ".join(command(engine, model, precision, batch, a, "OUT")))
            continue
        else:
            res = run_cell(engine, model, precision, batch, a, cells)
        record_status(a.out, res)
        print(f"{time.strftime('%H:%M:%S')} {engine:18s} {model}-{precision} b{batch}: {res['status']} "
              f"{res.get('imagesPerS', '')} img/s (med {res.get('medMs', '')} ms, p90 {res.get('p90Ms', '')}) "
              f"cos {res.get('cosMin', '')} foreign {res.get('foreignSm', '')} % load {res.get('loadBefore', '')} "
              f"{(res.get('error') or res.get('gateNote') or res.get('note') or '')[:160]}", flush=True)
    if not a.dry_run:
        for model in a.models.split(","):
            for precision in a.precisions.split(","):
                for batch in map(int, a.batches.split(",")):
                    if MAC:
                        record_status(a.out, {"model": model, "precision": precision, "engine": "tensorrt-mac", "batch": batch,
                                              "status": "n/a", "note": NO_TENSORRT_MAC})
                        continue
                    record_status(a.out, {"model": model, "precision": precision, "engine": "ort-vulkan", "batch": batch,
                                          "status": "n/a", "note": NO_VULKAN})

if __name__ == "__main__":
    main()
