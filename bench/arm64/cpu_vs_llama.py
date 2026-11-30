#!/usr/bin/env python3
"""Sharplight CPU against llama.cpp CPU on the same GGUF files (macos.yml, #242).

For every model: `llama-bench -m MODEL -p 128,512 -n 128 -r 3 -t THREADS` and `sharplight MODEL --cpu --bench 128` /
`--bench 512` (the per-run means of the bench line: prefill of N tokens from an empty cache, then DECODE_RUNS runs of 64 decode
steps, SHARPLIGHT_BENCH_DECODE_RUNS; #311: 3 by default, so the decode sd says how noisy a host is), then one
`SHARPLIGHT_CPU_PROFILE=1 --bench 512` run of every model (#343: the first one only before) for the per-op split of prefill and
decode, one `cpu-profile` notice per model. That run also compares its
own decode wall time per step with the decode ops' time per step (#311: per-step overhead outside the ops, e.g. thread pool
wake-ups, shows as wall > ops). `--ab-env NAME=VALUE` (repeatable) adds one more `--bench 128` run per model with that
variable set and a "tg128, NAME=VALUE" row (#344: `SHARPLIGHT_CPU_INT_DOT_ROW_PAIRS=0` against the default row pairs). With
`--ab-env` the tg128 decode runs are interleaved (#385): DECODE_RUNS rounds of one `--bench 128` process per variant with a
single decode run each (default, then every A/B setting, the order rotated by one per round), aggregated per variant, so a slow
phase of a drifting host (the M1 VM) hits every variant instead of one. The A/B processes skip the prefill repeats
(SHARPLIGHT_BENCH_PREFILL_REPEATS=0, only their decode is reported); pp128 is pooled over the default's processes.

Writes OUT/results.md (the table and the profile excerpt), OUT/results.json and the raw logs, appends results.md to
$GITHUB_STEP_SUMMARY, and prints the table and the profile excerpt as `::notice` annotations: check-run annotations of a
public repository can be read without a token (bench/arm64/read_ci_results.py), job logs, summaries and artifacts cannot.

usage: cpu_vs_llama.py --label HOST --cli Sharplight.Cli.dll --llama-bench PATH --threads N --out DIR MODEL.gguf...
"""

import argparse
import json
import os
import re
import subprocess
import sys

BENCH_LINE = re.compile(
    r"prefill (?P<n>\d+) tok: best [0-9.]+ ms = (?P<pp_best>[0-9.]+) tok/s.*?"
    r"per run: prefill (?P<pp>[0-9.]+) ± (?P<pp_sd>[0-9.]+) tok/s of (?P<pp_n>\d+), decode (?P<tg>[0-9.]+) ± (?P<tg_sd>[0-9.]+) tok/s")
PROFILE_HEADER = re.compile(r"^cpu profile (?P<phase>\S+): (?P<total>[0-9.]+) ms total")
PROFILE_LINE = re.compile(r"^  .*?\s(?P<ms>[0-9.]+) ms\s+[0-9.]+%\s+(?P<calls>\d+) calls$")
DECODE_STEPS = re.compile(r"decode: best (?P<best>[0-9.]+), median (?P<median>[0-9.]+), mean (?P<mean>[0-9.]+) tok/s")
TOP_OPS = 12


def run(command, log_path, env=None):
    """Runs a command, writes stdout + stderr to log_path and returns the combined output ('' when it failed to start)."""
    print("+ " + " ".join(command), flush=True)
    try:
        result = subprocess.run(command, capture_output=True, text=True, env=env, timeout=3600)
        output = result.stdout + result.stderr
        if result.returncode != 0:
            output += f"\n(exit code {result.returncode})\n"
    except (OSError, subprocess.TimeoutExpired) as error:
        output = f"(failed: {error})\n"
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(output)
    return output


def llama_bench(args, model, out, name):
    """llama-bench rates keyed 'pp128', 'pp512', 'tg128' -> (mean, sd), or {} when llama-bench is missing or failed."""
    if not args.llama_bench or not os.access(args.llama_bench, os.X_OK):
        return {}
    output = run([args.llama_bench, "-m", model, "-p", "128,512", "-n", "128", "-r", "3", "-t", str(args.threads),
                  "-ngl", "0", "-o", "jsonl"], os.path.join(out, f"{name}.llama-bench.log"))
    rates = {}
    for line in output.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        test = f"pp{row['n_prompt']}" if row.get("n_gen", 0) == 0 else f"tg{row['n_gen']}"
        rates[test] = (row["avg_ts"], row["stddev_ts"])
        rates.setdefault("build", row.get("build_commit", ""))
    return rates


def sharplight_bench(args, model, out, name, tokens, extra_env=None, suffix=None, decode_runs=None):
    """The bench line of `--cpu --bench TOKENS` as a dict (pp, pp_sd, pp_n, tg, tg_sd, pp_best) and the whole output.

    With extra_env and no suffix this is the single-decode-run profile run; otherwise decode_runs (default args.decode_runs)."""
    env = dict(os.environ)
    env["SHARPLIGHT_CPU_THREADS"] = str(args.threads)
    if decode_runs is None:
        decode_runs = 1 if extra_env and suffix is None else args.decode_runs
    env["SHARPLIGHT_BENCH_DECODE_RUNS"] = str(decode_runs)
    if extra_env:
        env.update(extra_env)
    if suffix is None:
        suffix = ".profile" if extra_env else ""
    output = run(["dotnet", args.cli, model, "--cpu", "--bench", str(tokens)],
                 os.path.join(out, f"{name}.sharplight-{tokens}{suffix}.log"), env)
    match = BENCH_LINE.search(output)
    return ({k: float(v) for k, v in match.groupdict().items()} if match else None), output


def aggregate(benches):
    """One bench dict from several single-decode-run processes: decode mean and sample sd over the processes, prefill pooled
    over all their timed prefills (mean and sample sd of the per-prefill rates), best prefill the fastest. None without any."""
    benches = [b for b in benches if b]
    if not benches:
        return None
    rates = [b["tg"] for b in benches]
    tg = sum(rates) / len(rates)
    tg_sd = (sum((r - tg) ** 2 for r in rates) / (len(rates) - 1)) ** 0.5 if len(rates) > 1 else 0.0
    count = sum(b["pp_n"] for b in benches)
    pp = sum(b["pp"] * b["pp_n"] for b in benches) / count
    squares = sum((b["pp_n"] - 1) * b["pp_sd"] ** 2 + b["pp_n"] * (b["pp"] - pp) ** 2 for b in benches)
    return {"pp": pp, "pp_sd": (squares / (count - 1)) ** 0.5 if count > 1 else 0.0, "pp_n": float(count),
            "pp_best": max(b["pp_best"] for b in benches), "tg": tg, "tg_sd": tg_sd, "tg_runs": rates}


def interleaved_tg128(args, model, out, name):
    """The default and every --ab-env variant of `--bench 128` in args.decode_runs interleaved rounds (#385), one process
    with one decode run per variant and round, the start rotated by one per round; returns (default, {setting: bench})."""
    variants = [(None, {}, "")] + [
        (setting, {setting.partition("=")[0]: setting.partition("=")[2], "SHARPLIGHT_BENCH_PREFILL_REPEATS": "0"},
         "." + re.sub(r"[^A-Za-z0-9_.=-]", "_", setting)) for setting in args.ab_env]
    runs = {setting: [] for setting, _, _ in variants}
    for round_ in range(args.decode_runs):
        for index in range(len(variants)):
            setting, env, suffix = variants[(index + round_) % len(variants)]
            runs[setting].append(sharplight_bench(args, model, out, name, 128, env or None,
                                                  f"{suffix}.run{round_ + 1}", decode_runs=1)[0])
    return aggregate(runs.pop(None)), {setting: aggregate(benches) for setting, benches in runs.items()}


def profile_excerpt(output):
    """The TOP_OPS most expensive ops of every phase of a SHARPLIGHT_CPU_PROFILE=1 report."""
    lines, kept = [], 0
    for line in output.splitlines():
        if PROFILE_HEADER.match(line):
            lines.append(line)
            kept = 0
        elif lines and line.startswith("  ") and kept < TOP_OPS:
            lines.append(line.rstrip())
            kept += 1
    return lines


def decode_overhead(output):
    """Wall against op time per decode step of one SHARPLIGHT_CPU_PROFILE=1 bench run, as a text line ('' when not parsable).

    Ops: the T=1 table's total over its steps (the lm head's call count, the smallest of the table: the 64 timed steps plus the
    warm-up step, which also pays first-call JIT tiers). Wall: the bench line's mean / median decode step of the same run.
    """
    total, steps, decode = None, None, DECODE_STEPS.search(output)
    in_decode = False
    for line in output.splitlines():
        header = PROFILE_HEADER.match(line)
        if header:
            in_decode = header["phase"] == "T=1"
            if in_decode:
                total = float(header["total"])
            continue
        entry = PROFILE_LINE.match(line) if in_decode else None
        if entry:
            calls = int(entry["calls"])
            steps = calls if steps is None else min(steps, calls)
    if not (total and steps and decode):
        return ""
    ops = total / steps
    mean, median = 1000 / float(decode["mean"]), 1000 / float(decode["median"])
    return (f"decode per step (profiled --bench 512 run): wall mean {mean:.1f} ms, median {median:.1f} ms; "
            f"ops {ops:.1f} ms ({total:.1f} ms over {steps} steps incl. warm-up); wall - ops {mean - ops:+.1f} ms")


def fmt(rate):
    return f"{rate[0]:.1f} ± {rate[1]:.1f}" if rate else "–"


def ratio(ours, theirs):
    return f"{ours / theirs:.2f}x" if ours and theirs else "–"


def annotate(title, text):
    """A ::notice annotation; GitHub keeps the newlines of %0A-escaped messages (at most 10 notices per step)."""
    escaped = text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
    print(f"::notice title={title}::{escaped}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="host name in the table, e.g. 'Linux arm64, Neoverse N2, 4 vCPU'")
    parser.add_argument("--cli", required=True, help="Sharplight.Cli.dll")
    parser.add_argument("--llama-bench", default="", help="llama-bench binary (rows without llama.cpp when missing)")
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument("--decode-runs", type=int, default=3, help="decode runs of 64 steps per Sharplight bench (SHARPLIGHT_BENCH_DECODE_RUNS)")
    parser.add_argument("--ab-env", action="append", default=[], metavar="NAME=VALUE",
                        help="one more --bench 128 decode row per model with this variable set (repeatable)")
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    results, build = [], ""
    for model in args.models:
        name = os.path.splitext(os.path.basename(model))[0]
        llama = llama_bench(args, model, args.out, name)
        build = build or llama.get("build", "")
        if args.ab_env:
            default, ab = interleaved_tg128(args, model, args.out, name)
            ours = {128: default, 512: sharplight_bench(args, model, args.out, name, 512)[0]}
        else:
            ours = {tokens: sharplight_bench(args, model, args.out, name, tokens)[0] for tokens in (128, 512)}
            ab = {}
        results.append({"model": name, "llama": {k: v for k, v in llama.items() if k != "build"},
                        "sharplight": {str(k): v for k, v in ours.items()}, "ab": ab})

    def rate(entry, tokens, key):
        bench = entry["sharplight"][str(tokens)]
        return (bench[key], bench[key + "_sd"]) if bench else None

    rows = [
        f"**{args.label}**, {args.threads} threads; tok/s, mean ± sd of the runs; llama.cpp CPU {build or '(not run)'} "
        f"(`llama-bench -p 128,512 -n 128 -r 3 -ngl 0`, no BLAS / Metal), Sharplight `--cpu --bench 128` / `--bench 512` "
        f"(5 prefills; decode: {args.decode_runs} run{'s' if args.decode_runs != 1 else ''} of 64 steps after the prompt"
        f"{'; tg128 rows: runs interleaved over the variants, one process per run' if args.ab_env else ''}). "
        f"Ratio = Sharplight / llama.cpp.",
        "",
        "| Model | Test | llama.cpp | Sharplight | Ratio |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in results:
        llama = entry["llama"]
        for test, tokens in (("pp128", 128), ("pp512", 512)):
            ours = rate(entry, tokens, "pp")
            rows.append(f"| {entry['model']} | {test} | {fmt(llama.get(test))} | {fmt(ours)} | "
                        f"{ratio(ours and ours[0], llama.get(test, (0,))[0])} |")
        ours = rate(entry, 128, "tg")
        rows.append(f"| {entry['model']} | tg128 (Sharplight: 64 steps after 128) | {fmt(llama.get('tg128'))} | "
                    f"{fmt(ours)} | {ratio(ours and ours[0], llama.get('tg128', (0,))[0])} |")
        for setting, bench in entry["ab"].items():
            other = (bench["tg"], bench["tg_sd"]) if bench else None
            rows.append(f"| {entry['model']} | tg128, {setting} | {fmt(llama.get('tg128'))} | "
                        f"{fmt(other)} | {ratio(other and other[0], llama.get('tg128', (0,))[0])} |")
    table = "\n".join(rows)

    profiles = {}
    if not args.no_profile:
        for model in args.models:
            name = os.path.splitext(os.path.basename(model))[0]
            _, output = sharplight_bench(args, model, args.out, name, 512, {"SHARPLIGHT_CPU_PROFILE": "1"})
            profile = profile_excerpt(output)
            overhead = decode_overhead(output)
            if overhead:
                profile.append(overhead)
            if profile:
                profiles[os.path.basename(model)] = profile

    markdown = f"### Sharplight CPU vs llama.cpp CPU ({args.label})\n\n{table}\n"
    for model, profile in profiles.items():
        markdown += (f"\n`SHARPLIGHT_CPU_PROFILE=1 --cpu --bench 512` on {model} "
                     f"(top {TOP_OPS} ops; T=1 decode, T>1 prefill):\n\n```\n" + "\n".join(profile) + "\n```\n")
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as file:
        file.write(markdown)
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as file:
        json.dump({"label": args.label, "threads": args.threads, "llama_build": build, "results": results,
                   "profiles": profiles}, file, indent=2)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(markdown)
    print(markdown)
    annotate(f"cpu-vs-llama.cpp: {args.label}", table)
    for model, profile in profiles.items():
        annotate(f"cpu-profile: {args.label}: {model}", "\n".join(profile))
    # Fails the step (continue-on-error in the workflow) when no Sharplight run produced a bench line.
    return 0 if any(v for entry in results for v in entry["sharplight"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
