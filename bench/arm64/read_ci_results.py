#!/usr/bin/env python3
"""Prints the CPU-against-llama.cpp tables (#242) or the test results (--tests, #261) of the public mirror's macos.yml runs, without a token.

bench/arm64/cpu_vs_llama.py writes its table and profile excerpt as ::notice annotations (the IntGemm micro kernel step "int-tile ...", #293; the IntGemm panel pack step "int-pack ...", #322; neondot prefill by rows "int-gemm-sweep ...", #307; the fused int-dot matvec step "int-dot ...", #302; the tiled attention step "attention ...", #303; the SiLU micro benchmark "silu ...", #376; NativeAOT CPU prefill by IlcInstructionSet on linux-arm64 "aot-isa ...", #707), tools/xunit-annotations.py the suites'
counts and failed tests ("xunit-counts" notices; the metal job's "[mtl] fallback" lines as "mtl-fallback <name>" warnings and its LLM
prefill / decode lines as "metal-bench" / "metal-async" notices, #893, and its gemm_sg form A/B as "metal-sg <tokens>" (prefill per
form and round) and "metal-sg-gemm <form>" (GemmThroughputTests TFLOPS and checksums) notices, #914, "xunit-failures <file>" errors), tools/xunit-run.py a suite's
exit code and console tail when its process fails without a failed test to show ("xunit-exit <name>" errors, #392) and a green suite's tests over its -longRunning limit ("xunit-slow <name>" notices, #393) and the Vulkan suites' device teardown when it took over 1 s ("device-teardown <name>" notices, #578) and their pipeline creation times ("vulkan-pipelines <name>" notices, #581), the MoltenVK jobs the size of their kernel cache ("kernel-cache <job>" notices, #549; a cache step's own warnings are listed as "cache-warning", #551), and the Studio job's Velopack step the tail of its
output when it fails ("velopack" errors, --velopack, #314); check-run annotations of a public repository are
readable anonymously (job logs, step summaries and artifacts are not). Anonymous API calls are limited to
60 per hour; set GITHUB_TOKEN to lift that.

The NativeAOT job `aot` reports each step (model download and its SHA-256, the check on Metal + CPU, the CLI, the library
validation diagnostics) as an "aot-step <name>" notice with its time or an error with the failure's lines (--aot, #685).
android.yml's steps report the same way, and its comparisons with the desktop as "android-check <name>" (--workflow android.yml --aot, #708).

studio.yml's PDFium check (packaging/smoke/studio-pdfium-check.sh) reports each --pdf-check line and the macOS bundle's codesign result as
"PDFium (<rid>)" notices / warnings / errors, studio-published-smoke.yml its --pdf-check line as "Studio smoke (<rid>)" (--studio, #782);
--studio also lists the jobs' untitled failures ("Process completed with exit code N").

usage: read_ci_results.py [--repo infernitytech/sharplight] [--runs 10] [--run RUN_ID] [--workflow macos.yml] [--tests | --velopack | --aot | --studio]
"""

import argparse
import json
import os
import urllib.request

API = "https://api.github.com"
BENCH_TITLES = ("cpu-vs-llama.cpp", "cpu-profile", "int-tile", "int-pack", "int-gemm-sweep", "int-dot", "attention", "silu", "aot-isa")
TEST_TITLES = ("xunit-counts", "xunit-failures", "xunit-exit", "xunit-slow", "device-teardown", "kernel-cache", "vulkan-pipelines", "xunit-trace",
               "mtl-fallback", "metal-bench", "metal-async", "metal-sg")  # metal-sg: gemm_sg forms, also metal-sg-gemm (#914)
VELOPACK_TITLES = ("velopack",)
STUDIO_TITLES = ("PDFium", "Studio smoke")  # studio.yml / studio-published-smoke.yml (#782)
AOT_TITLES = ("aot-step", "c-api ", "android-check")  # c-api.yml's own notices / warnings / errors per runtime (#754) and android.yml's comparisons (#708)


def get(path):
    request = urllib.request.Request(API + path, headers={"Accept": "application/vnd.github+json",
                                                          "User-Agent": "sharplight-bench-reader"})
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def notes_of_run(repo, run, titles):
    notes = []
    for job in get(f"/repos/{repo}/actions/runs/{run['id']}/jobs?per_page=50")["jobs"]:
        if job["status"] != "completed":
            continue
        for annotation in get(f"/repos/{repo}/check-runs/{job['id']}/annotations?per_page=50"):
            # actions/cache reports a failed save as an untitled warning of a green step (#551).
            message = annotation.get("message") or ""
            if titles is TEST_TITLES and message.startswith(("Failed to save:", "Cache save failed", "Failed to restore:")):
                notes.append((job["name"], "cache-warning", message))
            elif titles is STUDIO_TITLES and annotation.get("annotation_level") == "failure" and not annotation.get("title"):
                notes.append((job["name"], "failure", message))
            elif (annotation.get("title") or "").startswith(titles):
                notes.append((job["name"], annotation["title"], annotation["message"]))
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default="infernitytech/sharplight")
    parser.add_argument("--runs", type=int, default=10, help="newest runs to search for the first one with results")
    parser.add_argument("--run", type=int, help="a specific run id")
    parser.add_argument("--workflow", default="macos.yml", help="the workflow whose main runs are searched (c-api.yml: its steps with --aot)")
    parser.add_argument("--tests", action="store_true", help="test counts and failed tests instead of the CPU benchmark")
    parser.add_argument("--velopack", action="store_true", help="the Studio job's Velopack packaging errors instead of the CPU benchmark")
    parser.add_argument("--aot", action="store_true", help="the NativeAOT job's step annotations (aot-step) instead of the CPU benchmark")
    parser.add_argument("--studio", action="store_true", help="the Studio workflows' PDFium / smoke annotations (use --workflow studio.yml or studio-published-smoke.yml)")
    args = parser.parse_args()
    if args.run:
        runs = [get(f"/repos/{args.repo}/actions/runs/{args.run}")]
    else:
        runs = get(f"/repos/{args.repo}/actions/workflows/{args.workflow}/runs?branch=main&per_page={args.runs}")["workflow_runs"]
    titles = (TEST_TITLES if args.tests else VELOPACK_TITLES if args.velopack else AOT_TITLES if args.aot
              else STUDIO_TITLES if args.studio else BENCH_TITLES)
    for run in runs:
        notes = notes_of_run(args.repo, run, titles)
        if not notes:
            continue
        print(f"run {run['id']} ({run['created_at']}, {run['head_sha'][:8]}, {run['html_url']})\n")
        for job, title, message in notes:
            print(f"## {title} (job '{job}')\n\n{message}\n")
        return 0
    print(f"no run among the {len(runs)} newest has {titles[0]} annotations yet")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
