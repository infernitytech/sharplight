#!/usr/bin/env python3
"""Prints the CPU-against-llama.cpp tables of the public mirror's macos.yml runs (#242), without a GitHub token.

bench/arm64/cpu_vs_llama.py writes its table and profile excerpt as ::notice annotations; check-run annotations of a public
repository are readable anonymously (job logs, step summaries and artifacts are not). Anonymous API calls are limited to
60 per hour; set GITHUB_TOKEN to lift that.

usage: read_ci_results.py [--repo infernitytech/sharplight] [--runs 10] [--run RUN_ID]
"""

import argparse
import json
import os
import urllib.request

API = "https://api.github.com"
TITLES = ("cpu-vs-llama.cpp", "cpu-profile")


def get(path):
    request = urllib.request.Request(API + path, headers={"Accept": "application/vnd.github+json",
                                                          "User-Agent": "sharplight-bench-reader"})
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def notes_of_run(repo, run):
    notes = []
    for job in get(f"/repos/{repo}/actions/runs/{run['id']}/jobs?per_page=50")["jobs"]:
        if job["status"] != "completed":
            continue
        for annotation in get(f"/repos/{repo}/check-runs/{job['id']}/annotations?per_page=50"):
            if (annotation.get("title") or "").startswith(TITLES):
                notes.append((job["name"], annotation["title"], annotation["message"]))
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default="infernitytech/sharplight")
    parser.add_argument("--runs", type=int, default=10, help="newest runs to search for the first one with results")
    parser.add_argument("--run", type=int, help="a specific run id")
    args = parser.parse_args()
    if args.run:
        runs = [get(f"/repos/{args.repo}/actions/runs/{args.run}")]
    else:
        runs = get(f"/repos/{args.repo}/actions/workflows/macos.yml/runs?branch=main&per_page={args.runs}")["workflow_runs"]
    for run in runs:
        notes = notes_of_run(args.repo, run)
        if not notes:
            continue
        print(f"run {run['id']} ({run['created_at']}, {run['head_sha'][:8]}, {run['html_url']})\n")
        for job, title, message in notes:
            print(f"## {title} (job '{job}')\n\n{message}\n")
        return 0
    print(f"no run among the {len(runs)} newest has cpu-vs-llama.cpp annotations yet")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
