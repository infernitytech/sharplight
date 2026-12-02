#!/usr/bin/env python3
"""llama.cpp's proposals of the tiny Inkling 2 DSpark drafter (#918, mk_tiny_inkling2_dspark.py) on its tiny looped target, as the reference JSON
that SpeculativeDecodingTests.DflashDrafter_Proposes_ReferenceDrafts reads (<drafter gguf>.reference.json).

Runs llama-server (CPU, greedy, 3 drafts, one slot) with -v and reads every draft call from its log: the candidate-0 token of each block position
(llama.cpp's greedy chain), the context it continues (generate_draft's #tokens + the pending token) and the smallest top-2 gap of the proposal,
ln(p0 / p1) of the logged candidate probabilities (widened by their 3-decimal rounding).

    python inkling2_dspark_reference.py <llama.cpp build/bin> [models dir]
"""
import json
import math
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BIN = Path(sys.argv[1]).expanduser()
MODELS = Path(sys.argv[2] if len(sys.argv) > 2 else Path.home() / "models").expanduser()
TARGET = MODELS / "gguf" / "tiny-random-inkling2-wide-f32.gguf"
DRAFTER = MODELS / "gguf" / "tiny-random-inkling2-dspark-f32.gguf"
OUT = Path(str(DRAFTER) + ".reference.json")
PORT = 18918
NEW_TOKENS = 24
# Repeated motifs (ids of the unpadded vocabulary), as SpeculativeDecodingTests' prompts.
PROMPTS = [
    [11, 12, 13] * 4,
    [101, 230, 57, 640] * 3,
    [5, 900, 77, 300, 42] * 3,
    [400, 401, 402, 403, 404, 405] * 2,
]

log_path = OUT.with_suffix(".log")
log = open(log_path, "w")
server = subprocess.Popen([str(BIN / "llama-server"), "-m", str(TARGET), "-md", str(DRAFTER), "--spec-type", "draft-dspark", "--spec-draft-n-max", "3",
                           "-ngl", "0", "-ngld", "0", "--device", "none", "-devd", "none", "-v", "--port", str(PORT), "-c", "512", "-np", "1",
                           "-ctk", "f32", "-ctv", "f32"], stdout=log, stderr=subprocess.STDOUT)
try:
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1)
            break
        except Exception:
            time.sleep(0.5)
    outputs = []
    for prompt in PROMPTS:
        body = json.dumps({"prompt": prompt, "n_predict": NEW_TOKENS, "temperature": 0, "cache_prompt": False, "return_tokens": True}).encode()
        reply = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", body, {"Content-Type": "application/json"}), timeout=120)
        outputs.append(json.loads(reply.read())["tokens"])
finally:
    server.terminate()
    server.wait()
    log.close()

candidate = re.compile(r"draft candidate\s+(\d+), pos\s+(\d+):\s+(\d+) \(\s*([0-9.]+)\)")
draft = re.compile(r"generate_draft: id=(\d+), #tokens=(\d+)")
tasks, pending = {}, {}
current = None
for line in open(log_path, encoding="utf-8", errors="replace"):
    if m := candidate.search(line):
        c, pos, tok, p = int(m[1]), int(m[2]), int(m[3]), float(m[4])
        pending.setdefault(pos, {})[c] = (tok, p)
    elif m := draft.search(line):
        task = int(re.search(r"\| task (\d+) \|", line)[1])
        positions = sorted(pending)
        drafts = [pending[pos][0][0] for pos in positions]
        gaps = [math.log(max(pending[pos][0][1] - 5e-4, 1e-9) / (pending[pos][1][1] + 5e-4)) for pos in positions if 1 in pending[pos]]
        tasks.setdefault(task, []).append((int(m[2]) + 1, drafts, min(gaps) if gaps else 0.0))
        pending = {}

cases = []
assert len(tasks) == len(PROMPTS), sorted(tasks)
for prompt, output, task in zip(PROMPTS, outputs, sorted(tasks)):
    t = tasks[task]
    # A sequence may end early at the end-of-text token.
    assert 0 < len(output) <= NEW_TOKENS and all(n <= len(prompt) + len(output) for n, _, _ in t)
    cases.append({"prompt": prompt, "engine": {
        "output": output,
        "proposals": [d for _, d, _ in t],
        "gaps": [g for _, _, g in t],
        "context_lengths": [n for n, _, _ in t],
    }})
json.dump(cases, open(OUT, "w"), indent=1)
print("wrote", OUT, [len(c["engine"]["proposals"]) for c in cases], "proposals; smallest gaps", [round(min(c["engine"]["gaps"]), 3) for c in cases])
