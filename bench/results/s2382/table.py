# #2382: gate-cell tables from bench/results/s2382/fedora-blackwell (and #2191's for reference).
# Runs: compact (sharplight-cuda, 16:25), vLLM (16:52, try 2), stored (sharplight-cuda-stored, SHARPLIGHT_Q4Z_COMPACT=0, 17:04),
# compact2 (17:16), vLLM-2 (17:27). usage: python3 -I table.py
import json, os
R = os.path.dirname(os.path.abspath(__file__))
RUNS = [('#2191 SL stored', '../s2191', 'sharplight-cuda'), ('SL compact', '.', 'sharplight-cuda'), ('SL stored', '.', 'sharplight-cuda-stored'),
        ('SL compact2', '.', 'sharplight-cuda-compact2'), ('vLLM', '.', 'vllm'), ('vLLM-2', '.', 'vllm-2')]
def get(d, eng, cell):
    p = f'{R}/{d}/fedora-blackwell/qwen27b-w4a16.{eng}.{cell}.json'
    return json.load(open(p)) if os.path.exists(p) else None
CELLS = [f'{ph}_c{c}' for ph in ('closed', 'poisson') for c in (1, 4, 16, 64)] + ['long_c16']
for key, name in (('agg_tok_s', 'tok/s'), ('itl_p50_ms', 'ITL p50 ms'), ('itl_p99_ms', 'ITL p99 ms'), ('ttft_p50_ms', 'TTFT p50 ms')):
    print(f'\n{name}\n\n| cell | ' + ' | '.join(r[0] for r in RUNS) + ' |\n| --- |' + ' ---: |' * len(RUNS))
    for c in CELLS:
        vals = [get(d, e, c) for _, d, e in RUNS]
        print(f'| {c.replace("_", " ")} | ' + ' | '.join(f'{v[key]:.1f}' if v else '-' for v in vals) + ' |')
