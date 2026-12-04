# #1452 serving matrix: many requests at once

Sharplight against vLLM (same safetensors file) and llama-server (same GGUF) with 1, 4, 16 and 64 concurrent streams, on the
checkpoints of the #1292 single-stream matrix (`bench/s1292/models.tsv`, `~/models/s1292`). Report: docs/benchmarks/1452.md.

| file | what |
| --- | --- |
| `cells.tsv` | one line per server run: label (`<model>-<row>.<config>`), engine, checkpoint, extra server arguments |
| `serve.sh` | one server, all phases of the protocol below; results `<label>.<phase>_c<N>.json` (bench/loadgen.py JSON) |
| `run.sh` | every cell through `serve.sh`, gated like `bench/s234_gate.sh` (§333): start when foreign SM ≤ 6 % over 10 s and the 1 min load average ≤ `MAX_LOAD` (8); keep only when foreign SM ≤ 6 % over the engine's busy seconds, else `disturbed/try<N>/` and repeat |
| `report.py` | charts (SVG line charts per checkpoint: tok/s, TTFT p50, ITL p99 over streams; closed loop and Poisson), collapsed number tables, 8K cells, text check, gap list (`--gaps-json`) |

## Protocol

- Server sized for 64 streams: Sharplight `serve --slots 64 --ctx 9216 --temp 0` (defaults otherwise; the `-itl20` rows add
  `--max-itl-ms 20`), vLLM `serve --max-num-seqs 64 --max-model-len 9216 --no-enable-prefix-caching` (as #1021), llama-server b12948
  `--parallel 64 -c 64x9216 -fa on -ngl 99`. One GPU (RTX PRO 6000 Max-Q, 300 W), Vulkan pinned with `SHARPLIGHT_VK_DEVICES`.
- Requests: streaming `/v1/completions`, ~1K-token random-word prompts (1,000 words = 1,001 tokens on both models' tokenizers),
  unique per request (no prefix-cache help), 256 output tokens with `ignore_eos`, greedy.
- **closed**: N streams send back to back (6 / 4 / 3 / 3 requests per stream at 1 / 4 / 16 / 64 on the 27B, x4 on E4B).
- **poisson**: Poisson arrivals at 70 % of the requests / s the *same server* reached in its closed loop at that N, at most N in
  flight; TTFT counts from the arrival (queueing included; the tables also give the TTFT from the send). Arrival times are
  seeded, so every engine gets the same pattern scaled to its own rate.
- **long**: 16 streams, ~8K-token prompts, 2 requests per stream.
- **textcheck**: `bench/textcheck.py` waves of 16 and 64 natural prompts, batched greedy texts against single-request texts (#1021).

## Running

```bash
dotnet build samples/Sharplight.Cli -c Release
bench/s1452/run.sh                       # every cell (cells already done are skipped; SKIP_DONE=0 re-runs)
bench/s1452/run.sh 'qwen27b-fp8.*'       # a subset
python3 bench/s1452/report.py bench/results/s1452/<host> --md docs/benchmarks/<issue>.md --svg-dir docs/benchmarks/<issue> --gaps-json gaps.json
```

vLLM: `~/.venvs/vllm` (0.33 on fedora-blackwell); its FlashInfer JIT uses `~/.local/cuda-13.2` with gcc 15 (`serve.sh` sets it).
