# #1452 serving matrix: many requests at once

Sharplight against vLLM (same safetensors file) and llama-server (same GGUF) with 1, 4, 16 and 64 concurrent streams, on the
checkpoints of the #1292 single-stream matrix (`bench/s1292/models.tsv`, `~/models/s1292`). Report: docs/benchmarks/1452.md.

| file | what |
| --- | --- |
| `cells.tsv` | one line per server run: label (`<model>-<row>.<config>`), engine, checkpoint, extra server arguments |
| `serve.sh` | one server, all phases of the protocol below; results `<label>.<phase>_c<N>.json` (bench/loadgen.py JSON) |
| `run.sh` | every cell through `serve.sh`, gated like `bench/s234_gate.sh` (§333): start when foreign SM ≤ 6 % over 10 s and the 1 min load average ≤ `MAX_LOAD` (16, as #1021 on this shared machine; the mean load over the run must stay ≤ 16 too); keep only when foreign SM ≤ 6 % over the engine's busy seconds, else `disturbed/try<N>/` and repeat |
| `gap.sh` | gap decomposition of one checkpoint: per-kernel profiles against vLLM (`bench/results/s1021/profile.sh`) and a traced Sharplight server (`SHARPLIGHT_SCHED_TRACE`, `SHARPLIGHT_STEP_PROFILE`) |
| `scrub.sh` | before committing results: `sanitize_results.py` and non-engine process names in the `pmon` / GPU-state files replaced by `other` |
| `report.py` | charts (SVG line charts per checkpoint: tok/s, TTFT p50, ITL p99 over streams; closed loop and Poisson), collapsed number tables, 8K cells, text check, gap list (`--gaps-json`) |

## Protocol

- Server sized for 64 streams: Sharplight `serve --slots 64 --ctx 9216 --temp 0` (defaults otherwise; the `-itl20` rows add
  `--max-itl-ms 20`), vLLM `serve --max-num-seqs 64 --max-model-len 9216 --no-enable-prefix-caching` (as #1021), llama-server b12948
  `--parallel 64 -c 64x9216 -fa on -ngl 99`. One GPU (RTX PRO 6000 Max-Q, 300 W), Vulkan pinned with `SHARPLIGHT_VK_DEVICES`.
- Requests: streaming `/v1/completions`, ~1K-token random-word prompts (1,000 words = 1,001 tokens on both models' tokenizers),
  unique per request (no prefix-cache help), 256 output tokens with `ignore_eos`, greedy.
  Each phase and concurrency has its own loadgen seed (closed `100 + N`, Poisson `200 + N`, 8K `3`), so no prompt repeats across
  phases or warm-ups. Before #1918 every closed phase used seed 1 and every Poisson phase seed 2: worker i resent the prompts worker
  i had sent at the lower concurrencies, so ~25 % of the 4-64-stream requests (Poisson ~25-37 %) could be answered from Sharplight's
  prefix cache (and llama-server's host prompt cache) while vLLM runs without one — results up to #1918 (#1452, #1685, #1763) carry that.
- **closed**: N streams send back to back (6 / 4 / 3 / 3 requests per stream at 1 / 4 / 16 / 64 on the 27B, x4 on E4B; `run.sh`
  keeps `-itl20` rows at x1 because the bound makes them slow — the E4B FP8 / NVFP4 `-itl20` rows were measured at x4 before that rule).
- llama-server specifics: the Vulkan build asserts ("tensor not allocated") with 64 x 9216 cache tokens on the RTX PRO 6000, so
  `llama-vulkan` runs `-c 294912 --kv-unified`; `llama-cuda-nocache` adds `--cache-ram 0` (the default 8 GiB host prompt cache thrashes
  on the hybrid 27B and halves throughput at 16-64 streams). Arguments per row: `cells.tsv`.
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
bench/s1452/gap.sh qwen27b-w4a16 ~/models/s1292/<dir>   # profiles + scheduler trace of one checkpoint
bench/s1452/scrub.sh bench/results/s1452/<host>
```

vLLM: `~/.venvs/vllm` (0.33 on fedora-blackwell); its FlashInfer JIT uses `~/.local/cuda-13.2` with gcc 15 (`serve.sh` sets it).
