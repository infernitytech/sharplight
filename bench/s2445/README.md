# #2445: the M6 GPU's performance state during decode (Mac mini M6)

Tools behind docs/benchmarks/2445.md. They answer "does a decode step run faster in a higher GPU performance state, and what makes
the governor choose a low one?" (no; the kind of load). They build on `bench/s2435` (`gpu_power.c`, `SHARPLIGHT_MTL_CB_LOG=1`).

| file | what |
| --- | --- |
| `steps.py` | decode steps of a `SHARPLIGHT_MTL_CB_LOG=1` log beside a `gpu_power --states` log: per power sample the states and the steps' GPU ms, host gap and GPU idle time; `--summary` one line per decode run |
| `kernels.py` | a per-launch decode profile against the bytes each launch streams (weights: rows x columns x bits, attention: cached K + V): ms per step and GB/s per launch class |
| `gov.swift` | synthetic memory-bound (`stream`, `streamW<k>`) and clock-bound (`alu`) kernels under decode-like, queued-ahead, gapped and burst submission patterns |
| `gov_join.py` | per phase of `gov`: watts and state residencies from the power log |
| `mlx_decode.py` | mlx-lm's decode at depth with its windows on the power log's clock: tok/s, watts, states |

```bash
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2445; mkdir -p $S; M=~/models/s2236/Qwen3-4B-4bit
clang -O2 -o $S/gpu_power bench/s2435/gpu_power.c -framework CoreFoundation -lIOReport
# decode steps and states (run GPU commands under tools/gpu_lock.py)
$S/gpu_power 100 --states > $S/pw.txt & PW=$!
SHARPLIGHT_MTL_CB_LOG=1 SHARPLIGHT_BENCH_PREFILL_REPEATS=0 SHARPLIGHT_BENCH_DECODE_RUNS=3 python3 tools/gpu_lock.py -- \
  sharplight $M --provider metal --bench 16384 --ctx 16512 --batch 2048 2> $S/cb.err; kill $PW
python3 bench/s2445/steps.py $S/cb.err $S/pw.txt [--summary]
# bytes and GB/s per launch class (the profile runs at P13)
OUT=$S bench/s2236/sharplight_profile.sh $M q4b 16384
python3 bench/s2445/kernels.py $S/prof_q4b_16384.txt --depth 16384 --kv-width 1024
# the governor against synthetic loads
swiftc -O bench/s2445/gov.swift -o $S/gov
$S/gpu_power 100 --states > $S/gov.pw & PW=$!
python3 tools/gpu_lock.py -- $S/gov 4 stream:sus stream:ahead alu:sus stream:burst40 streamW32:sus streamW64:sus > $S/gov.out; kill $PW
python3 bench/s2445/gov_join.py $S/gov.out $S/gov.pw
# mlx-lm
$S/gpu_power 100 --states > $S/mlx.pw & PW=$!
python3 tools/gpu_lock.py -- ~/.venvs/vllm-metal/bin/python -I bench/s2445/mlx_decode.py $M --tg 0,4096,16384 --power $S/mlx.pw; kill $PW
```

What to know:

- IOReport's state residencies update every 50-100 ms whatever interval `gpu_power` is given; a 10 ms interval gives uneven samples.
  Now and then a sample reports 0 W and the next one twice the power; the scripts leave out samples of 60 W and more.
- `gov`'s host waits spin. A host that sleeps 10+ ms between command buffers lets the GPU power down, and the next buffer starts
  ~100 ms late.
- A second process's GPU load does not lift the state for the first one's kernels; it shares the cores (docs/benchmarks/2445.md §3).
