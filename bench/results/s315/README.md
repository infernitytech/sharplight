# §315 (#583): gated next-layer expert prediction

- `run.sh <name> <cap> <cli dir> [args]`: drops the model's page cache, runs the CLI under a cgroup memory cap (`--gpu-mem 17.6`, experts on disk, prompt
  `~/scratch/i471/p.txt` = 2628 tokens, `NT` tokens), prints prompt / decode / the store's line / major faults.
- `series.sh <out>`: `ROUNDS` x `CAPS` x `VARIANTS` interleaved: `base` = main c8471b6e, `gate` = this branch, `nogate` = `SHARPLIGHT_EXPERT_PREDICT_GATE=0`,
  `nopred` = `SHARPLIGHT_EXPERT_PREDICT=0`. `slow.sh` = the same with `SHARPLIGHT_EXPERT_READER=io_uring SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=1500`.
- `fault.sh`: one run with the process's major faults and the scope's `memory.stat` sampled every 100 ms.
- s1: first gate (read threshold only). s2: alternating trials (16 + 16, no ABBA). s3: ABBA trials, quiet passes keep the run. s4: slow drive.
  s5: 32 + 32 trials, run 256. s6: final defaults (32 + 32, run 128, 2 % margin), 256 tokens.
- `alternate_16G.gates`: `G` lines of a 16 GB run that alternated ABBA for the whole decode (`_GATE_TRIAL=400`, `_GATE_READS=0`): rows, reads, predicted,
  reason, ms since the previous pass (the previous line's pass).
