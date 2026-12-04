# #912: table rows reclaimed between the read-ahead and the gathers (docs/benchmarks/912.md)

Qwen3.8-Flash-Next UD-IQ1_S, `--provider cuda --cpu-offload --gpu-mem 17.6 --experts-on-disk`, 16 tokens, `prompt.txt` (2517 tokens: s144's
prompt and its first half), page cache of the model dropped before every run, `systemd-run --user --scope -p MemoryMax=<cap> -p MemorySwapMax=0`.
fedora-ws (RTX 4090, Ryzen 9 7950X, 62 GB, NVMe, btrfs, Linux 7.1), shared with other agents.

- `run.sh <name> <cap> <cli dir> [args]`: one run (inner.sh inside the scope), with the optional `PRESSURE` (pressure.py) or `DROP` (drop.py).
- `ab.sh <prefix> <rounds> <cap> <pressure> <variable> <values...>`: interleaved runs, one line each: prompt, major faults, rows not in
  the page cache when a gather read them, rows queued again (the last two need the trace, `TRACE=1`, the default). `CLI=<cli dir>`.
- `stats.py <files>`: medians and outlier counts of `ab.sh` output.
- `series16.txt`, `series24.txt`: the before / after series, 20 + 20 runs per cap, trace off (`_0` = `SHARPLIGHT_TABLE_REQUEUE=0`, `_1` = this).
- `rq.txt`, `rr.txt`: 1.5 GiB for 1 s at the first table read-ahead (`PRESSURE=1.5@ra0:1`), requeue off / on with one round (an earlier state of
  the branch). `populate_pressure.txt`: the same pressure, `_pop0` = main, `_pop1` = a `MADV_POPULATE_READ` pass after the read-ahead
  (commit 05d8caa4, dropped).
- `drop.txt`: `DROP=<shard 3>` (the table's file dropped at the first read-ahead); see its header.
- `trace_*.txt`: the trace lines of single runs (rq2_0 / dr3_0: outliers without requeue; dk1_3 / dl6_3: drops caught by three rounds).
- `s16_20_0_outlier.samples` / `s16_20_1.samples`: the scope's memory.stat every 100 ms of the series' last 16 GB pair (an outlier before / after).
