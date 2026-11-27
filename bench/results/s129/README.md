# Benchmarks section 129 (#96): Q8_0 at 5-8 rows on the direct skinny GEMM

- `ident/`: greedy CLI output, 27B Q8_0 GGUF, `def_*` (main, int-dot cap 8), `cap4_*` (main with `SHARPLIGHT_MMVQ_MAX_ROWS=4`) and `new_*` (this branch),
  per provider, prompt and MTP k (0 / 3); `ident.sh` writes them, `cmp.py` compares them.
- `steps.txt`: BatchBench rounds (`ab.sh`), summarized by `summ.py`; `power.csv`: nvidia-smi during the runs.
- `spec/`: SpecBench per build (`spec_cap8_*` = `SHARPLIGHT_MMVQ_MAX_ROWS=8`, `spec_default_*` = this branch) and their `--dump` texts.
