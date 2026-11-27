# Benchmarks section 131 (#153): row-invariant verification rows on Vulkan

- `prof_ri4.txt` (base, `main` f1149800, `SHARPLIGHT_ROW_INVARIANT=4`), `prof_ri0.txt` (base, not invariant), `prof_new_ri4.txt` (this branch):
  BatchBench 1-4-row steps of the 27B Q8_0 on Vulkan with a profile of the 4-row step.
- `sweep1.txt`, `sweep_2rows.txt`, `sweep_cuda.txt`: `SHARPLIGHT_MV_INVARIANT_ROWS=single,dual` sweeps (Vulkan 2 / 4 rows, CUDA).
- `spec/`: SpecBench `--drafts 0,1,3 --depths 47`, base and new, 3 interleaved rounds.
- `ident/`: greedy CLI output (`ident.sh`, copied from s129), k = 0 / 3, Vulkan and CUDA.
- Bisect (`git bisect run`, SpecBench k = 3 > 85 tok/s = good) over `main`'s first-parent history from eaf5d521: first bad commit ba211807
  (section 28). k = 3 tok/s per tested commit: 766da35e 42.2, 9ad354f6 94.5, 89823a1f 41.6, d903d155 94.1, 44622a2a 94.5, ba211807 41.5.
