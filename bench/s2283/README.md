# #2283: Metal weight uploads into resident buffers

`timeline.py` samples the machine's memory around one command (see its header). Results in `bench/results/s2283/Mac-mini`
(Mac mini M6, 16 GB, 2026-12-08, other agent slots running), written up in docs/macos.md "Resident before the upload (#2283)":

- `fix/`, `off/`, `fix2/`: `MODELS=qwen8b ROWS=q8_0 ENGINES=sharplight-metal PASSES=1 QUALITY=0 bench/s2236/run.sh`, in this order,
  `off` with `SHARPLIGHT_MTL_RESIDENT_UPLOAD=0` (mem.tsv: `bench/s2236/mem_guard.py`'s columns). The result files name `ea76d6881`,
  the commit the change was made on (uncommitted then).
- `q8b_{a,b}_{fix,off}.tsv`: timelines of `sharplight Qwen3-8B-Q8_0.gguf --provider metal --bench 512 --ctx 640 --batch 2048` with
  `SHARPLIGHT_MTL_PREFAULT_LOCK=0 SHARPLIGHT_MTL_NO_COPY=0`, alternating.
- `e4b_base.tsv` (before the change), `e4b_commit_only.tsv` (residency committed before the upload, not kept: unwired again after
  ~2.5 s), `e4b_fix.tsv`: the same command on gemma-4-E4B-it-Q8_0.gguf.
- `e4b_default_settings_mem.tsv`: mem_guard lines of that file with the default settings (prefault lock, wrapped mappings), with and
  without the change.
