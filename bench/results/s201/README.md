# §201 raw data (#265): arch cubins (NVRTC SASS, `cubin-arch`) against the driver's PTX JIT on a live RTX 4090

- `pc-code.log`, `pc-all.log`: `sharplight-convert precompile <pkg> --profile cuda:rtx-4090 --tier code` / `--profile cuda:rtx-4090`
  (tier `all`) of the same Qwen3-8B Q4_K_M package, run at the same time on the CPU.
- `run_ab.sh`: 4 rounds; per round and variant (`code` = code tier only, `all` = code + arch cubins) one `--bench 512`, one `--bench 2048`
  and one `-p Hello -n 1` process, each with an empty per-user artifact store (`SHARPLIGHT_COMPILATION_CACHE=<empty dir>`), the driver's
  JIT cache off (`CUDA_CACHE_DISABLE=1`), `SHARPLIGHT_LOAD_TIMING=1`, `--provider cuda --no-precompile`.
- `logs/<variant>-<512|2048|ttft>-<round>.log`: the output. `[load] kernels segment 0: ... N linked` = kernels the driver linked from PTX
  (0 = all from the arch cubins), "ms summed" = kernel load time summed over the loading threads, `Compiled 'decode' in` = the model's
  compile step, `wall` = the process.
