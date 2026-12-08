# #2425: Metal deep-cache prompt attention — the register form of `fm`

Standalone kernels behind docs/benchmarks/2425.md (Apple M6). Results: `bench/results/2425/Mac-mini`.

| file | what |
| --- | --- |
| `fm_reg.swift` | `fm`'s register form (`sl_fmr_run`, taken from attention.slang's prelude at run time) as a kernel of its own: a causal 2,048-row pass over a cache, checked against f64, ps per query-key pair for 64- / 32-key tiles and 4 / 8 SIMD-groups |
| `mlx_kernel.swift` | MLX's attention kernel (`steel_attention_nax.h`) on the same shape, stock and with f16 probabilities at full precision |
| `mlx_flatten.py` | MLX's kernel headers as one MSL source for `mlx_kernel.swift` (from the `~/.venvs/vllm-metal` MLX; nothing of MLX is copied into this repository) |

```bash
swiftc -O bench/s2425/fm_reg.swift -o /tmp/fm_reg && python3 tools/gpu_lock.py -- /tmp/fm_reg 2048 4096 10240
python3 bench/s2425/mlx_flatten.py /tmp/mlxattn.metal && swiftc -O bench/s2425/mlx_kernel.swift -o /tmp/mlx_kernel
python3 tools/gpu_lock.py -- /tmp/mlx_kernel /tmp/mlxattn.metal 10240
```

The engine matrix is bench/s2236's (`MODELS="qwen17b qwen4b qwen8b" ROWS=mlx-4bit ENGINES="sharplight-metal mlx-metal" bench/s2236/run.sh`,
once more with `SHARPLIGHT_ATTN_FM_REG=0` for the form before), the attention's share `bench/s2236/sharplight_profile.sh`.
