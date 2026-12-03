`bench/s16_serve.sh sharplight q30nvfp4 <Qwen3-30B-A3B-NVFP4> "16" --provider cuda` (ROUNDS=3) on the #1107 tree. `old_path/`: the down
projection forced back onto the pre-#1107 path (a temporary switch, not committed). `new_path/`: as committed. See docs/benchmarks.md section 344.1; its conclusion is corrected by section 343 (#1159): this A/B is not valid.
