# Benchmarks section 158.6 (#267): Q8_0 single rows on Vulkan, int-dot (default) against f32

- `run.sh`: the benchmark loop. `spec/{intdot,f32}_r{1,2,3}.txt`: SpecBench. `prof_ri4_q0.txt` int-dot, `prof_ri4_q1.txt` f32 (BatchBench).
- `tests/`: test logs (home directory shortened to `~`). `families_generation.txt` (with `SHARPLIGHT_TEST_CUDA=1`) holds the Llama-3.2-1B
  `CudaParityTests` failure (#414); `cuda_parity.txt` is the run before that model was downloaded; `vulkan_generation_large.txt` adds Raon-1-nano.
