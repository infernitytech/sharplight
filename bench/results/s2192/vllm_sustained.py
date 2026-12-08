# Sustained 64-sequence decode on vLLM: ms per step and NVML energy per step over a long decode (at the power cap), as BatchBench --reps 200.
import os, sys, time, random, pynvml
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
def main():
    m = sys.argv[1]; seqs = 64; depth = 256; n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    llm = LLM(m, max_model_len=1024, max_num_seqs=seqs, gpu_memory_utilization=0.85, enable_prefix_caching=False, disable_log_stats=True)
    random.seed(0)
    prompts = [TokensPrompt(prompt_token_ids=[random.randrange(1000, 100000) for _ in range(depth)]) for _ in range(seqs)]
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
    def run(k):
        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); t0 = time.perf_counter()
        llm.generate(prompts, SamplingParams(max_tokens=k, ignore_eos=True, temperature=0), use_tqdm=False)
        return time.perf_counter() - t0, (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - e0) / 1000
    run(8)
    for r in range(2):
        t1, j1 = run(16); t2, j2 = run(n + 16)
        print(f"round {r}: {n} steps: {(t2 - t1) / n * 1e3:.2f} ms per step, {(j2 - j1) / n:.2f} J per step, {(j2 - j1) / (t2 - t1):.0f} W", flush=True)

if __name__ == '__main__':
    main()
