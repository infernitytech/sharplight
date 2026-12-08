# Sustained prefill on vLLM (serving defaults): 1,024-token prompts, one output token each; µs per prompt row and J per row over the run.
import sys, time, random, pynvml
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
def main():
    m = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 192; L = 1024
    llm = LLM(m, max_model_len=2048, max_num_seqs=64, gpu_memory_utilization=0.85, enable_prefix_caching=False, disable_log_stats=True)
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
    for r in range(3):
        random.seed(r)
        prompts = [TokensPrompt(prompt_token_ids=[random.randrange(1000, 100000) for _ in range(L)]) for _ in range(n)]
        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); t0 = time.perf_counter()
        llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0), use_tqdm=False)
        t = time.perf_counter() - t0; j = (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - e0) / 1000
        print(f"round {r}: {n} x {L}: {t / (n * L) * 1e6:.1f} us per row, {j / (n * L) * 1e3:.2f} mJ per row, {j / t:.0f} W", flush=True)
if __name__ == "__main__":
    main()
