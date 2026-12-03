# Perplexity of vLLM on the token ids PplBench wrote (--ids), scored like `PplBench --score-from N` (#1329): sequences of --seq
# tokens, each a fresh prompt scored with prompt_logprobs, counting the predictions of positions N+1..seq-1 (llama-perplexity's
# second half for N = seq / 2). Prints one line per sequence in PplBench's format, so bench/s1329/paired.py pairs the two engines.
# usage: <venv with vLLM>/bin/python -I vllm_ppl.py <model> <ids file> [--seq 2048] [--score-from 1024] [--gpu-util 0.6] [--linear-backend cutlass]
import argparse
import math


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("ids")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--score-from", type=int, default=0)
    ap.add_argument("--gpu-util", type=float, default=0.6)
    ap.add_argument("--linear-backend", help="vLLM linear backend, e.g. cutlass (vLLM's prebuilt FP4 GEMM; FlashInfer's JIT needs nvcc)")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams, TokensPrompt

    ids = [int(x) for x in open(a.ids).read().split(",")]
    seqs = [ids[i * a.seq:(i + 1) * a.seq] for i in range(len(ids) // a.seq)]
    llm = LLM(a.model, max_model_len=a.seq + 16, gpu_memory_utilization=a.gpu_util, enable_prefix_caching=False, max_num_seqs=16,
              max_num_batched_tokens=a.seq, limit_mm_per_prompt={"image": 0, "video": 0},
              **({"linear_backend": a.linear_backend} if a.linear_backend else {}))
    outs = llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs], SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0),
                        use_tqdm=False)
    total, count = 0.0, 0
    for i, (s, o) in enumerate(zip(seqs, outs)):
        nll, n = 0.0, 0
        for p in range(max(1, a.score_from + 1), len(s)):
            nll -= o.prompt_logprobs[p][s[p]].logprob
            n += 1
        print(f"sequence {i}: {n} tokens, mean NLL {nll / n:.5f}, PPL {math.exp(nll / n):.4f}")
        total += nll
        count += n
    print(f"vLLM {len(seqs)} sequences of {a.seq} tokens: {count} predictions, mean NLL {total / count:.5f}, PPL {math.exp(total / count):.4f}")


if __name__ == "__main__":
    main()
