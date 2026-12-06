#!/usr/bin/env python3
"""#1943: vLLM's side of the engine-level closed loop that BatchBench --engine N runs on Sharplight: N chats submitted at once, prompts of
--depth tokens of random English words (loadgen.py's vocabulary, as BatchBench --text / --engine), --gen greedy tokens each (ignore_eos),
prefix caching off. Prints wall time and completion tokens per second of the best of --rounds (fresh prompts each round).
usage: python -I vllm_engine.py <model dir> [--chats 64] [--depth 1024] [--gen 256] [--rounds 3] [--gpu-util 0.9]"""
import argparse, ast, os, random, re, time


def words():
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "loadgen.py")).read()
    return ast.literal_eval(re.search(r"WORDS = (\(.*?\))\.split\(\)", src, re.S).group(1)).split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--chats", type=int, default=64)
    ap.add_argument("--depth", type=int, default=1024)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--gpu-util", type=float, default=0.9)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams, TokensPrompt
    llm = LLM(a.model, max_model_len=a.depth + a.gen + 64, gpu_memory_utilization=a.gpu_util, max_num_seqs=max(a.chats, 64), enable_prefix_caching=False)
    tok = llm.get_tokenizer()
    w = words()
    rng = random.Random(1)

    def prompt():
        ids = []
        while len(ids) < a.depth:
            ids += tok.encode(" ".join(rng.choice(w) for _ in range(64)) + " ", add_special_tokens=False)
        return TokensPrompt(prompt_token_ids=ids[:a.depth])

    params = SamplingParams(max_tokens=a.gen, ignore_eos=True, temperature=0)
    llm.generate([prompt() for _ in range(a.chats)], params, use_tqdm=False)  # warm-up
    best = None
    for _ in range(a.rounds):
        prompts = [prompt() for _ in range(a.chats)]
        t0 = time.perf_counter()
        llm.generate(prompts, params, use_tqdm=False)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    print(f"vllm engine: {a.chats} chats x {a.depth} + {a.gen} tokens: best wall {best:.2f} s, {a.chats * a.gen / best:.1f} completion tok/s")


if __name__ == "__main__":
    main()
