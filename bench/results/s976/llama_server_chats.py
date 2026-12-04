#!/usr/bin/env python3
"""#976 (as §302 / §314): N concurrent /completion requests against a running llama-server
(-ngl 99 -fa on -np N -c 8192), ~253 prompt tokens each, 128 generated with ignore_eos, no prompt
cache; prints completion tok/s over the wall time of all N. usage: llama_server_chats.py [port] [n] [rounds]"""
import json, sys, threading, time, urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
url = f"http://127.0.0.1:{port}"

def post(path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

base = "The history of computing spans many centuries, from the abacus to the modern processor. "
def prompt(i):
    words = (f"Chat {i}: " + base * 40).split(" ")
    lo, hi = 10, len(words)
    while lo < hi:  # longest word prefix with <= 253 tokens
        mid = (lo + hi + 1) // 2
        if len(post("/tokenize", {"content": " ".join(words[:mid])})["tokens"]) <= 253: lo = mid
        else: hi = mid - 1
    return " ".join(words[:lo])

prompts = [prompt(i) for i in range(n)]
print("prompt tokens:", [len(post("/tokenize", {"content": p})["tokens"]) for p in prompts])
for r in range(rounds):
    res = [None] * n
    def run(i):
        res[i] = post("/completion", {"prompt": prompts[i], "n_predict": 128, "ignore_eos": True,
                                      "cache_prompt": False, "temperature": 0})
    ts = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    t0 = time.perf_counter()
    for t in ts: t.start()
    for t in ts: t.join()
    wall = time.perf_counter() - t0
    gen = sum(x["tokens_predicted"] for x in res)
    per = [x["timings"]["predicted_per_second"] for x in res]
    print(f"round {r + 1}: {n} chats, {gen} generated in {wall:.2f} s = {gen / wall:.1f} completion tok/s, "
          f"per slot {min(per):.1f}-{max(per):.1f} tok/s")
