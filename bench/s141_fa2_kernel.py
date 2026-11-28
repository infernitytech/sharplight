#!/usr/bin/env python3
"""vLLM's FlashAttention-2 kernel (vllm.vllm_flash_attn) on the Qwen3-8B prefill shapes of docs/benchmarks.md section 141: one 8,192-row
causal pass against four 2,048-row passes (32 query / 8 KV heads, head size 128, bf16); minimum of 20 launches, L2 flushed before each.
usage: $VLLM_VENV/bin/python bench/s141_fa2_kernel.py"""
import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func
HQ=32; HKV=8; D=128; dt=torch.bfloat16
def t(T,npast):
    S=npast+T
    q=torch.randn(T,HQ,D,device='cuda',dtype=dt)
    k=torch.randn(S,HKV,D,device='cuda',dtype=dt); v=torch.randn(S,HKV,D,device='cuda',dtype=dt)
    cq=torch.tensor([0,T],dtype=torch.int32,device='cuda'); ck=torch.tensor([0,S],dtype=torch.int32,device='cuda')
    f=lambda: flash_attn_varlen_func(q,k,v,max_seqlen_q=T,cu_seqlens_q=cq,max_seqlen_k=S,cu_seqlens_k=ck,causal=True,softmax_scale=D**-0.5)
    for _ in range(3): f()
    flush=torch.empty(128<<20,dtype=torch.uint8,device='cuda'); best=1e9
    for _ in range(20):
      flush.zero_(); e0=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
      e0.record(); f(); e1.record(); torch.cuda.synchronize(); best=min(best,e0.elapsed_time(e1))
    return best
a=t(8192,0); print("FA one pass 8192:", round(a,3))
s=[t(2048,n) for n in (0,2048,4096,6144)]; print("FA 4x2048:", [round(x,3) for x in s], round(sum(s),3))
