import torch, sys
from vllm import _custom_ops as ops
torch.manual_seed(0)
M=int(sys.argv[1]) if len(sys.argv)>1 else 2048
flush=torch.empty(256<<20,dtype=torch.uint8,device='cuda')
for (K,N,name) in [(4096,24576,'gate/up'),(12288,4096,'down'),(4096,6144,'qkv'),(4096,4096,'o'),(4096,12288,'gate only')]:
    a=torch.randn(M,K,device='cuda',dtype=torch.bfloat16); b=torch.randn(N,K,device='cuda',dtype=torch.bfloat16)
    ga=torch.tensor([448*6/a.abs().max().float()],device='cuda'); gb=torch.tensor([448*6/b.abs().max().float()],device='cuda')
    aq,asf=ops.scaled_fp4_quant(a,ga); bq,bsf=ops.scaled_fp4_quant(b,gb)
    alpha=1/(ga*gb)
    f=lambda: ops.cutlass_scaled_fp4_mm(aq,bq,asf,bsf,alpha,torch.bfloat16)
    for _ in range(5): f()
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True); best=1e9; tot=0
    for r in range(30):
        flush.zero_(); s.record(); f(); e.record(); torch.cuda.synchronize(); t=s.elapsed_time(e); best=min(best,t)
    # sustained back-to-back
    s.record()
    for r in range(50): f()
    e.record(); torch.cuda.synchronize(); sus=s.elapsed_time(e)/50
    print(f"{name:9s} M={M} K={K} N={N}: best {best*1e3:.0f} us sustained {sus*1e3:.0f} us  {2*M*N*K/sus/1e9:.0f} TFLOPS")
