import torch, sys, time
from vllm import _custom_ops as ops
torch.manual_seed(0)
M=2048; n_it=int(sys.argv[1])
for (K,N,name) in [(4096,24576,'gate/up'),(12288,4096,'down')]:
    a=torch.randn(M,K,device='cuda',dtype=torch.bfloat16); b=torch.randn(N,K,device='cuda',dtype=torch.bfloat16)
    ga=torch.tensor([448*6/a.abs().max().float()],device='cuda'); gb=torch.tensor([448*6/b.abs().max().float()],device='cuda')
    aq,asf=ops.scaled_fp4_quant(a,ga); bq,bsf=ops.scaled_fp4_quant(b,gb); alpha=1/(ga*gb)
    f=lambda: ops.cutlass_scaled_fp4_mm(aq,bq,asf,bsf,alpha,torch.bfloat16)
    for _ in range(20): f()
    torch.cuda.synchronize(); time.sleep(2)
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True); s.record()
    for _ in range(n_it): f()
    e.record(); torch.cuda.synchronize(); print(f"{name}: {n_it} launches sustained {s.elapsed_time(e)*1000/n_it:.1f} us", flush=True)
    time.sleep(3)
