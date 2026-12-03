import torch, sys
from vllm import _custom_ops as ops
torch.manual_seed(0)
M=2048
for (K,N,name) in [(4096,12288,'gate only')]:
    a=torch.randn(M,K,device='cuda',dtype=torch.bfloat16); b=torch.randn(N,K,device='cuda',dtype=torch.bfloat16)
    ga=torch.tensor([448*6/a.abs().max().float()],device='cuda'); gb=torch.tensor([448*6/b.abs().max().float()],device='cuda')
    aq,asf=ops.scaled_fp4_quant(a,ga); bq,bsf=ops.scaled_fp4_quant(b,gb)
    for mode in ['gauss','randw','randboth']:
        if mode!='gauss':
            bq=torch.randint(0,256,bq.shape,dtype=torch.uint8,device='cuda').view(bq.dtype)
        if mode=='randboth':
            aq=torch.randint(0,256,aq.shape,dtype=torch.uint8,device='cuda').view(aq.dtype)
        alpha=1/(ga*gb)
        f=lambda: ops.cutlass_scaled_fp4_mm(aq,bq,asf,bsf,alpha,torch.bfloat16)
        for _ in range(5): f()
        s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
        s.record()
        for r in range(200): f()
        e.record(); torch.cuda.synchronize(); sus=s.elapsed_time(e)/200
        print(f"{name} {mode}: sustained {sus*1e3:.0f} us  {2*M*N*K/sus/1e9:.0f} TFLOPS")
