# Prints the CUDA kernel name of vLLM's cutlass_scaled_mm at [17408 -> 5120], 2,048 rows (torch profiler).
import torch, vllm._custom_ops as ops
from torch.profiler import profile, ProfilerActivity
T,K,N=2048,17408,5120
x=torch.randn(T,K,device="cuda",dtype=torch.bfloat16); w=(torch.randn(N,K,device="cuda")*0.02)
ws=(w.abs().amax(1,keepdim=True)/448); wq=(w/ws).to(torch.float8_e4m3fn); xq,xs=ops.scaled_fp8_quant(x,use_per_token_if_dynamic=True)
out=torch.empty(T,N,device="cuda",dtype=torch.bfloat16)
torch.ops._C.cutlass_scaled_mm(out,xq,wq.t(),xs,ws,None); torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as p:
    torch.ops._C.cutlass_scaled_mm(out,xq,wq.t(),xs,ws,None); torch.cuda.synchronize()
for e in p.events():
    if e.device_type.name=="CUDA": print(e.name[:2000])
