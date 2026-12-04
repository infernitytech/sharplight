import torch, json
from vllm import _custom_ops as ops
M=8192
res=[]
for (K,N,name) in [(4096,24576,'gate/up'),(12288,4096,'down'),(4096,6144,'qkv'),(4096,4096,'o')]:
    a=torch.randn(M,K,device='cuda',dtype=torch.bfloat16); b=torch.randn(N,K,device='cuda',dtype=torch.bfloat16)
    ga=torch.tensor([1.0],device='cuda'); aq,asf=ops.scaled_fp4_quant(a,ga); bq,bsf=ops.scaled_fp4_quant(b,ga)
    ops.cutlass_scaled_fp4_mm(aq,bq,asf,bsf,ga,torch.bfloat16); torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        ops.cutlass_scaled_fp4_mm(aq,bq,asf,bsf,ga,torch.bfloat16); torch.cuda.synchronize()
    p.export_chrome_trace(f"/tmp/sharplight/1553/py/t_{name.replace('/','')}.json")
    for ev in json.load(open(f"/tmp/sharplight/1553/py/t_{name.replace('/','')}.json"))["traceEvents"]:
        if ev.get("cat")=="kernel": print(name, ev["args"].get("grid"), ev["args"].get("block"), ev["args"].get("shared memory"), ev["args"].get("registers per thread"), ev["name"][:600])
