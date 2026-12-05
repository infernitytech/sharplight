import torch, sys, time, pynvml
from vllm import _custom_ops as ops
torch.manual_seed(0)
M=int(sys.argv[1]) if len(sys.argv)>1 else 8192; SUS=int(sys.argv[2]) if len(sys.argv)>2 else 200
pynvml.nvmlInit(); h=pynvml.nvmlDeviceGetHandleByIndex(0)
flush=torch.empty(256<<20,dtype=torch.uint8,device='cuda')
for (K,N,name) in [(4096,24576,'gate/up'),(12288,4096,'down'),(4096,6144,'qkv'),(4096,4096,'o')]:
    a=torch.randn(M,K,device='cuda',dtype=torch.bfloat16); b=torch.randn(N,K,device='cuda',dtype=torch.bfloat16)
    ga=torch.tensor([448*6/a.abs().max().float()],device='cuda'); gb=torch.tensor([448*6/b.abs().max().float()],device='cuda')
    aq,asf=ops.scaled_fp4_quant(a,ga); bq,bsf=ops.scaled_fp4_quant(b,gb); alpha=1/(ga*gb)
    f=lambda: ops.cutlass_scaled_fp4_mm(aq,bq,asf,bsf,alpha,torch.bfloat16)
    for _ in range(10): f()
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True); best=1e9
    for r in range(10):
        flush.zero_(); s.record(); f(); e.record(); torch.cuda.synchronize(); best=min(best,s.elapsed_time(e))
    time.sleep(15)
    e0=pynvml.nvmlDeviceGetTotalEnergyConsumption(h); s.record()
    n_it=int(SUS*1e6/ (best*1e3)) if SUS<100 else SUS
    for r in range(n_it): f()
    e.record(); clk=[]
    while not e.query():
        time.sleep(0.02); clk.append(pynvml.nvmlDeviceGetClockInfo(h,pynvml.NVML_CLOCK_SM))
    e.synchronize(); e1=pynvml.nvmlDeviceGetTotalEnergyConsumption(h); sus=s.elapsed_time(e)/n_it
    print(f"{name:8s} M={M}: best {best*1e3:.1f} us sustained {sus*1e3:.1f} us {(e1-e0)/n_it:.1f} mJ/launch n={n_it} {(e1-e0)/1000/(s.elapsed_time(e)/1000):.0f} W clk {sum(clk)/max(1,len(clk)):.0f} {2*M*N*K/sus/1e9:.0f} TFLOPS", flush=True)
    time.sleep(1)
