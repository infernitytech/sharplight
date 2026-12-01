# #466: switch arms on one build, NVIDIA Vulkan. Run from the repository root; usage: ab.py <out.jsonl>; SHARPLIGHT_VK_DEVICES picks the GPU (default 0).
import json,subprocess,os,sys
D=os.path.abspath("bench/onnx/OnnxBench/bin/Release/net11.0/OnnxBench.dll")
R=os.path.expanduser("~/models/onnx/ref/")
ARMS={"default":{},"nowsum":{"SHARPLIGHT_NO_SOFTMAX_WSUM":"1"},"notiles":{"SHARPLIGHT_NO_BMM_LARGE_TILES":"1"},
"simt":{"SHARPLIGHT_BMM_SPLIT_F16":"0"},"simt-notiles":{"SHARPLIGHT_BMM_SPLIT_F16":"0","SHARPLIGHT_NO_BMM_LARGE_TILES":"1"},
"neither":{"SHARPLIGHT_NO_SOFTMAX_WSUM":"1","SHARPLIGHT_NO_BMM_LARGE_TILES":"1"}}
def run(m,b,f,arm,extra=[]):
    e={**os.environ,"SHARPLIGHT_VK_DEVICES":os.environ.get("SHARPLIGHT_VK_DEVICES","0"),"SHARPLIGHT_ONNX_MODELS":os.path.expanduser("~/models/onnx"),"ONNXBENCH_PROFILE_TOP":"200",**ARMS[arm]}
    p=subprocess.run(["dotnet",D,R+m,"vulkan","--batch",str(b),"--runs","30"]+(["--fast-precision"] if f else [])+extra,env=e,capture_output=True,text=True)
    l=[x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    return (json.loads(l[0][7:]) if l else None), p
CASES=[("zoo/raft-large.json",1,list(ARMS)),("segformer-b0.json",1,["default","nowsum","notiles"]),("segformer-b0.json",8,["default","nowsum","notiles"]),("vit-base-patch16-224.json",1,["default","nowsum","notiles"]),("vit-base-patch16-224.json",8,["default","nowsum","notiles"]),("survey/maskrcnn-12.json",1,["default","nowsum","notiles"])]
out=open(sys.argv[1],"w")
for m,b,arms in CASES:
  for f in (False,True):
    for arm in arms: run(m,b,f,arm)  # warm kernel cache
    for rnd in range(4):
      for arm in (arms if rnd%2==0 else arms[::-1]):
        r,p=run(m,b,f,arm)
        out.write(json.dumps(dict(round=rnd+1,arm=arm,precision="fast" if f else "strict",result=r))+"\n"); out.flush()
