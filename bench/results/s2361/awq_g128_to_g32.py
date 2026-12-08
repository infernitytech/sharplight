# #2361: AutoAWQ group-128 checkpoint -> group 32 (scales / qzeros rows repeated 4x, same weights), as #2344 measured. ~/.venvs/vllm/bin/python -I awq_g128_to_g32.py <src> <dst>
import json, os, shutil, sys
from safetensors.torch import load_file, save_file
src, dst = sys.argv[1], sys.argv[2]
for f in os.listdir(src):
    p = os.path.join(src, f)
    if f.endswith(".safetensors"):
        t = load_file(p)
        for k in list(t):
            if k.endswith(".scales") or k.endswith(".qzeros"):
                t[k] = t[k].repeat_interleave(4, dim=0).contiguous()
        save_file(t, os.path.join(dst, f), metadata={"format": "pt"})
    elif f == "config.json":
        c = json.load(open(p)); c["quantization_config"]["group_size"] = 32; json.dump(c, open(os.path.join(dst, f), "w"), indent=1)
    else:
        shutil.copy(p, dst)
