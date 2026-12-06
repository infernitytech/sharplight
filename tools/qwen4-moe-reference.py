"""transformers reference for Qwen/Qwen4-35B-A3B (#1393, docs/model-support/1393.md): greedy ids / text and per-step top-2 margins.

  python -I tools/qwen4-moe-reference.py ~/models/hf/Qwen4-35B-A3B <view dir> <out.json>   (transformers main, CUDA torch, ~75 GB GPU)

The 41 GB n-gram table is not loaded by transformers (it would concatenate it into one CPU tensor); a view folder without the
n-gram shards is loaded on the GPU, and the n-gram embedding gathers its rows from the memory-mapped shards instead."""
import json, os, struct, sys, glob
import numpy as np, torch
src, view, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(view, exist_ok=True)
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
wm = idx["weight_map"]
ng = {k: f for k, f in wm.items() if ".ngram_embedding.shard_" in k}

def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))

# view folder
from safetensors.torch import save_file
from safetensors import safe_open
for name in os.listdir(src):
    p = os.path.join(src, name)
    if name.startswith("model-") and name.endswith(".safetensors"):
        keys = [k for k, f in wm.items() if f == name]
        nk = [k for k in keys if k in ng]
        if not nk:
            if not os.path.exists(os.path.join(view, name)):
                os.symlink(p, os.path.join(view, name))
        elif len(nk) < len(keys) and not os.path.exists(os.path.join(view, name)):
            with safe_open(p, "pt") as f:
                save_file({k: f.get_tensor(k) for k in keys if k not in ng}, os.path.join(view, name), metadata={"format": "pt"})
    elif name != "model.safetensors.index.json" and not os.path.exists(os.path.join(view, name)):
        os.symlink(p, os.path.join(view, name))
json.dump({"metadata": idx.get("metadata", {}), "weight_map": {k: f for k, f in wm.items() if k not in ng}},
          open(os.path.join(view, "model.safetensors.index.json"), "w"))

# memory-mapped shards
shards = {}
for k, f in ng.items():
    i = int(k.split(".shard_")[1].split(".")[0])
    start, h = header(os.path.join(src, f))
    meta = h[k]
    assert meta["dtype"] == "BF16"
    a, b = meta["data_offsets"]
    mm = np.memmap(os.path.join(src, f), dtype=np.uint16, mode="r", offset=start + a, shape=tuple(meta["shape"]))
    shards[i] = mm
rows = shards[0].shape[0]
dim = shards[0].shape[1]
print("n-gram shards", len(shards), rows, dim, flush=True)

class MappedTable(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(0, device="cpu"), requires_grad=False)  # device marker only
    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        res = np.empty((flat.size, dim), dtype=np.uint16)
        s, r = flat // rows, flat % rows
        for j in np.unique(s):
            m = s == j
            res[m] = shards[int(j)][r[m]]
        t = torch.from_numpy(res).view(torch.bfloat16).reshape(*ids.shape, dim)
        return t

import transformers
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
orig = M.Qwen4MoeTextNGramEmbedding.__init__
def init(self, *a, **kw):
    orig(self, *a, **kw)
    self.ngram_embedding = MappedTable()
M.Qwen4MoeTextNGramEmbedding.__init__ = init
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(src, subfolder="tokenizer-compat")
model = M.Qwen4MoeForConditionalGeneration.from_pretrained(view, dtype=torch.bfloat16, device_map={"": 0})
model.eval()
print("loaded; gpu GB", torch.cuda.memory_allocated() / 1e9, flush=True)

prompts = {
    "france": ("The capital of France is", 40),
    "story": ("Once upon a time, in a small village by the sea, there lived", 40),
    "chat": (tok.apply_chat_template([{"role": "user", "content": "List the first ten prime numbers, separated by commas."}],
                                     tokenize=False, add_generation_prompt=True), 64),
}
res = {"transformers": transformers.__version__, "torch": torch.__version__}
for name, (text, n) in prompts.items():
    ids = tok(text, return_tensors="pt").input_ids.to(0)
    with torch.no_grad():
        g = model.generate(ids, max_new_tokens=n, do_sample=False, output_scores=True, return_dict_in_generate=True, eos_token_id=None)
    new = g.sequences[0, ids.shape[1]:].tolist()
    margins = []
    for sc in g.scores:
        lp = torch.log_softmax(sc[0].float(), -1)
        t2 = torch.topk(lp, 2)
        margins.append([t2.indices.tolist(), [round(x, 4) for x in t2.values.tolist()]])
    res[name] = {"prompt": text, "prompt_ids": ids[0].tolist(), "ids": new, "text": tok.decode(new), "top2": margins}
    print(name, repr(tok.decode(new)), flush=True)
    print(" ids", new, flush=True)
    print(" min margin", min((m[1][0] - m[1][1], i) for i, m in enumerate(margins)), flush=True)
json.dump(res, open(out, "w"), indent=1)
