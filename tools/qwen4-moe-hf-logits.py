"""Runs tools/model-feed/quality/hf_logits.py on Qwen/Qwen4-35B-A3B (#1393, docs/benchmarks/1393.md) with the n-gram table read from the
memory-mapped shards (see tools/qwen4-moe-reference.py, which also writes the view folder):

  python -I tools/qwen4-moe-hf-logits.py tools/model-feed/quality/hf_logits.py <checkpoint> <view dir> <hf_logits args...>
"""
import importlib.util, json, os, struct, sys
import numpy as np, torch
hf_logits_path, src, view = sys.argv[1], sys.argv[2], sys.argv[3]
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
assert os.path.exists(os.path.join(view, "model.safetensors.index.json")), "make the view folder with hf_ref.py first"
shards = {}
for k, f in idx.items():
    if ".ngram_embedding.shard_" not in k:
        continue
    path = os.path.join(src, f)
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        meta = json.loads(fh.read(n))[k]
    shards[int(k.split(".shard_")[1].split(".")[0])] = np.memmap(path, dtype=np.uint16, mode="r", offset=8 + n + meta["data_offsets"][0], shape=tuple(meta["shape"]))
rows, dim = shards[0].shape

class MappedTable(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        res = np.empty((flat.size, dim), dtype=np.uint16)
        s, r = flat // rows, flat % rows
        for j in np.unique(s):
            m = s == j
            res[m] = shards[int(j)][r[m]]
        return torch.from_numpy(res).view(torch.bfloat16).reshape(*ids.shape, dim).to(self.weight.dtype)   # the model's dtype (float32 reference)

import transformers
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
orig = M.Qwen4MoeTextNGramEmbedding.__init__
def init(self, *a, **kw):
    orig(self, *a, **kw)
    self.ngram_embedding = MappedTable()
M.Qwen4MoeTextNGramEmbedding.__init__ = init
tok_orig = transformers.AutoTokenizer.from_pretrained
transformers.AutoTokenizer.from_pretrained = lambda path, **kw: tok_orig(src, subfolder="tokenizer-compat")
def load(path, dtype=None, device_map=None, **kw):
    # --device auto: hf_logits' device map (GPU, RAM, disk); otherwise everything on cuda:0
    return M.Qwen4MoeForConditionalGeneration.from_pretrained(view, dtype=dtype, device_map=device_map or {"": 0}, **kw)
transformers.AutoModelForCausalLM.from_pretrained = load
spec = importlib.util.spec_from_file_location("hf_logits", hf_logits_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sys.argv = [hf_logits_path, src] + sys.argv[4:]
sys.exit(mod.main())
