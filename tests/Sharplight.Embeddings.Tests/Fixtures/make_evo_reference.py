"""Reference outputs of the Evo 1 (StripedHyena) DNA language models (togethercomputer remote code, float32, CPU) for the Evo tests.

Usage:
  make_evo_reference.py --make-tiny <out_dir>        random tiny checkpoint (HF layout) + its fixture Fixtures/evo-<folder name>.json
  make_evo_reference.py <checkpoint_dir> [--out <json>]   fixture of a checkpoint (default Fixtures/evo-<folder name>.json next to this script)
  make_evo_reference.py --check-recurrence <tiny checkpoint_dir>   recurrent decode path vs stateless forward (prints the max abs diff)

Environment (#1849): python 3.12, torch (CPU wheel), numpy, safetensors, einops; no transformers, no flash-attn, no GPU.
  uv venv ~/scratch/1849/venv --python 3.12
  uv pip install --python ~/scratch/1849/venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu numpy safetensors einops
  ~/scratch/1849/venv/bin/python make_evo_reference.py ~/models/hf/evo-1-131k-base
EVO_CODE (default ~/models/hf/evo-1-131k-base: the 131k repo ships the remote code; the 8k repo has only config + weights) supplies the
StripedHyena code: model.py engine.py layers.py positional_embeddings.py utils.py cache.py are copied verbatim into a temporary package
`evo_remote` (tokenizer.py needs transformers and is unused here: a stub replaces it). evo_shim/flash_attn next to this script is a CPU
shim of flash_attn.modules.mha.MHA / flash_attn.layers.rotary.RotaryEmbedding (flash-attn 2.x semantics: Wqkv rows q | k | v, each
(heads, head_dim); GPT-NeoX rotate-half rotary over the full head_dim; causal SDPA, scale 1/sqrt(head_dim); rotary goes through
self._update_cos_sin_cache so LinearlyScaledRotaryEmbedding is honoured).

The 7B forward streams block by block (embed, then per block: build it alone, load only its tensors from the safetensors files,
run it over ALL sequences, free it; then final norm + tied unembed), everything in float32 (attn_block_dtype / mlp_dtype /
hyena_block_dtype forced to float32). The remote code's stateless path (inference_params=None) is used, i.e. the FFT long convolution
of engine.parallel_iir with h[t] = Re sum(residue * exp(log(pole) * t)) from compute_filter. The stored attention inv_freq buffer is
ignored (the real model holds it in bf16, which makes the remote code recompute it in float32 from rotary_emb_base).

Fixture: token ids (ByteTokenizer: max(32, min(ord(c), 512)), no BOS/EOS), per-token log-probabilities, first / last logits rows,
wild-type / variant sequence log-likelihoods and a 16-token greedy continuation (full stateless forward recomputed per step).
"""
import argparse
import atexit
import gc
import json
import os
import shutil
import sys
import tempfile
import types

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
EVO_CODE = os.path.expanduser(os.environ.get("EVO_CODE", "~/models/hf/evo-1-131k-base"))
_PKG = tempfile.mkdtemp(prefix="evo-remote-")
os.makedirs(os.path.join(_PKG, "evo_remote"))
open(os.path.join(_PKG, "evo_remote", "__init__.py"), "w").close()
for _name in ("model.py", "engine.py", "layers.py", "positional_embeddings.py", "utils.py", "cache.py"):
    shutil.copy(os.path.join(EVO_CODE, _name), os.path.join(_PKG, "evo_remote", _name))
atexit.register(shutil.rmtree, _PKG, True)
sys.path.insert(0, os.path.join(HERE, "evo_shim"))
sys.path.insert(0, _PKG)

# model.py does `from .tokenizer import ByteTokenizer` only to make HF bundle the tokenizer; avoid the transformers dependency.
_stub = types.ModuleType("evo_remote.tokenizer")
_stub.ByteTokenizer = object
sys.modules["evo_remote.tokenizer"] = _stub

from evo_remote.layers import RMSNorm, VocabParallelEmbedding  # noqa: E402
from evo_remote.model import AttentionBlock, ParallelGatedConvBlock, StripedHyena, get_block  # noqa: E402
from evo_remote.utils import dotdict  # noqa: E402

SEQUENCES = [
    "ACGTACGTTAGCCGATAGGCTTACGATCGATCGGATCCTAGGCTAGCTAGGATCGATCGTAGCTAGCTAGGCTAATCG",
    "TTTTAAAACCCCGGGGNACGT",
    "ATGAAAGCAATTTTCGTACTGAAAGGTTGGTGGCGCACTTCCTGAAACGGGCAGCTCCGGGCTGGCAAACGACGATACCGGCAACGGTGGAACAAATCGTCTGGTGATAA",
]
VARIANT_WT = SEQUENCES[0]
VARIANTS = ["A1G", "T4C", "G11A", "T16A", "T8G:T9A", "A15T:T16C:A17G"]
GEN_PROMPT = "ATGAAAGCAATTTTCGTACTGAAAGG"
GEN_STEPS = 16


def encode(text):
    return [max(32, min(ord(c), 512)) for c in text]


def r7(x):
    return float(f"{float(x):.7g}")


def apply_variant(wt, variant):
    chars = list(wt)
    for part in variant.split(":"):
        wl, pos, ml = part[0], int(part[1:-1]), part[-1]
        assert wt[pos - 1] == wl, f"{part}: wild type has {wt[pos - 1]} at {pos}"
        chars[pos - 1] = ml
    return "".join(chars)


def load_config(folder, f32=True):
    with open(os.path.join(folder, "config.json")) as f:
        cfg = dotdict(json.load(f))
    if f32:
        cfg["attn_block_dtype"] = torch.float32
        cfg["mlp_dtype"] = torch.float32
        cfg["hyena_block_dtype"] = torch.float32
    cfg["use_flash_attn"] = False
    return cfg


# ---------------------------------------------------------------- tensor access

class Checkpoint:
    """Name -> tensor access over model.safetensors or the shards of model.safetensors.index.json."""

    def __init__(self, folder):
        index = os.path.join(folder, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                self.name_to_file = {k: os.path.join(folder, v) for k, v in json.load(f)["weight_map"].items()}
        else:
            single = os.path.join(folder, "model.safetensors")
            with safe_open(single, "pt") as f:
                self.name_to_file = {k: single for k in f.keys()}
        self.handles = {}

    def has(self, name):
        return name in self.name_to_file

    def get(self, name):
        path = self.name_to_file[name]
        if path not in self.handles:
            self.handles[path] = safe_open(path, "pt")
        return self.handles[path].get_tensor(name).to(torch.float32)

    def prefix(self, prefix):
        n = len(prefix)
        return {k[n:]: self.get(k) for k in self.name_to_file if k.startswith(prefix)}


# ---------------------------------------------------------------- streaming forward

def streaming_logits(folder, cfg, ckpt, id_lists):
    """Stateless float32 forward of every id list (batch 1 each), one block resident at a time. Returns [L_i, vocab] logits per list."""
    emb = VocabParallelEmbedding(cfg)
    emb.weight.data = ckpt.get("backbone.embedding_layer.weight")
    hs = [emb.embed(torch.tensor([ids])) for ids in id_lists]
    with torch.no_grad():
        for i in range(cfg.num_layers):
            block = get_block(cfg, i)
            sd = ckpt.prefix(f"backbone.blocks.{i}.")
            sd = {k: v for k, v in sd.items() if not k.endswith("rotary_emb.inv_freq")}
            missing, unexpected = block.load_state_dict(sd, strict=False)
            assert not unexpected and all(m.endswith("rotary_emb.inv_freq") for m in missing), (missing, unexpected)
            block.eval()
            hs = [block(h, inference_params=None)[0] for h in hs]
            del block, sd
            gc.collect()
        norm = RMSNorm(cfg)
        norm.scale.data = ckpt.get("backbone.norm.scale")
        unembed = emb
        if not cfg.tie_embeddings:
            unembed = VocabParallelEmbedding(cfg)
            unembed.weight.data = ckpt.get("backbone.unembed.weight")
        return [unembed.unembed(norm(h))[0] for h in hs]


def make_fixture(folder, out_path):
    cfg = load_config(folder)
    ckpt = Checkpoint(folder)
    gen_state = {"ids": encode(GEN_PROMPT)}
    texts = list(SEQUENCES) + [apply_variant(VARIANT_WT, v) for v in VARIANTS]
    id_lists = [encode(t) for t in texts] + [gen_state["ids"]]
    logits = streaming_logits(folder, cfg, ckpt, id_lists)

    def token_log_probs(ids, lg):
        lp = F.log_softmax(lg.float(), dim=-1)
        return [lp[t - 1, ids[t]].item() for t in range(1, len(ids))]

    sequences = []
    for text, ids, lg in zip(texts[: len(SEQUENCES)], id_lists, logits):
        sequences.append({
            "text": text, "ids": ids,
            "token_log_probs": [r7(x) for x in token_log_probs(ids, lg)],
            "first_logits": [r7(x) for x in lg[0].tolist()],
            "last_logits": [r7(x) for x in lg[-1].tolist()],
        })
    wt_sum = sum(token_log_probs(id_lists[0], logits[0]))
    items = []
    for k, v in enumerate(VARIANTS):
        j = len(SEQUENCES) + k
        items.append({"variant": v, "sequence": texts[j], "sum_log_prob": r7(sum(token_log_probs(id_lists[j], logits[j])))})

    ids = list(gen_state["ids"])
    greedy, margins = [], []
    lg = logits[-1]
    for step in range(GEN_STEPS):
        if step > 0:
            lg = streaming_logits(folder, cfg, ckpt, [ids])[0]
        top = torch.topk(lg[-1], 2)
        greedy.append(int(top.indices[0]))
        margins.append(r7(top.values[0] - top.values[1]))
        ids.append(greedy[-1])
        print(f"  greedy step {step + 1}/{GEN_STEPS}: {greedy[-1]} (margin {margins[-1]:.4g})", flush=True)

    fixture = {
        "model": os.path.basename(os.path.normpath(folder)),
        "sequences": sequences,
        "variants": {"wild_type": VARIANT_WT, "items": items, "wild_type_sum_log_prob": r7(wt_sum)},
        "generation": {"prompt": GEN_PROMPT, "prompt_ids": encode(GEN_PROMPT), "greedy_ids": greedy, "greedy_margins": margins},
    }
    with open(out_path, "w") as f:
        json.dump(fixture, f, indent=1)
    print("wrote", out_path)


# ---------------------------------------------------------------- tiny checkpoint

def make_tiny(out_dir):
    out_dir = os.path.expanduser(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(EVO_CODE, "config.json")) as f:
        raw = json.load(f)
    raw.update({
        "_name_or_path": "tiny-random-evo", "hidden_size": 64, "num_filters": 64, "num_layers": 4,
        "attn_layer_idxs": [2], "hyena_layer_idxs": [0, 1, 3], "num_attention_heads": 4, "inner_mlp_size": 96,
        "state_size": 4, "max_seqlen": 2048, "rotary_emb_scaling_factor": 4, "use_interpolated_rotary_pos_emb": True,
        "use_flash_attn": False, "torch_dtype": "float32",
    })
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(raw, f, indent=2)
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy(os.path.join(EVO_CODE, name), os.path.join(out_dir, name))

    cfg = load_config(out_dir)
    torch.manual_seed(0)
    model = StripedHyena(cfg).float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name == "unembed.weight":
                continue  # tied
            leaf = name.rsplit(".", 1)[-1]
            if name.endswith("embedding_layer.weight"):
                p.normal_(0, 1.0)
            elif leaf == "scale":
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif leaf == "short_filter_weight":
                p.normal_(0, 0.4)
            elif leaf == "short_filter_bias":
                p.normal_(0, 0.05)
            elif leaf == "D":
                p.normal_(0, 0.5)
            elif leaf == "poles":
                mag = 0.5 + 0.47 * torch.rand(p.shape[:-1])
                ang = (torch.rand(p.shape[:-1]) * 2 - 1) * torch.pi
                p[..., 0] = mag * torch.cos(ang)
                p[..., 1] = mag * torch.sin(ang)
            elif leaf == "residues":
                p.normal_(0, 0.3)
            elif leaf == "weight":
                p.normal_(0, 0.2)
            elif leaf == "bias":
                p.normal_(0, 0.05)
            else:
                raise ValueError(name)
    tensors = {}
    for k, v in model.state_dict().items():
        if k == "unembed.weight":
            continue
        tensors["backbone." + k] = v.detach().clone().contiguous().float()
    save_file(tensors, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    print("wrote", out_dir)
    for k, v in tensors.items():
        if ".blocks." not in k or ".blocks.0." in k or ".blocks.2." in k:
            print(f"  {k} {list(v.shape)}")
    make_fixture(out_dir, os.path.join(HERE, f"evo-{os.path.basename(os.path.normpath(out_dir))}.json"))


# ---------------------------------------------------------------- recurrence check

def check_recurrence(folder):
    cfg = load_config(folder)
    model = StripedHyena(cfg).float()
    ckpt = Checkpoint(folder)
    sd = {k[len("backbone."):]: ckpt.get(k) for k in ckpt.name_to_file}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all(m.endswith("rotary_emb.inv_freq") or m == "unembed.weight" for m in missing), (missing, unexpected)
    model.eval()
    ids = torch.tensor([encode(SEQUENCES[0])[:48]])
    n_prefill = 20
    with torch.no_grad():
        full, _ = model(ids)
        params = model.initialize_inference_params()
        pre, _ = model(ids[:, :n_prefill], inference_params_dict=params)
        for p in params.values():
            p.seqlen_offset = n_prefill
        d_prefill = (pre - full[:, :n_prefill]).abs().max().item()
        d_steps = []
        for t in range(n_prefill, ids.shape[1]):
            lg, _ = model(ids[:, t : t + 1], inference_params_dict=params)
            d_steps.append((lg[:, -1] - full[:, t]).abs().max().item())
            for p in params.values():
                p.seqlen_offset += 1
    print(f"prefill (parallel path with state capture) max abs diff vs stateless: {d_prefill:.3e}")
    print(f"recurrent steps {n_prefill}..{ids.shape[1] - 1}: max abs logit diff vs stateless: {max(d_steps):.3e} "
          f"(logit scale: max |logit| {full.abs().max().item():.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--make-tiny", metavar="OUT_DIR")
    ap.add_argument("--out")
    ap.add_argument("--check-recurrence", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(min(16, os.cpu_count() or 1))
    if args.make_tiny:
        make_tiny(args.make_tiny)
        return
    if not args.checkpoint:
        ap.error("checkpoint folder required")
    folder = os.path.expanduser(args.checkpoint)
    if args.check_recurrence:
        check_recurrence(folder)
        return
    out = args.out or os.path.join(HERE, f"evo-{os.path.basename(os.path.normpath(folder))}.json")
    make_fixture(folder, out)


if __name__ == "__main__":
    main()
