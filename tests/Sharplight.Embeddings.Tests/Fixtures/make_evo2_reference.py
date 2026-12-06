"""Reference outputs of the Evo 2 (StripedHyena 2) DNA language models (vortex, float32, CPU) for the Evo tests (#1850).

Usage:
  make_evo2_reference.py --make-tiny <out_dir>        random tiny checkpoint (vortex .pt + evo2 YAML) + its fixture Fixtures/evo-<folder name>.json
  make_evo2_reference.py <checkpoint_dir> [--config <evo2 yml>] [--out <json>]
                                                      fixture of a checkpoint (default Fixtures/evo-<folder name>.json next to this script)
  make_evo2_reference.py --check-recurrence <dir>     vortex's recurrent decode path vs its stateless forward (prints the max abs diff)

Environment (#1850): python 3.12, torch 2.x (CPU wheel), numpy, einops, pyyaml, rich, tqdm; no transformer-engine, no flash-attn, no triton,
no GPU.
  uv venv $SHARPLIGHT_SCRATCH/1850/venv --python 3.12
  uv pip install --python $SHARPLIGHT_SCRATCH/1850/venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python $SHARPLIGHT_SCRATCH/1850/venv/bin/python numpy einops pyyaml rich tqdm
  git clone https://github.com/Zymrael/vortex $SHARPLIGHT_SCRATCH/1850/src/vortex      (checked at commit VORTEX_COMMIT below)
  git clone https://github.com/ArcInstitute/evo2 $SHARPLIGHT_SCRATCH/1850/src/evo2     (configs/*.yml)
  VORTEX=$SHARPLIGHT_SCRATCH/1850/src/vortex EVO2_CONFIGS=$SHARPLIGHT_SCRATCH/1850/src/evo2/evo2/configs \
    $SHARPLIGHT_SCRATCH/1850/venv/bin/python make_evo2_reference.py ~/models/hf/evo2_1b_base

The checkpoints (arcinstitute/evo2_1b_base, evo2_7b, evo2_40b, ...) hold only a raw torch state dict; the architecture comes from the evo2
package's YAML (evo2/utils.py maps evo2_1b_base -> configs/evo2-1b-8k.yml, evo2_7b -> evo2-7b-1m.yml, evo2_40b -> evo2-40b-1m.yml, ...): the
script takes --config, else a *.yml beside the checkpoint, else the evo2 config named by that table under EVO2_CONFIGS.

Substitutions (vortex on a GPU vs this script):
- FP8 input projections (use_fp8_input_projections: the Hyena blocks' `projections` are Transformer Engine Linear layers run under
  te.fp8_autocast, E4M3 with delayed scaling) need TE + an FP8 GPU; the authors say the 1B and 40B need them. Here vortex's own non-TE
  fallback TELinear (a plain Linear over the same bf16 weight) runs in float32 instead: the reference is the model's exact arithmetic, not
  its FP8 rounding. The checkpoint's `projections._extra_state` (TE's pickled FP8 metadata, io.BytesIO) is dropped, as vortex does without TE.
- flash-attn / vortex.ops (triton and CUDA kernels): vortex.ops is replaced by an empty package plus a torch `apply_rotary` (GPT-NeoX
  rotate-half, flash-attn semantics), and MHA runs with use_flash_attn False (vortex's SelfAttention: causal softmax, scale 1/sqrt(head_dim)).
- torch.cuda.device(...) contexts are no-ops (CPU).
- Everything in float32 (attn_block_dtype / mlp_dtype / hyena_block_dtype / params_dtype); vortex keeps log_poles / residues in float32
  and the rest in bf16. The stored rotary inv_freq (bf16 in the checkpoints) is loaded as vortex loads it: into a float32 buffer, so the
  bf16-rounded frequencies are what the rotary uses (vortex recomputes them only for a non-float32 buffer).
The forward is vortex's stateless path (inference_params None): HCS / HCM blocks as parallel_fir (conv1d / FFT convolution), HCL as
parallel_iir (FFT with h[t] = sum residues * exp(log_poles * t)), streamed block by block (one block resident; the 7B and 40B do not fit
in float32 at once).

Fixture: the format of make_evo_reference.py (#1849): token ids (CharLevelTokenizer: UTF-8 bytes, no BOS/EOS), per-token log-probabilities,
first / last logits rows, wild-type / variant sequence log-likelihoods and a 16-token greedy continuation (full stateless forward per step).
"""
import argparse
import contextlib
import gc
import io
import json
import os
import sys
import types

import torch
import torch.nn.functional as F
import yaml

VORTEX_COMMIT = "vortex main, 2026-12-06 (github.com/Zymrael/vortex)"
HERE = os.path.dirname(os.path.abspath(__file__))
VORTEX = os.path.expanduser(os.environ.get("VORTEX", os.path.join(os.environ.get("SHARPLIGHT_SCRATCH", "/tmp/sharplight"), "1850/src/vortex")))
EVO2_CONFIGS = os.path.expanduser(os.environ.get("EVO2_CONFIGS", os.path.join(os.environ.get("SHARPLIGHT_SCRATCH", "/tmp/sharplight"),
                                                                               "1850/src/evo2/evo2/configs")))
# evo2/utils.py: checkpoint name -> config.
CONFIG_OF = {
    "evo2_40b": "evo2-40b-1m.yml", "evo2_7b": "evo2-7b-1m.yml", "evo2_20b": "evo2-20b-1m.yml", "evo2_40b_base": "evo2-40b-8k.yml",
    "evo2_7b_base": "evo2-7b-8k.yml", "evo2_1b_base": "evo2-1b-8k.yml", "evo2_7b_262k": "evo2-7b-262k.yml",
}


# ---------------------------------------------------------------- vortex without its GPU kernels

def _apply_rotary(x, cos, sin, seqlen_offsets=0, cu_seqlens=None, max_seqlen=None, interleaved=False, inplace=False, conjugate=False):
    """flash-attn's apply_rotary for x [B, L, H, D], cos / sin [L_ro, rot/2] (rotate-half unless interleaved)."""
    assert cu_seqlens is None and isinstance(seqlen_offsets, int)
    seqlen = x.shape[1]
    ro = cos.shape[1] * 2
    c = cos[seqlen_offsets: seqlen_offsets + seqlen].to(torch.float32)
    s = sin[seqlen_offsets: seqlen_offsets + seqlen].to(torch.float32)
    if conjugate:
        s = -s
    xr = x[..., :ro].to(torch.float32)
    if interleaved:
        x1, x2 = xr[..., 0::2], xr[..., 1::2]
    else:
        x1, x2 = xr[..., : ro // 2], xr[..., ro // 2:]
    c = c[None, :, None, :]
    s = s[None, :, None, :]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    rot = torch.stack((o1, o2), dim=-1).flatten(-2) if interleaved else torch.cat((o1, o2), dim=-1)
    out = x if inplace else x.clone()
    out[..., :ro] = rot.to(x.dtype)
    return out


def _install_stubs():
    sys.path.insert(0, VORTEX)
    ops = types.ModuleType("vortex.ops")
    ops.__path__ = []
    emb = types.ModuleType("vortex.ops.embedding")
    emb.__path__ = []
    rot = types.ModuleType("vortex.ops.embedding.rotary")
    rot.apply_rotary = _apply_rotary
    sys.modules.update({"vortex.ops": ops, "vortex.ops.embedding": emb, "vortex.ops.embedding.rotary": rot})

    class _NoDevice(contextlib.nullcontext):
        def __init__(self, *args, **kwargs):
            super().__init__()

    torch.cuda.device = _NoDevice


_install_stubs()
from vortex.model.layers import RMSNorm, VocabParallelEmbedding  # noqa: E402
from vortex.model.model import AttentionBlock, StripedHyena, get_block  # noqa: E402
from vortex.model.utils import dotdict  # noqa: E402

torch.serialization.add_safe_globals([io.BytesIO])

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
    return list(text.encode("utf-8"))


def r7(x):
    return float(f"{float(x):.7g}")


def apply_variant(wt, variant):
    chars = list(wt)
    for part in variant.split(":"):
        wl, pos, ml = part[0], int(part[1:-1]), part[-1]
        assert wt[pos - 1] == wl, f"{part}: wild type has {wt[pos - 1]} at {pos}"
        chars[pos - 1] = ml
    return "".join(chars)


def checkpoint_file(folder):
    files = sorted(f for f in os.listdir(folder) if f.endswith(".pt"))
    assert files, f"no .pt in {folder}"
    return files


def config_path(folder, explicit=None):
    if explicit:
        return explicit
    ymls = sorted(f for f in os.listdir(folder) if f.endswith((".yml", ".yaml")))
    if ymls:
        return os.path.join(folder, ymls[0])
    stem = checkpoint_file(folder)[0].split(".")[0]
    stem = stem.split("_part")[0]
    return os.path.join(EVO2_CONFIGS, CONFIG_OF[stem])


def load_config(path):
    with open(path) as f:
        cfg = dotdict(yaml.safe_load(f))
    cfg["attn_block_dtype"] = torch.float32
    cfg["mlp_dtype"] = torch.float32
    cfg["hyena_block_dtype"] = torch.float32
    cfg["params_dtype"] = torch.float32
    cfg["use_flash_attn"] = False
    cfg["use_flashfft"] = False
    cfg["use_fp8_input_projections"] = False   # TE FP8 -> float32 Linear (see the module doc)
    cfg["print_activations"] = False
    return cfg


class Checkpoint:
    """Name -> float32 tensor over the .pt state dict(s) (memory-mapped)."""

    def __init__(self, folder):
        self.tensors = {}
        for name in checkpoint_file(folder):
            sd = torch.load(os.path.join(folder, name), map_location="cpu", mmap=True, weights_only=True)
            self.tensors.update(sd)

    def get(self, name):
        return self.tensors[name].to(torch.float32)

    def prefix(self, prefix):
        n = len(prefix)
        return {k[n:]: v.to(torch.float32) for k, v in self.tensors.items() if k.startswith(prefix) and not k.endswith("_extra_state")}


def load_block(cfg, ckpt, i):
    """get_block + the block's tensors, with custom_load_state_dict's Wqkv column-split permutation (per head q | k | v -> q | k | v)."""
    block = get_block(cfg, i).float()
    sd = ckpt.prefix(f"blocks.{i}.")
    sd = {k: v for k, v in sd.items() if not k.startswith("mixer.")}   # a stray TE key of the attention blocks (mixer.dense._extra_state)
    if isinstance(block, AttentionBlock) and cfg.get("column_split", True):
        heads, hd = block.num_attention_heads, block.hidden_size_per_attention_head
        w = sd["inner_mha_cls.Wqkv.weight"]
        w = w.permute(1, 0).reshape(block.hidden_size, heads, 3, hd)
        wq, wk, wv = (t.reshape(block.hidden_size, -1) for t in w.unbind(dim=-2))
        sd["inner_mha_cls.Wqkv.weight"] = torch.cat([wq, wk, wv], dim=-1).permute(1, 0).contiguous()
        assert "inner_mha_cls.Wqkv.bias" not in sd
    missing, unexpected = block.load_state_dict(sd, strict=False)
    assert not unexpected and not missing, (missing, unexpected)
    if isinstance(block, AttentionBlock):
        assert block.inner_mha_cls.rotary_emb.inv_freq.dtype == torch.float32
    block.eval()
    return block


def streaming_logits(cfg, ckpt, id_lists):
    """Stateless float32 forward of every id list (batch 1 each), one block resident at a time. Returns [L_i, vocab] logits per list."""
    emb = VocabParallelEmbedding(cfg)
    emb.weight.data = ckpt.get("embedding_layer.weight")
    with torch.no_grad():
        hs = [emb(torch.tensor([ids])) for ids in id_lists]
        for i in range(cfg.num_layers):
            block = load_block(cfg, ckpt, i)
            hs = [block(h, inference_params=None)[0] for h in hs]
            del block
            gc.collect()
        norm = RMSNorm(cfg)
        norm.scale.data = ckpt.get("norm.scale")
        unembed = emb
        if not cfg.tie_embeddings:
            unembed = VocabParallelEmbedding(cfg)
            unembed.weight.data = ckpt.get("unembed.weight")
        return [unembed.unembed(norm(h))[0] for h in hs]


def make_fixture(folder, cfg, out_path):
    ckpt = Checkpoint(folder)
    texts = list(SEQUENCES) + [apply_variant(VARIANT_WT, v) for v in VARIANTS]
    id_lists = [encode(t) for t in texts] + [encode(GEN_PROMPT)]
    logits = streaming_logits(cfg, ckpt, id_lists)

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

    ids = encode(GEN_PROMPT)
    greedy, margins = [], []
    lg = logits[-1]
    for step in range(GEN_STEPS):
        if step > 0:
            lg = streaming_logits(cfg, ckpt, [ids])[0]
        top = torch.topk(lg[-1], 2)
        greedy.append(int(top.indices[0]))
        margins.append(r7(top.values[0] - top.values[1]))
        ids.append(greedy[-1])
        print(f"  greedy step {step + 1}/{GEN_STEPS}: {greedy[-1]} (margin {margins[-1]:.4g})", flush=True)

    fixture = {
        "model": os.path.basename(os.path.normpath(folder)),
        "reference": f"vortex StripedHyena 2, float32 CPU, FP8 projections as float32 ({VORTEX_COMMIT})",
        "sequences": sequences,
        "variants": {"wild_type": VARIANT_WT, "items": items, "wild_type_sum_log_prob": r7(wt_sum)},
        "generation": {"prompt": GEN_PROMPT, "prompt_ids": encode(GEN_PROMPT), "greedy_ids": greedy, "greedy_margins": margins},
    }
    with open(out_path, "w") as f:
        json.dump(fixture, f, indent=1)
    print("wrote", out_path)


# ---------------------------------------------------------------- tiny checkpoint

TINY_CONFIG = {
    "model_name": "tiny-random-evo2", "vocab_size": 512, "hidden_size": 64, "num_filters": 64,
    "attn_layer_idxs": [3], "hcl_layer_idxs": [2, 5], "hcm_layer_idxs": [1, 4], "hcs_layer_idxs": [0],
    "hcm_filter_length": 128, "hcl_filter_groups": 64, "hcm_filter_groups": 8, "hcs_filter_groups": 8, "hcs_filter_length": 7,
    "num_layers": 6, "short_filter_length": 3, "num_attention_heads": 4, "short_filter_bias": False,
    "mlp_init_method": "torch.nn.init.zeros_", "mlp_output_init_method": "torch.nn.init.zeros_", "eps": 1e-6, "state_size": 4,
    "rotary_emb_base": 10000, "rotary_emb_scaling_factor": 4, "use_interpolated_rotary_pos_emb": True,
    "make_vocab_size_divisible_by": 8, "inner_size_multiple_of": 16, "inner_mlp_size": 96, "log_intermediate_values": False,
    "proj_groups": 1, "hyena_filter_groups": 1, "column_split_hyena": False, "column_split": True, "interleave": True,
    "evo2_style_activations": True, "model_parallel_size": 1, "pipe_parallel_size": 1, "tie_embeddings": True, "mha_out_proj_bias": True,
    "hyena_out_proj_bias": True, "hyena_flip_x1x2": False, "qkv_proj_bias": False, "use_fp8_input_projections": False, "max_seqlen": 2048,
    "max_batch_size": 1, "final_norm": True, "use_flash_attn": False, "use_flash_rmsnorm": False, "use_flash_depthwise": False,
    "use_flashfft": False, "use_laughing_hyena": False, "inference_mode": True, "tokenizer_type": "CharLevelTokenizer", "prefill_style": "fft",
    "mlp_activation": "gelu", "print_activations": False,
}


def make_tiny(out_dir):
    out_dir = os.path.expanduser(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    yml = os.path.join(out_dir, "tiny-random-evo2.yml")
    with open(yml, "w") as f:
        yaml.safe_dump(TINY_CONFIG, f, sort_keys=False)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({"name": "tiny-random-evo2", "architecture": ["StripedHyena2"], "_name_or_path": "tiny-random-evo2.pt"}, f)
    cfg = load_config(yml)
    torch.manual_seed(0)
    model = StripedHyena(cfg).float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            if name.endswith("embedding_layer.weight"):
                p.normal_(0, 1.0)
            elif leaf == "scale":
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif leaf == "short_filter_weight":
                p.normal_(0, 0.4)
            elif leaf == "h":
                p.normal_(0, 0.4 if p.shape[-1] < 128 else 0.08)
            elif leaf == "D":
                p.normal_(0, 0.5)
            elif leaf == "log_poles":
                p.copy_(-(0.02 + 0.9 * torch.rand_like(p)))
            elif leaf == "residues":
                p.normal_(0, 0.3)
            elif leaf == "weight":
                p.normal_(0, 0.2)
            elif leaf == "bias":
                p.normal_(0, 0.05)
            else:
                raise ValueError(name)
    sd = {}
    for k, v in model.state_dict().items():
        if k == "unembed.weight" or k.endswith("_extra_state"):
            continue
        v = v.detach().clone().contiguous()
        if k.endswith("Wqkv.weight"):
            # Stored like the real checkpoints: per head q | k | v rows (vortex's column split undoes it on load).
            heads, hd, hidden = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads, cfg.hidden_size
            q, kk, vv = v.split(hidden, dim=0)
            v = torch.stack([q.reshape(heads, hd, hidden), kk.reshape(heads, hd, hidden), vv.reshape(heads, hd, hidden)], dim=1)
            v = v.reshape(3 * hidden, hidden).contiguous()
        # The real checkpoints: bf16 except log_poles / residues (float32); bf16 rounding keeps the reference's values exact.
        keep32 = k.endswith("log_poles") or k.endswith("residues")
        sd[k] = v.float() if keep32 else v.to(torch.bfloat16)
        if k.endswith("projections.weight"):
            sd[k.replace("projections.weight", "projections._extra_state")] = io.BytesIO(b"tiny: no fp8 metadata")
    torch.save(sd, os.path.join(out_dir, "tiny-random-evo2.pt"))
    print("wrote", out_dir)
    for k, v in sd.items():
        if not k.startswith("blocks.") or k.split(".")[1] in ("0", "1", "2", "3"):
            print(f"  {k} {list(v.shape) if hasattr(v, 'shape') else type(v).__name__} {getattr(v, 'dtype', '')}")
    make_fixture(out_dir, load_config(yml), os.path.join(HERE, f"evo-{os.path.basename(os.path.normpath(out_dir))}.json"))


# ---------------------------------------------------------------- recurrence check

def check_recurrence(folder, cfg):
    model = StripedHyena(cfg).float()
    ckpt = Checkpoint(folder)
    for i in range(cfg.num_layers):
        model.blocks[i] = load_block(cfg, ckpt, i)
    model.embedding_layer.weight.data = ckpt.get("embedding_layer.weight")
    model.norm.scale.data = ckpt.get("norm.scale")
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
            lg, _ = model(ids[:, t: t + 1], inference_params_dict=params)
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
    ap.add_argument("--config")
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
    cfg = load_config(config_path(folder, args.config))
    if args.check_recurrence:
        check_recurrence(folder, cfg)
        return
    out = args.out or os.path.join(HERE, f"evo-{os.path.basename(os.path.normpath(folder))}.json")
    make_fixture(folder, cfg, out)


if __name__ == "__main__":
    main()
