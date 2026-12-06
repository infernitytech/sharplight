"""Reference outputs of Caduceus DNA language models (the authors' remote code, float32, CPU) for CaduceusReferenceTests.

Usage: PYTHONPATH=<mamba_ssm-1.2.2 source folder> python make_caduceus_reference.py ~/models/hf/caduceus-ps_seqlen-131k_d_model-256_n_layer-16 [...]
Writes Fixtures/<folder name>.json next to this script.

Environment (#1830): torch (CPU), transformers 4.46, einops, triton (import only) and the mamba-ssm 1.2.2 sdist's Python sources on
PYTHONPATH (no CUDA build). The checkpoints' modeling_caduceus.py / modeling_rcps.py run unchanged; only the CUDA / Triton kernels they call
are replaced by mamba-ssm's own PyTorch references: selective_scan_fn -> selective_scan_ref, rms_norm_fn -> rms_norm_ref (the fused add +
RMSNorm), and causal_conv1d is absent, so Mamba takes its nn.Conv1d path.

Per model: the vocabulary, token ids and mean embeddings (last_hidden_state over the residue rows, the trailing [SEP] left out) of SEQUENCES,
the log-probabilities of every residue row of a sequence with [MASK] tokens and without, and masked / wild-type marginal variant scores.
"""
import json
import os
import sys
import types

import torch

# mamba-ssm imports its CUDA extension at module level; the reference scan below never calls it.
sys.modules.setdefault("selective_scan_cuda", types.ModuleType("selective_scan_cuda"))

import mamba_ssm.modules.mamba_simple as mamba_simple  # noqa: E402
from mamba_ssm.ops.selective_scan_interface import selective_scan_ref  # noqa: E402
import mamba_ssm.ops.triton.layernorm as triton_layernorm  # noqa: E402
from mamba_ssm.ops.triton.layernorm import rms_norm_ref, layer_norm_ref  # noqa: E402
from transformers import AutoModelForMaskedLM, AutoTokenizer  # noqa: E402

mamba_simple.selective_scan_fn = selective_scan_ref
mamba_simple.causal_conv1d_fn = None

SEQUENCES = [
    "ACGTACGTTAGCCGATAGGCTTACGATCGATCGGATCCTAGGCTAGCTAGGATCGATCGTAGCTAGCTAGGCTAATCG",
    "TTTTAAAACCCCGGGGNACGT",
    "GATTACAGATTACAGATTACACCGGTTAACCGGTTAAGCGCGCATATATCGCGATATCGCGCGTTTAAACCCGGGAAATTTCCCGGGAAATTTGGGCCCAAATTTGGCCAA",
]
MASKED = "ACGTACGTTAGCCGA[MASK]AGGCTTACGATCG[MASK]TCGGATCCTAGG"
UNMASKED = "ACGTACGTTAGCCGATAGGCTTACGATCGATCGGATCCTAGG"
VARIANTS = ["A1G", "T4C", "G11A", "T16A", "T8G:T9A", "A15T:T16C:A17G"]


def rms_norm_fn(x, weight, bias, residual=None, prenorm=False, residual_in_fp32=False, eps=1e-6):
    return rms_norm_ref(x, weight, bias, residual=residual, eps=eps, prenorm=prenorm, upcast=True)


def layer_norm_fn(x, weight, bias, residual=None, prenorm=False, residual_in_fp32=False, eps=1e-6):
    return layer_norm_ref(x, weight, bias, residual=residual, eps=eps, prenorm=prenorm, upcast=True)


# Before the remote code is imported: it binds the names at import (from mamba_ssm.ops.triton.layernorm import ...).
for module in (triton_layernorm, mamba_simple):
    module.rms_norm_fn = rms_norm_fn
    module.layer_norm_fn = layer_norm_fn


def encode(tokenizer, sequence):
    return tokenizer(sequence, add_special_tokens=True, return_tensors="pt")["input_ids"]


def log_probs(model, tokenizer, sequence):
    ids = encode(tokenizer, sequence)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0]
    return ids[0].tolist(), torch.log_softmax(logits.double(), dim=-1)


def variant_scores(model, tokenizer, sequence, masked):
    _, wild_type = log_probs(model, tokenizer, sequence)
    vocab = tokenizer.get_vocab()
    scores = []
    for variant in VARIANTS:
        total = 0.0
        for part in variant.split(":"):
            wt, pos, mt = part[0], int(part[1:-1]), part[-1]
            assert sequence[pos - 1] == wt
            if masked:
                _, lp = log_probs(model, tokenizer, sequence[: pos - 1] + "[MASK]" + sequence[pos:])
            else:
                lp = wild_type
            row = lp[pos - 1]  # no leading special token; [SEP] at the end
            total += float(row[vocab[mt]] - row[vocab[wt]])
        scores.append(total)
    return scores


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    torch.manual_seed(0)
    for folder in sys.argv[1:]:
        folder = os.path.expanduser(folder)
        tokenizer = AutoTokenizer.from_pretrained(folder, trust_remote_code=True)
        model = AutoModelForMaskedLM.from_pretrained(folder, trust_remote_code=True, torch_dtype=torch.float32).eval()
        vocab_size = model.config.vocab_size
        tokens, embeddings = [], []
        for sequence in SEQUENCES:
            ids = encode(tokenizer, sequence)
            with torch.no_grad():
                hidden = model.caduceus(input_ids=ids, return_dict=True).last_hidden_state[0]
            tokens.append(ids[0].tolist())
            embeddings.append(hidden[:-1].double().mean(0).tolist())
        masked_ids, masked_lp = log_probs(model, tokenizer, MASKED)
        unmasked_ids, unmasked_lp = log_probs(model, tokenizer, UNMASKED)
        names = tokenizer.get_vocab()
        by_id = {i: t for t, i in names.items()}
        reference = {
            "model": os.path.basename(folder.rstrip("/")),
            "special_tokens_before": 0,  # nothing in front of the residues, [SEP] after them
            "special_tokens_after": 1,
            "vocabulary": [by_id.get(i, f"<{i}>") for i in range(vocab_size)],
            "sequences": SEQUENCES,
            "tokens": tokens,
            "embeddings": embeddings,
            "masked": MASKED,
            "masked_tokens": masked_ids,
            "masked_log_probs": masked_lp[:-1].tolist(),
            "unmasked": UNMASKED,
            "unmasked_tokens": unmasked_ids,
            "unmasked_log_probs": unmasked_lp[:-1].tolist(),
            "variants": VARIANTS,
            "masked_marginal": variant_scores(model, tokenizer, UNMASKED, masked=True),
            "wild_type_marginal": variant_scores(model, tokenizer, UNMASKED, masked=False),
        }
        out = os.path.join(here, reference["model"] + ".json")
        with open(out, "w") as f:
            json.dump(reference, f, separators=(",", ":"))
        print(out, "vocab", vocab_size, "hidden", len(embeddings[0]))


if __name__ == "__main__":
    main()
