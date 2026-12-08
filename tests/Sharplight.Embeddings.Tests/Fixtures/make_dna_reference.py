"""Reference outputs of DNA language models (transformers, float32, CPU) for BioSequenceReferenceTests.

Usage: python -I make_dna_reference.py ~/models/hf/nucleotide-transformer-v2-50m-multi-species ~/models/hf/DNABERT-2-117M ~/models/hf/DNA_bert_6
Writes Fixtures/<folder name>.json next to this script in the format of make_bio_reference.py (masked-LM rows as their 32 most likely entries, no variant scores: the tokens of these
models are k-mers or BPE pieces, not single nucleotides). The models are the checkpoints' own remote code (modeling_esm.py of the
Nucleotide Transformer v2, bert_layers.py of DNABERT-2); DNABERT is transformers' BertForMaskedLM and the Nucleotide Transformer v1
(plain esm checkpoints without auto_map, #1856) transformers' EsmForMaskedLM. Their remote code predates transformers 5,
so the classes are built directly (no from_pretrained) with a few shims for helpers transformers 5 removed, and DNABERT-2's Triton
attention is switched off (its PyTorch path is the reference). DNABERT (6-mer) reads overlapping k-mers separated by spaces; the raw
sequences are written that way here, as Sharplight's client does.
"""
import inspect
import json
import os
import random
import sys

import torch
import transformers.pytorch_utils as pytorch_utils

if not hasattr(pytorch_utils, "find_pruneable_heads_and_indices"):
    pytorch_utils.find_pruneable_heads_and_indices = lambda *args, **kwargs: None

from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer, BertForMaskedLM, EsmForMaskedLM
from transformers.dynamic_module_utils import get_class_from_dynamic_module

TOP = 32
random.seed(1829)
SEQUENCES = [
    "".join(random.choice("ACGT") for _ in range(n)) for n in (60, 151, 298)
] + ["ACGTACGTTAGCNACGGATTACAGGTTACNNACGTAGGCATTAGC"]


def kmers(sequence, k):
    return " ".join(sequence[i:i + k] for i in range(len(sequence) - k + 1))


def extended_mask(self, mask, shape, *args, **kwargs):
    return (1.0 - mask[:, None, None, :].float()) * torch.finfo(torch.float32).min


def head_mask(self, mask, layers, *args, **kwargs):
    return [None] * layers


def load_remote(folder):
    config = AutoConfig.from_pretrained(folder, trust_remote_code=True)
    for name, value in (("is_decoder", False), ("add_cross_attention", False), ("pad_token_id", 0), ("chunk_size_feed_forward", 0),
                        ("output_attentions", False), ("output_hidden_states", False), ("pruned_heads", {})):
        try:
            getattr(config, name)
        except AttributeError:
            setattr(config, name, value)
    cls = get_class_from_dynamic_module(config.auto_map["AutoModelForMaskedLM"], folder)
    module = sys.modules[cls.__module__]
    if hasattr(module, "flash_attn_qkvpacked_func"):
        module.flash_attn_qkvpacked_func = None  # DNABERT-2: the PyTorch attention path
    cls.post_init = lambda self: None
    cls.init_weights = lambda self: None
    for _, member in inspect.getmembers(module, inspect.isclass):
        if issubclass(member, torch.nn.Module):
            if not hasattr(member, "get_extended_attention_mask"):
                member.get_extended_attention_mask = extended_mask
            if not hasattr(member, "get_head_mask"):
                member.get_head_mask = head_mask
    model = cls(config).eval()
    path = os.path.join(folder, "model.safetensors")
    state = load_file(path) if os.path.exists(path) else torch.load(os.path.join(folder, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if "position_ids" not in m and "inv_freq" not in m]
    assert not missing, missing
    return model


def top(log_probs, count=TOP):
    """Per row the count most likely vocabulary entries as [id, log-probability] (the vocabularies have 4,096+ entries)."""
    rows = []
    for row in log_probs:
        values, ids = torch.topk(row, count)
        rows.append([[int(i), round(float(v), 6)] for v, i in zip(values, ids)])
    return rows


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    torch.manual_seed(0)
    for folder in sys.argv[1:]:
        folder = os.path.expanduser(folder).rstrip("/")
        name = os.path.basename(folder)
        config = json.load(open(os.path.join(folder, "config.json")))
        kmer = 6 if name.startswith("DNA_bert_") else 0
        tokenizer = AutoTokenizer.from_pretrained(folder, trust_remote_code=True)
        if "auto_map" in config and not kmer:
            model = load_remote(folder)
        elif config.get("model_type") == "esm":
            model = EsmForMaskedLM.from_pretrained(folder, dtype=torch.float32).eval()  # Nucleotide Transformer v1: plain HF esm
        else:
            model = BertForMaskedLM.from_pretrained(folder).eval()
        mask = tokenizer.mask_token

        def text(sequence):
            return kmers(sequence, kmer) if kmer else sequence

        def run(sequence):
            batch = tokenizer([sequence], return_tensors="pt")
            with torch.no_grad():
                out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                base = model.bert if hasattr(model, "bert") else model.esm
                hidden = base(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])[0][0]
            logits = out.logits[0] if hasattr(out, "logits") else out[0][0]
            return batch["input_ids"][0].tolist(), torch.log_softmax(logits.double(), dim=-1), hidden

        def body(ids):
            # The residue tokens: everything after the classifier token and before the end token (when the tokenizer adds one).
            end = len(ids) - 1 if ids[-1] == tokenizer.sep_token_id or (tokenizer.eos_token_id is not None and ids[-1] == tokenizer.eos_token_id) else len(ids)
            return 1, end

        tokens, embeddings = [], []
        for sequence in SEQUENCES:
            ids, _, hidden = run(text(sequence))
            first, end = body(ids)
            tokens.append(ids)
            embeddings.append([round(v, 7) for v in hidden[first:end].double().mean(0).tolist()])

        unmasked = SEQUENCES[1][:72]
        if kmer:
            words = kmers(unmasked, kmer).split(" ")
            words[20:20 + kmer] = [mask] * kmer  # DNABERT masks k consecutive k-mers (one nucleotide's every k-mer)
            masked = " ".join(words)
            unmasked = kmers(unmasked, kmer)
        else:
            masked = unmasked[:24] + mask + unmasked[30:54] + mask + unmasked[60:]
        masked_ids, masked_lp, _ = run(masked)
        unmasked_ids, unmasked_lp, _ = run(unmasked)
        mf, me = body(masked_ids)
        uf, ue = body(unmasked_ids)
        reference = {
            "model": name,
            "vocabulary": [tokenizer.convert_ids_to_tokens(i) for i in range(model.config.vocab_size)],
            "kmer": kmer,
            "sequences": SEQUENCES,
            "tokens": tokens,
            "embeddings": embeddings,
            "masked": masked,
            "masked_tokens": masked_ids,
            "masked_top_log_probs": top(masked_lp[mf:me]),
            "unmasked": unmasked,
            "unmasked_tokens": unmasked_ids,
            "unmasked_top_log_probs": top(unmasked_lp[uf:ue]),
        }
        out = os.path.join(here, name + ".json")
        with open(out, "w") as f:
            json.dump(reference, f, separators=(",", ":"))
        print(out, [len(t) for t in tokens], len(masked_ids), len(unmasked_ids))


if __name__ == "__main__":
    main()
