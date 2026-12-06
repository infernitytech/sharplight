"""Reference outputs of ESM-2 protein language models (transformers, float32, CPU) for BioSequenceReferenceTests.

Usage: python make_bio_reference.py ~/models/hf/esm2_t6_8M_UR50D [more model folders...]
Writes Fixtures/<folder name>.json next to this script: token ids, mean embeddings over the residues (special tokens left out),
the log-probabilities of every residue row of a masked sequence (exercises ESM's token dropout scaling) and of an unmasked one,
and masked-marginal / wild-type-marginal variant scores (ESM-1v's scoring), computed independently of Sharplight's client.
"""
import json
import os
import sys

import torch
from transformers import AutoTokenizer, EsmForMaskedLM

SEQUENCES = [
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDW",
    "GSHMSLFDFFKNKGSAAATATDRGSHMSLFDFF",
    "MAEGEITTFTALTEKFNLPPGNYKKPKLLYCSNGGHFLRILPDGTVDGTRDRSDQHIQLQLSAESVGEVYIKSTETGQYLAMDTDGLLYGSQTPNEECLFLERLEENHYNTYISKKHAEKNWFVGLKKNGSCKRGPRTHYGQKAILFLPLPV",
]
MASKED = "MKTAYIAKQRQ<mask>SFVKSHFSRQLEE<mask>LGLIEVQAPILSRVGDGTQDNLSGAEK"
UNMASKED = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK"
VARIANTS = ["K2R", "T3A", "I12V", "R26E", "A4G:Y5F", "Q11L:S13T:F14W"]


def log_probs(model, tokenizer, sequence):
    batch = tokenizer([sequence], return_tensors="pt")
    with torch.no_grad():
        logits = model(**batch).logits[0]
    return batch["input_ids"][0].tolist(), torch.log_softmax(logits.double(), dim=-1)


def variant_scores(model, tokenizer, sequence, masked):
    ids, wild_type = log_probs(model, tokenizer, sequence)
    vocab = tokenizer.get_vocab()
    scores = []
    for variant in VARIANTS:
        total = 0.0
        for part in variant.split(":"):
            wt, pos, mt = part[0], int(part[1:-1]), part[-1]
            assert sequence[pos - 1] == wt
            if masked:
                tokens = list(sequence)
                tokens[pos - 1] = "<mask>"
                _, lp = log_probs(model, tokenizer, "".join(tokens))
            else:
                lp = wild_type
            row = lp[pos]  # row 0 is <cls>
            total += float(row[vocab[mt]] - row[vocab[wt]])
        scores.append(total)
    return scores


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    torch.manual_seed(0)
    for folder in sys.argv[1:]:
        folder = os.path.expanduser(folder)
        tokenizer = AutoTokenizer.from_pretrained(folder)
        model = EsmForMaskedLM.from_pretrained(folder, torch_dtype=torch.float32).eval()
        tokens, embeddings = [], []
        for sequence in SEQUENCES:
            batch = tokenizer([sequence], return_tensors="pt")
            with torch.no_grad():
                hidden = model.esm(**batch).last_hidden_state[0]
            tokens.append(batch["input_ids"][0].tolist())
            embeddings.append(hidden[1:-1].double().mean(0).tolist())
        masked_ids, masked_lp = log_probs(model, tokenizer, MASKED)
        unmasked_ids, unmasked_lp = log_probs(model, tokenizer, UNMASKED)
        reference = {
            "model": os.path.basename(folder.rstrip("/")),
            "vocabulary": [tokenizer.convert_ids_to_tokens(i) for i in range(len(tokenizer))],
            "sequences": SEQUENCES,
            "tokens": tokens,
            "embeddings": embeddings,
            "masked": MASKED,
            "masked_tokens": masked_ids,
            "masked_log_probs": masked_lp[1:-1].tolist(),
            "unmasked": UNMASKED,
            "unmasked_tokens": unmasked_ids,
            "unmasked_log_probs": unmasked_lp[1:-1].tolist(),
            "variants": VARIANTS,
            "masked_marginal": variant_scores(model, tokenizer, UNMASKED, masked=True),
            "wild_type_marginal": variant_scores(model, tokenizer, UNMASKED, masked=False),
        }
        out = os.path.join(here, reference["model"] + ".json")
        with open(out, "w") as f:
            json.dump(reference, f, separators=(",", ":"))
        print(out)


if __name__ == "__main__":
    main()
