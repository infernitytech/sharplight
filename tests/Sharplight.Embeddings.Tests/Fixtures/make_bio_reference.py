"""Reference outputs of ESM protein language models (transformers, float32, CPU) for BioSequenceReferenceTests.

Usage: python make_bio_reference.py ~/models/hf/esm2_t6_8M_UR50D [more model folders...]
Writes Fixtures/<folder name>.json next to this script.
Masked-LM checkpoints (ESM-2, ESM-1b, ESM-1v): token ids, mean embeddings over the residues (special tokens left out), the
log-probabilities of every residue row of a masked sequence (exercises ESM's token dropout scaling) and of an unmasked one,
masked-marginal / wild-type-marginal variant scores (ESM-1v's scoring), computed independently of Sharplight's client, and the
contact maps of EsmModel.predict_contacts (eager attention) for CONTACT_SEQUENCES when the checkpoint has a contact head (not ESM-1v).
ESM C (config model_type "esmc", biohub/ESMC-300M / -600M) runs through the esm package's own EsmcForMaskedLM (pip install esm; the
reference implementation, transformers has no ESM C) on the same inputs; it has no contact head.
ESM3-open (a folder holding data/weights/esm3_sm_open_v1.pth, biohub/esm3-sm-open-v1) runs through the esm package's ESM3 with the sequence track
only (the package's defaults for every other track, no coordinates), float32; its embeddings are the final-norm output, like ESM C's last_hidden_state.
Classifiers (EsmForSequenceClassification / EsmForTokenClassification fine-tunes): token ids and logits of SEQUENCES (per sequence /
per token, special tokens included) and the label names.
"""
import json
import os
import sys

import torch
from transformers import AutoTokenizer, EsmForMaskedLM, EsmForSequenceClassification, EsmForTokenClassification

SEQUENCES = [
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDW",
    "GSHMSLFDFFKNKGSAAATATDRGSHMSLFDFF",
    "MAEGEITTFTALTEKFNLPPGNYKKPKLLYCSNGGHFLRILPDGTVDGTRDRSDQHIQLQLSAESVGEVYIKSTETGQYLAMDTDGLLYGSQTPNEECLFLERLEENHYNTYISKKHAEKNWFVGLKKNGSCKRGPRTHYGQKAILFLPLPV",
]
MASKED = "MKTAYIAKQRQ<mask>SFVKSHFSRQLEE<mask>LGLIEVQAPILSRVGDGTQDNLSGAEK"
UNMASKED = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK"
VARIANTS = ["K2R", "T3A", "I12V", "R26E", "A4G:Y5F", "Q11L:S13T:F14W"]
CONTACT_SEQUENCES = [UNMASKED, SEQUENCES[2]]


def classifier_reference(folder, tokenizer, architecture):
    cls = EsmForSequenceClassification if architecture.endswith("ForSequenceClassification") else EsmForTokenClassification
    model = cls.from_pretrained(folder, torch_dtype=torch.float32).eval()
    tokens, logits = [], []
    for sequence in SEQUENCES:
        batch = tokenizer([sequence], return_tensors="pt")
        with torch.no_grad():
            out = model(**batch).logits[0]
        tokens.append(batch["input_ids"][0].tolist())
        logits.append(out.double().tolist())
    return {
        "architecture": architecture,
        "labels": [model.config.id2label[i] for i in range(model.config.num_labels)],
        "sequences": SEQUENCES,
        "tokens": tokens,
        "logits": logits,
    }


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


def trunk(model):
    """The encoder of a masked-LM model: EsmForMaskedLM.esm or the esm package's EsmcForMaskedLM.esmc."""
    if isinstance(model, Esm3SequenceTrack):
        return model
    return model.esmc if hasattr(model, "esmc") else model.esm


class Esm3SequenceTrack(torch.nn.Module):
    """esm.models.esm3.ESM3 behind the masked-LM interface used here: logits = sequence_logits, last_hidden_state = the final-norm output."""

    def __init__(self, checkpoint):
        super().__init__()
        from types import SimpleNamespace

        from esm.models.esm3 import ESM3
        from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

        tokenizers = SimpleNamespace(sequence=EsmSequenceTokenizer())
        self.model = ESM3(d_model=1536, n_heads=24, v_heads=256, n_layers=48, structure_encoder_fn=None, structure_decoder_fn=None,
                          function_decoder_fn=None, tokenizers=tokenizers)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model.float().eval()

    def forward(self, input_ids, attention_mask=None, **_):
        from types import SimpleNamespace

        captured = {}
        hook = self.model.transformer.register_forward_hook(lambda _m, _i, out: captured.update(hidden=out[0]))
        try:
            out = self.model(sequence_tokens=input_ids)
        finally:
            hook.remove()
        return SimpleNamespace(logits=out.sequence_logits, last_hidden_state=captured["hidden"])


def esm3_checkpoint(folder):
    path = os.path.join(folder, "data", "weights", "esm3_sm_open_v1.pth")
    return path if os.path.exists(path) else None


def load_tokenizer(folder):
    if esm3_checkpoint(folder):
        from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

        return EsmSequenceTokenizer()
    return AutoTokenizer.from_pretrained(folder)


def load_masked_lm(folder):
    """The masked-LM model and whether it has a contact head."""
    if checkpoint := esm3_checkpoint(folder):
        return Esm3SequenceTrack(checkpoint).eval(), False
    with open(os.path.join(folder, "config.json")) as f:
        model_type = json.load(f).get("model_type")
    if model_type == "esmc":
        from esm.models.esmc import EsmcForMaskedLM

        return EsmcForMaskedLM.from_pretrained(folder, device="cpu", dtype=torch.float32, attn_implementation="sdpa").eval(), False
    # Eager attention: predict_contacts needs the attention probabilities.
    model, info = EsmForMaskedLM.from_pretrained(folder, torch_dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    # ESM-1v checkpoints have no contact head (transformers would initialize it randomly).
    return model.eval(), not any("contact_head" in k for k in info["missing_keys"])


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    torch.manual_seed(0)
    for folder in sys.argv[1:]:
        folder = os.path.expanduser(folder)
        tokenizer = load_tokenizer(folder)
        with open(os.path.join(folder, "config.json")) as f:
            architecture = (json.load(f).get("architectures") or ["EsmForMaskedLM"])[0]
        if "Classification" in architecture:
            reference = {"model": os.path.basename(folder.rstrip("/")), **classifier_reference(folder, tokenizer, architecture)}
            write(here, reference)
            continue
        model, has_contacts = load_masked_lm(folder)
        tokens, embeddings = [], []
        for sequence in SEQUENCES:
            batch = tokenizer([sequence], return_tensors="pt")
            with torch.no_grad():
                hidden = trunk(model)(**batch).last_hidden_state[0]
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
        if has_contacts:
            reference["contact_sequences"] = CONTACT_SEQUENCES
            reference["contacts"] = [contacts(model, tokenizer, sequence) for sequence in CONTACT_SEQUENCES]
        write(here, reference)


def contacts(model, tokenizer, sequence):
    batch = tokenizer([sequence], return_tensors="pt")
    with torch.no_grad():
        return model.esm.predict_contacts(batch["input_ids"], batch["attention_mask"])[0].double().tolist()


def write(here, reference):
    out = os.path.join(here, reference["model"] + ".json")
    with open(out, "w") as f:
        json.dump(reference, f, separators=(",", ":"))
    print(out)


if __name__ == "__main__":
    main()
