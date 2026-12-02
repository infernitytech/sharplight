"""DeBERTa-v2 / v3 references for Sharplight.Embeddings.Tests (DebertaTests, issue #196).

Run with a Python environment that has torch, transformers (>= 5) and sentencepiece:
    python make_deberta_reference.py [MODELS_DIR] [OUT_DIR]
MODELS_DIR defaults to ~/models/hf, OUT_DIR to the directory of this script.

* Writes the tiny random checkpoints MODELS_DIR/tiny-random-deberta-v2-{v3,v2,c2p} (variants: log position buckets with
  share_att_key and a sequence classifier; exact distances clamped at max_relative_positions with separate pos_key_proj /
  pos_query_proj, position_biased_input, token types, embed_proj and a token classifier; the c2p term alone; the convolution layer of
  xlarge / xxlarge with kernels 3 and 5, #276), with the tokenizer of MODELS_DIR/DeBERTa-v3-base-mnli-fever-anli (the conv ones: its
  spm.model with split_by_punct, as spm.model only or as the tokenizer.json transformers builds), unless they exist.
* For every model folder present (the tiny ones, deberta-v3-base, deberta-v3-xsmall, DeBERTa-v3-base-mnli-fever-anli,
  EdgeCoder-31M, deberta-v2-xlarge) writes deberta-<name>.json: the texts, the token ids of the Hugging Face tokenizer, and float32 CPU outputs —
  the last hidden states or token classifier logits of six sampled rows per text ("rows"), or the sequence classifier logits of
  (premise, hypothesis) pairs.
"""
import json
import os
import shutil
import sys

import torch
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer
from transformers import DebertaV2Config, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model

MODELS = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/models/hf")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)

LONG = " ".join(["DeBERTa improves BERT and RoBERTa with disentangled attention, where each word is represented by a content"
                 " and a relative position vector, and an enhanced mask decoder."] * 12)
TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "What is the capital of France?",
    "Ünïcödé façade café — naïve résumé; 東京は日本の首都です。",
    "a",
    "Numbers 12345 and symbols #@$%^&* should tokenize consistently, e.g. U.S.A. vs USA.",
    "  Leading spaces,\ttabs\nand  double  spaces.  ",
    LONG,
]
PAIRS = [
    ("A man is playing a guitar on stage.", "A person is performing music."),
    ("A man is playing a guitar on stage.", "Nobody is playing any instrument."),
    ("The cat sat on the mat.", "The weather in Paris is sunny today."),
    ("Angela Merkel is a politician in Germany and leader of the CDU", "This example is about politics."),
    (LONG, "The text describes a neural network architecture."),
]

TINY = {
    # DeBERTa-v3 layout: log buckets (32 -> exact up to 16), shared projections, normed relative embeddings, NLI head.
    "tiny-random-deberta-v2-v3": dict(cls=DebertaV2ForSequenceClassification, num_labels=3, relative_attention=True, position_buckets=32,
                                      max_relative_positions=64, share_att_key=True, pos_att_type="p2c|c2p", norm_rel_ebd="layer_norm",
                                      position_biased_input=False, type_vocab_size=0, pooler_hidden_act="gelu"),
    # DeBERTa-v2 style: exact distances clamped at 24, separate position projections, absolute positions too, token types, embed_proj.
    "tiny-random-deberta-v2-v2": dict(cls=DebertaV2ForTokenClassification, num_labels=5, relative_attention=True, position_buckets=-1,
                                      max_relative_positions=24, share_att_key=False, pos_att_type=["c2p", "p2c"], norm_rel_ebd="none",
                                      position_biased_input=True, type_vocab_size=2, embedding_size=24),
    # DeBERTa-v2 xlarge's convolution layer after layer 0 (kernel 3, gelu); spm-only tokenizer with split_by_punct (#276).
    "tiny-random-deberta-v2-conv": dict(cls=DebertaV2Model, relative_attention=True, position_buckets=32, max_relative_positions=64,
                                        share_att_key=True, pos_att_type="p2c|c2p", norm_rel_ebd="layer_norm", position_biased_input=False,
                                        type_vocab_size=0, conv_kernel_size=3, conv_act="gelu", tokenizer="punct-spm"),
    # Kernel 5 with the default tanh and a token classifier; tokenizer.json of a split_by_punct tokenizer without the prefix space
    # (Punctuation + Metaspace prepend_scheme "first").
    "tiny-random-deberta-v2-conv5": dict(cls=DebertaV2ForTokenClassification, num_labels=3, relative_attention=True, position_buckets=-1,
                                         max_relative_positions=24, share_att_key=False, pos_att_type=["c2p", "p2c"], norm_rel_ebd="none",
                                         position_biased_input=True, type_vocab_size=0, conv_kernel_size=5, tokenizer="punct-json-first"),
    # The c2p term alone (scale factor 2).
    "tiny-random-deberta-v2-c2p": dict(cls=DebertaV2Model, relative_attention=True, position_buckets=16, max_relative_positions=128,
                                       share_att_key=True, pos_att_type="c2p", norm_rel_ebd="layer_norm", position_biased_input=False,
                                       type_vocab_size=0),
}


def make_tiny(name, spec):
    path = os.path.join(MODELS, name)
    if os.path.isdir(path):
        return
    source = os.path.join(MODELS, "DeBERTa-v3-base-mnli-fever-anli")
    if not os.path.isdir(source):
        print("skip", name, "(no tokenizer source)")
        return
    spec = dict(spec)
    cls = spec.pop("cls")
    tokenizer = spec.pop("tokenizer", None)
    torch.manual_seed(196)
    config = DebertaV2Config(vocab_size=128100, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
                             max_position_embeddings=512, layer_norm_eps=1e-7, pad_token_id=0, pooler_hidden_size=32, **spec)
    model = cls(config).eval()
    for p in model.parameters():
        p.data.normal_(0, 0.2)   # larger than the init std so the relative terms matter
    model.save_pretrained(path)
    if tokenizer is None:
        for f in ["spm.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"]:
            if os.path.exists(os.path.join(source, f)):
                shutil.copy(os.path.join(source, f), path)
    else:
        # transformers builds the tokenizer from spm.model with a Punctuation (isolated) pre-tokenizer before Metaspace.
        from transformers import DebertaV2Tokenizer
        first = tokenizer.endswith("-first")
        tok = DebertaV2Tokenizer(vocab_file=os.path.join(source, "spm.model"), do_lower_case=False, split_by_punct=True,
                                 add_prefix_space=not first)
        tok.save_pretrained(path)
        if tokenizer.startswith("punct-spm"):
            os.remove(os.path.join(path, "tokenizer.json"))
            shutil.copy(os.path.join(source, "spm.model"), path)
    print("made", name)


def sample_rows(n, count=6):
    """Rows kept in the fixture (the files stay small): the first, the last and evenly spaced ones between."""
    if n <= count:
        return list(range(n))
    return sorted({round(i * (n - 1) / (count - 1)) for i in range(count)})


def save(name, obj):
    with open(os.path.join(OUT, "deberta-" + name + ".json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    print("wrote", name)


def reference(name):
    path = os.path.join(MODELS, name)
    if not os.path.isdir(path):
        print("skip", name)
        return
    config = AutoConfig.from_pretrained(path)
    tok = AutoTokenizer.from_pretrained(path)
    arch = (config.architectures or ["DebertaV2Model"])[0]
    out = {"model": name}
    if arch.endswith("ForSequenceClassification"):
        model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).eval()
        out["pairs"] = [list(p) for p in PAIRS]
        out["tokens"], out["logits"] = [], []
        for a, b in PAIRS:
            enc = tok(a, b, return_tensors="pt", truncation=True)
            out["tokens"].append(enc["input_ids"][0].tolist())
            out["logits"].append(model(**enc).logits[0].tolist())
        out["labels"] = [config.id2label[i] for i in range(config.num_labels)]
    else:
        cls = AutoModelForTokenClassification if arch.endswith("ForTokenClassification") else AutoModel
        model = cls.from_pretrained(path, dtype=torch.float32).eval()
        out["texts"] = TEXTS
        out["tokens"], out["outputs"] = [], []
        for t in TEXTS:
            enc = tok(t, return_tensors="pt", truncation=True)
            out["tokens"].append(enc["input_ids"][0].tolist())
            result = model(**enc)
            rows = (result.logits if cls is AutoModelForTokenClassification else result.last_hidden_state)[0]
            picked = sample_rows(rows.shape[0])
            out.setdefault("rows", []).append(picked)
            out["outputs"].append([[round(x, 6) for x in rows[i].tolist()] for i in picked])
        out["kind"] = "token_logits" if cls is AutoModelForTokenClassification else "hidden"
    # transformers' log buckets of every distance the attention op's column table covers (checked against the engine's table).
    rel = getattr(config, "relative_attention", False)
    if rel and getattr(config, "position_buckets", -1) > 0:
        from transformers.models.deberta_v2.modeling_deberta_v2 import make_log_bucket_position
        max_rel = config.max_relative_positions if config.max_relative_positions > 0 else config.max_position_embeddings
        d = torch.arange(-1024, 1025)
        out["log_buckets"] = {"buckets": config.position_buckets, "max_position": max_rel,
                              "values": make_log_bucket_position(d, config.position_buckets, max_rel).long().tolist()}
    save(name, out)


for name, spec in TINY.items():
    make_tiny(name, spec)
for name in list(TINY) + ["deberta-v3-base", "deberta-v3-xsmall", "DeBERTa-v3-base-mnli-fever-anli", "EdgeCoder-31M",
             "deberta-v2-xlarge"]:
    reference(name)
