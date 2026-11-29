"""
Issue #274: references for the text, zero-shot and token classifiers (ClassificationTests.cs).

Makes tiny random token classifiers (BertForTokenClassification with Babelscape/wikineural-multilingual-ner's WordPiece tokenizer,
RobertaForTokenClassification with SamLowe/roberta-base-go_emotions' byte-level BPE, ModernBertForTokenClassification with
answerdotai/ModernBERT-base's tokenizer in ~/scratch/tok/modernbert) in ~/models/hf/tiny-random-{bert,roberta,modernbert}-ner, then writes
classification-<name>.json next to this script:
- token classifiers: the texts, the Hugging Face token ids, offsets and float32 per-token logits of every token, plus the transformers
  token-classification pipeline's output for every aggregation strategy (real models only: random heads give near ties);
- text classifiers: the text-classification pipeline's scores of every label (top_k=None);
- NLI models: the zero-shot-classification pipeline's labels and scores (single- and multi-label) and pair logits.

Run with a venv holding torch and transformers >= 5 (fedora-blackwell: ~/venvs/llama4).
"""
import json
import os
import shutil

import torch
from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer, BertConfig,
                          BertForTokenClassification, ModernBertConfig, ModernBertForTokenClassification, RobertaConfig,
                          RobertaForTokenClassification, pipeline)

MODELS = os.path.expanduser("~/models/hf")
OUT = os.path.dirname(os.path.abspath(__file__))
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]

TOKEN_TEXTS = [
    "My name is Wolfgang and I live in Berlin.",
    "Angela Merkel met Emmanuel Macron at the Élysée Palace in Paris on Tuesday.",
    "Apple Inc. was founded by Steve Jobs, Steve Wozniak and Ronald Wayne in Cupertino, California.",
    "Der FC Bayern München gewann gegen Borussia Dortmund im Westfalenstadion.",
    "Hugging Face is based in New York City; its CEO is Clément Delangue.",
    "nothing to see here",
]
CLASSIFY_TEXTS = [
    "I am so happy and grateful for your help!",
    "This is the worst service I have ever experienced.",
    "Wait, what? I did not expect that at all.",
    "I miss her so much it hurts.",
]
ZERO_SHOT = [
    ("Angela Merkel is a politician in Germany and leader of the CDU", ["politics", "economy", "entertainment", "environment"]),
    ("The new GPU doubles the frame rate in most games while drawing less power.", ["technology", "sports", "cooking"]),
    ("One day I will see the world.", ["travel", "cooking", "dancing", "exploration"]),
]
TINY = {
    "tiny-random-bert-ner": (BertConfig, BertForTokenClassification, "wikineural-multilingual-ner",
                             dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, max_position_embeddings=512)),
    "tiny-random-roberta-ner": (RobertaConfig, RobertaForTokenClassification, "roberta-base-go_emotions",
                                dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, max_position_embeddings=514,
                                     pad_token_id=1, bos_token_id=0, eos_token_id=2)),
    "tiny-random-modernbert-ner": (ModernBertConfig, ModernBertForTokenClassification, os.path.expanduser("~/scratch/tok/modernbert"),
                                   dict(hidden_size=32, num_hidden_layers=3, num_attention_heads=4, intermediate_size=64, max_position_embeddings=512,
                                        global_attn_every_n_layers=2, local_attention=8, pad_token_id=50283, bos_token_id=50281,
                                        eos_token_id=50282, cls_token_id=50281, sep_token_id=50282, classifier_activation="gelu")),
}


def make_tiny(name, spec):
    config_cls, model_cls, source, kw = spec
    source = source if os.path.isabs(source) else os.path.join(MODELS, source)
    if not os.path.isdir(source):
        print("skip", name, "(no tokenizer source", source + ")")
        return
    tok = AutoTokenizer.from_pretrained(source)
    torch.manual_seed(274)
    config = config_cls(vocab_size=len(tok), id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}, **kw)
    model = model_cls(config).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.2)
    path = os.path.join(MODELS, name)
    model.save_pretrained(path)
    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        if os.path.exists(os.path.join(source, f)):
            shutil.copy(os.path.join(source, f), path)
    print("made", name)


def save(name, obj):
    with open(os.path.join(OUT, "classification-" + name + ".json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    print("wrote", name)


def r6(values):
    return [round(float(x), 6) for x in values]


def token_reference(name, pipelines):
    path = os.path.join(MODELS, name)
    if not os.path.isdir(path):
        print("skip", name)
        return
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForTokenClassification.from_pretrained(path, dtype=torch.float32).eval()
    out = {"model": name, "labels": [model.config.id2label[i] for i in range(model.config.num_labels)], "texts": TOKEN_TEXTS,
           "tokens": [], "offsets": [], "logits": []}
    with torch.no_grad():
        for t in TOKEN_TEXTS:
            enc = tok(t, return_tensors="pt", return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")[0].tolist()
            out["tokens"].append(enc["input_ids"][0].tolist())
            out["offsets"].append(offsets)
            out["logits"].append([r6(row) for row in model(**enc).logits[0]])
    if pipelines:
        out["pipeline"] = {}
        for strategy in ["none", "simple", "first", "average", "max"]:
            ner = pipeline("token-classification", model=model, tokenizer=tok, aggregation_strategy=strategy, device="cpu")
            out["pipeline"][strategy] = [[{"label": e.get("entity_group", e.get("entity")), "score": float(e["score"]), "word": e["word"],
                                           "start": e["start"], "end": e["end"]} for e in ner(t)] for t in TOKEN_TEXTS]
    save(name, out)


def text_reference(name):
    path = os.path.join(MODELS, name)
    if not os.path.isdir(path):
        print("skip", name)
        return
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).eval()
    clf = pipeline("text-classification", model=model, tokenizer=tok, top_k=None, device="cpu")
    out = {"model": name, "labels": [model.config.id2label[i] for i in range(model.config.num_labels)], "texts": CLASSIFY_TEXTS,
           "results": [[{"label": r["label"], "score": float(r["score"])} for r in rs] for rs in clf(CLASSIFY_TEXTS)]}
    if any(l.lower().startswith("entail") for l in out["labels"]):
        zs = pipeline("zero-shot-classification", model=model, tokenizer=tok, device="cpu")
        out["zero_shot"] = []
        for text, labels in ZERO_SHOT:
            single = zs(text, labels)
            multi = zs(text, labels, multi_label=True)
            out["zero_shot"].append({"text": text, "candidates": labels,
                                     "single": dict(zip(single["labels"], map(float, single["scores"]))),
                                     "multi": dict(zip(multi["labels"], map(float, multi["scores"])))})
    save(name, out)


import sys

if "--text-only" not in sys.argv:
    for name, spec in TINY.items():
        make_tiny(name, spec)
for name in TINY if "--text-only" not in sys.argv else []:
    token_reference(name, pipelines=False)
if "--text-only" not in sys.argv:
    token_reference("wikineural-multilingual-ner", pipelines=True)
text_reference("roberta-base-go_emotions")
text_reference("DeBERTa-v3-base-mnli-fever-anli")
