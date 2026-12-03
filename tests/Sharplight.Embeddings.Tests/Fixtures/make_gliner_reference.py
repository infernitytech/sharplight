"""GLiNER references for GlinerTests (issue #771).

Usage: make_gliner_reference.py MODELS OUT [--tiny BACKBONE] [--tiny-token BACKBONE] [name...]

  MODELS    folder with the GLiNER model folders (gliner_config.json + weights), e.g. ~/models/hf/gliner
  OUT       folder for gliner-<name>.json (tests/Sharplight.Embeddings.Tests/Fixtures)
  --tiny B  first writes MODELS/tiny-random-gliner (random weights, LSTM, projection 24 on a hidden size of 32) and
            MODELS/tiny-random-gliner-noent (embed_ent_token false, no LSTM, no projection) on the tiny DeBERTa-v3 backbone folder B
            (tiny-random-deberta-v2-v3 of models/tiny-deberta-v2-issue-196); its tokenizer is copied into the model folder. Also
            MODELS/tiny-random-bert-labels (a random BERT of hidden size 16 with the tokenizer of MODELS/../tiny-random-bert-ner) and
            MODELS/tiny-random-gliner-bi, a bi-encoder on both (issue #832: labels_encoder, LSTM, projection 24, label projection 16 → 24).
  --tiny-token B  writes MODELS/tiny-random-gliner-token (span_mode token_level, LSTM, projection 24; issue #831) the same way.

Bi-encoders (labels_encoder in gliner_config.json, e.g. knowledgator/gliner-bi-small-v1.0 with sentence-transformers/all-MiniLM-L6-v2 in the
sibling folder all-MiniLM-L6-v2) also get the label encoder's token ids of every entity type and the type embeddings the span head scores
against (encode_labels followed by prompt_rep_layer). Run from MODELS (the tiny bi-encoder names its label encoder by folder name).
Issue #1018: knowledgator/gliner-bi-base-v1.0 / -large-v1.0, Ihor/gliner-biomed-bi-base-v1.0 and gretelai/gretel-gliner-bi-base-v1.0 (label
encoders BAAI/bge-small-en-v1.5 / bge-base-en-v1.5, fetched from the Hub by gliner). With an expired cached Hub token set
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 (public repositories), and run with python -I.

Per model: for every (text, entity types) case the prompt token ids GLiNER feeds the encoder ([CLS] <<ENT>> type ... <<SEP>> words [SEP]),
the row of each word's first token, the raw span logits [words, max_width, types] (token-level models: [words, types, 3], start / end /
inside) and predict_entities' output at a few thresholds, flat and nested. Token-level models: knowledgator/gliner-multitask-large-v0.5 (#831). Needs the gliner package (venv: torch CPU, gliner 0.2.30, sentencepiece, protobuf, tiktoken; 68a2a82ba96a: ~/venvs/gliner).
The backbone tokenizer of a released model comes from the Hub (model_name in gliner_config.json): run once online.
"""

import json
import os
import shutil
import sys

import torch
from gliner import GLiNER, GLiNERConfig
from gliner.model import BiEncoderSpanGLiNER, UniEncoderSpanGLiNER, UniEncoderTokenGLiNER
from transformers import AutoTokenizer, BertConfig, BertModel

CASES = [
    ("Cristiano Ronaldo dos Santos Aveiro was born 5 February 1985 in Funchal, Madeira, Portugal.", ["person", "date", "location"]),
    ("Apple Inc. hired Tim Cook as CEO in 2011; the company is based in Cupertino, California.", ["organization", "person", "job title", "date", "location"]),
    ("The patient was given 200 mg of ibuprofen twice daily for knee pain.", ["medication", "dosage", "symptom", "body part"]),
    ("Berlin-based start-up foo_bar raised $3.5 million from Sequoia Capital (2024).", ["city", "company", "money", "investor", "year"]),
    ("no entities here at all", ["person"]),
    ("Angela Merkel war von 2005 bis 2021 Bundeskanzlerin der Bundesrepublik Deutschland und lebt in Berlin.", ["person", "date", "country", "position", "city"]),
]
THRESHOLDS = [0.5, 0.3]


TINY = {
    "tiny-random-gliner": (771, dict(span_mode="markerV0", max_width=4, num_rnn_layers=1, hidden_size=24, embed_ent_token=True)),
    "tiny-random-gliner-noent": (772, dict(span_mode="markerV0", max_width=4, num_rnn_layers=0, hidden_size=32, embed_ent_token=False)),
    "tiny-random-gliner-token": (831, dict(span_mode="token_level", max_width=100, num_rnn_layers=1, hidden_size=24, embed_ent_token=True)),
}


def write_tiny(models, backbone, names):
    for name in names:
        seed, extra = TINY[name]
        torch.manual_seed(seed)
        config = GLiNERConfig(model_name=backbone, max_len=384, dropout=0.0, **extra)
        cls = UniEncoderTokenGLiNER if extra["span_mode"] == "token_level" else UniEncoderSpanGLiNER
        model = cls.load_from_config(config, backbone_from_pretrained=True)
        with torch.no_grad():
            for p in model.model.parameters():
                if p.dim() > 1 and p.shape[0] != model.model.token_rep_layer.get_input_embeddings().weight.shape[0]:
                    p.normal_(0.0, 0.2)
        out = os.path.join(models, name)
        shutil.rmtree(out, ignore_errors=True)
        model.save_pretrained(out)
        # The released layout: no config.json beside gliner_config.json; the backbone config is encoder_config.
        cfg = json.load(open(os.path.join(out, "gliner_config.json")))
        cfg["model_name"] = os.path.basename(backbone)
        json.dump(cfg, open(os.path.join(out, "gliner_config.json"), "w"), indent=2)
        for f in ["config.json"]:
            if os.path.exists(os.path.join(out, f)):
                os.remove(os.path.join(out, f))
        print("wrote", out, sorted(os.listdir(out)))


def write_tiny_bi(models, backbone):
    labels = os.path.join(models, "tiny-random-bert-labels")
    torch.manual_seed(832)
    shutil.rmtree(labels, ignore_errors=True)
    BertModel(BertConfig(vocab_size=119547, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=40,
                         max_position_embeddings=512, type_vocab_size=2)).save_pretrained(labels)
    AutoTokenizer.from_pretrained(os.path.join(models, "..", "tiny-random-bert-ner")).save_pretrained(labels)
    config = GLiNERConfig(model_name=backbone, labels_encoder=labels, span_mode="markerV0", max_width=4, max_len=384, dropout=0.0,
                          num_rnn_layers=1, hidden_size=24)
    model = BiEncoderSpanGLiNER.load_from_config(config, backbone_from_pretrained=True)
    with torch.no_grad():
        for name, p in model.model.named_parameters():
            if p.dim() > 1 and "word_embeddings" not in name:
                p.normal_(0.0, 0.2)
    out = os.path.join(models, "tiny-random-gliner-bi")
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out)
    cfg = json.load(open(os.path.join(out, "gliner_config.json")))
    cfg["model_name"] = os.path.basename(backbone)
    cfg["labels_encoder"] = os.path.basename(labels)
    json.dump(cfg, open(os.path.join(out, "gliner_config.json"), "w"), indent=2)
    if os.path.exists(os.path.join(out, "config.json")):
        os.remove(os.path.join(out, "config.json"))
    print("wrote", out, sorted(os.listdir(out)))


def reference(path):
    model = GLiNER.from_pretrained(path, load_tokenizer=True)
    model.eval()
    captured = {}
    run_batch = model.run_batch

    def capture(batch, **kwargs):
        output = run_batch(batch, **kwargs)
        captured["input_ids"] = batch["input_ids"][0].tolist()
        if "labels_input_ids" in batch:
            ids, mask = batch["labels_input_ids"].tolist(), batch["labels_attention_mask"].tolist()
            captured["label_tokens"] = [[t for t, m in zip(row, rm) if m] for row, rm in zip(ids, mask)]
        captured["words_mask"] = batch["words_mask"][0].tolist()
        captured["logits"] = output[0][0].detach().float().numpy().tolist()
        return output

    model.run_batch = capture
    cases = []
    for text, labels in CASES:
        result = {"text": text, "labels": labels, "entities": {}}
        for threshold in THRESHOLDS:
            for flat in [True, False]:
                ents = model.predict_entities(text, labels, threshold=threshold, flat_ner=flat)
                result["entities"][f"{threshold}/{'flat' if flat else 'nested'}"] = [
                    {"label": e["label"], "start": e["start"], "end": e["end"], "text": e["text"], "score": e["score"]} for e in ents]
        mask = captured["words_mask"]
        rows = [i for i, w in sorted(((i, w) for i, w in enumerate(mask) if w > 0), key=lambda p: p[1])]
        result["tokens"] = captured["input_ids"]
        result["word_rows"] = rows
        result["logits"] = captured["logits"]
        if model.config.labels_encoder:
            result["label_tokens"] = captured["label_tokens"]
            with torch.no_grad():
                embeddings = model.encode_labels(labels)
                result["label_embeddings"] = model.model.prompt_rep_layer(embeddings).float().numpy().tolist()
                # The cached path gives the same entities.
                cached = model.predict_with_embeds(text, embeddings, labels, threshold=0.5, flat_ner=True)
                assert [(e["start"], e["end"], e["label"]) for e in cached] == [
                    (e["start"], e["end"], e["label"]) for e in result["entities"]["0.5/flat"]], (cached, result["entities"]["0.5/flat"])
        cases.append(result)
    c = model.config
    return {"model": os.path.basename(path.rstrip("/")), "span_mode": c.span_mode, "max_width": c.max_width,
            "class_token_index": c.class_token_index, "cases": cases}


def main():
    args = sys.argv[1:]
    tiny = []
    for flag, written in [("--tiny", ["tiny-random-gliner", "tiny-random-gliner-noent"]), ("--tiny-token", ["tiny-random-gliner-token"])]:
        if flag in args:
            i = args.index(flag)
            tiny.append((args[i + 1], written))
            del args[i:i + 2]
    models, out, names = args[0], args[1], args[2:]
    for backbone, written in tiny:
        write_tiny(models, backbone, written)
        if "tiny-random-gliner" in written:
            write_tiny_bi(models, backbone)
    names = names or sorted(d for d in os.listdir(models) if os.path.exists(os.path.join(models, d, "gliner_config.json")))
    for name in names:
        data = reference(os.path.join(models, name))
        with open(os.path.join(out, f"gliner-{name}.json"), "w") as f:
            json.dump(data, f)
        print(name, [len(c["tokens"]) for c in data["cases"]], [c["entities"]["0.5/flat"] for c in data["cases"]][:2])


if __name__ == "__main__":
    main()
