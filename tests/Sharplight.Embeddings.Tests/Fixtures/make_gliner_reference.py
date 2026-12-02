"""GLiNER references for GlinerTests (issue #771).

Usage: make_gliner_reference.py MODELS OUT [--tiny BACKBONE] [--tiny-token BACKBONE] [name...]

  MODELS    folder with the GLiNER model folders (gliner_config.json + weights), e.g. ~/models/hf/gliner
  OUT       folder for gliner-<name>.json (tests/Sharplight.Embeddings.Tests/Fixtures)
  --tiny B  first writes MODELS/tiny-random-gliner (random weights, LSTM, projection 24 on a hidden size of 32) and
            MODELS/tiny-random-gliner-noent (embed_ent_token false, no LSTM, no projection) on the tiny DeBERTa-v3 backbone folder B
            (tiny-random-deberta-v2-v3 of models/tiny-deberta-v2-issue-196); its tokenizer is copied into the model folder.
  --tiny-token B  writes MODELS/tiny-random-gliner-token (span_mode token_level, LSTM, projection 24; issue #831) the same way.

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
from gliner.model import UniEncoderSpanGLiNER, UniEncoderTokenGLiNER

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


def reference(path):
    model = GLiNER.from_pretrained(path, load_tokenizer=True)
    model.eval()
    captured = {}
    run_batch = model.run_batch

    def capture(batch, **kwargs):
        output = run_batch(batch, **kwargs)
        captured["input_ids"] = batch["input_ids"][0].tolist()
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
    names = names or sorted(d for d in os.listdir(models) if os.path.exists(os.path.join(models, d, "gliner_config.json")))
    for name in names:
        data = reference(os.path.join(models, name))
        with open(os.path.join(out, f"gliner-{name}.json"), "w") as f:
            json.dump(data, f)
        print(name, [len(c["tokens"]) for c in data["cases"]], [c["entities"]["0.5/flat"] for c in data["cases"]][:2])


if __name__ == "__main__":
    main()
