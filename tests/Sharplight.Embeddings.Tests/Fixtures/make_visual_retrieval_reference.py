"""Reference outputs of visual late-interaction retrievers (ColPali, ColQwen2, ColQwen2.5, ColModernVBERT) for Sharplight.Embeddings.Tests (VisualRetrievalTests).

Run with a Python environment that has torch, torchvision, transformers 5 and pillow (CPU, f32; ColPali needs ~12 GB):
ColQwen2.5: colqwen2.5-v0.2-hf is vidore/colqwen2.5-v0.2 merged into vidore/colqwen2.5-base (merge_colqwen_adapter.py; or Sahil-Kabir/colqwen2.5-v0.2-hf).
ColModernVBERT: colmodernvbert-hf is ModernVBERT/colmodernvbert-merged renamed to transformers' layout (convert_colmodernvbert.py).
    python make_visual_retrieval_reference.py [MODELS_DIR] [OUT_DIR] [model ...]
MODELS_DIR defaults to ~/models/hf, OUT_DIR to the directory of this script.

Draws the page images (visual-page-*.png; existing files are kept) and writes, per model, the token ids, the normalized vectors of the queries,
every ROW_STEP-th vector of the pages (5 decimals; a page has about 1000 rows) and the MaxSim score of every query against every page (all rows).
Query texts are encoded with the checkpoint's query prefix ("Query: ", which ColPali's sentence_bert_config.json sets; none for ColModernVBERT).
ColModernVBERT resizes with Pillow's Lanczos filter (Idefics3ImageProcessorPil; torchvision has no Lanczos for tensors), so it needs no torchvision.
Its text documents (the queries again) go without augmentation tokens, as its sentence-transformers chat template writes them.

Positions of ColQwen2 (and ColQwen2.5): transformers' ColQwen2ForRetrieval passes only inputs_embeds to the language model, which then numbers image rows
consecutively; colpali-engine, which trained the checkpoint, computes the M-RoPE positions (get_rope_index). The reference uses the latter,
passed as position_ids; the scores of the former are printed for comparison.
"""
import json
import os
import sys

import torch
from PIL import Image, ImageDraw, ImageFont

MODELS = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/models/hf")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
ONLY = set(sys.argv[3:])
ROW_STEP = 16
torch.set_grad_enabled(False)

QUERIES = [
    "Which company sent the invoice and what is the total amount?",
    "How much did it rain in Bergen?",
    "growth of solar power capacity",
    "When does the library open on Saturday?",
]


def draw_pages():
    big, text = ImageFont.load_default(34), ImageFont.load_default(21)

    def page(title, lines, size):
        im = Image.new("RGB", size, "white")
        d = ImageDraw.Draw(im)
        d.text((40, 30), title, fill=(20, 40, 90), font=big)
        y = 100
        for line in lines:
            d.text((40, y), line, fill="black", font=text)
            y += 36
        return im, d

    out = []
    im, d = page("INVOICE No. 2024-118", ["Northwind Traders Ltd.", "Bill to: Example GmbH, Hamburg", "", "12 x Desk lamp          359.88 EUR",
                                          "3 x Office chair        897.00 EUR", "Shipping                 24.50 EUR", "", "Total amount:          1281.38 EUR",
                                          "Payment due within 30 days."], (620, 800))
    d.line((40, 340, 580, 340), fill="gray", width=2)
    out.append(im)
    im, _ = page("Weather report: Norway", ["Bergen recorded 246 mm of rain in October,", "the wettest month of the year.", "Oslo stayed dry with 61 mm.",
                                            "Temperatures ranged from 3 to 11 degrees."], (800, 520))
    out.append(im)
    im, d = page("Solar power capacity (GW)", [], (700, 700))
    for i, (year, v) in enumerate([("2019", 60), ("2020", 95), ("2021", 150), ("2022", 230), ("2023", 380)]):
        x = 70 + i * 120
        d.rectangle((x, 620 - v, x + 70, 620), fill=(235, 160, 30))
        d.text((x + 10, 630), year, fill="black", font=text)
        d.text((x + 10, 590 - v), str(v), fill="black", font=text)
    out.append(im)
    # 448 x 448: neither processor resizes it, so the comparison has no resampling difference.
    im, _ = page("City Library", ["Opening hours", "Monday to Friday 9:00 - 19:00", "Saturday 10:00 - 14:00", "Sunday closed"], (448, 448))
    out.append(im)
    return out


def pages():
    images = []
    for i, im in enumerate(draw_pages()):
        path = os.path.join(OUT, f"visual-page-{i}.png")
        if not os.path.exists(path):
            im.save(path)
        images.append(Image.open(path).convert("RGB"))
    return images


def r(values):
    return [round(float(v), 5) for v in values]


def maxsim(q, d):
    return float((q @ d.T).max(dim=1).values.sum())


def modernvbert_processor(path):
    from transformers import AutoTokenizer, ColModernVBertProcessor, Idefics3ImageProcessorPil
    return ColModernVBertProcessor(image_processor=Idefics3ImageProcessorPil.from_pretrained(path), tokenizer=AutoTokenizer.from_pretrained(path))


def reference(name):
    path = os.path.join(MODELS, name)
    if not os.path.isdir(path):
        print("skip", name)
        return
    from transformers import AutoProcessor, ColModernVBertForRetrieval, ColPaliForRetrieval, ColQwen2ForRetrieval
    model_type = json.load(open(os.path.join(path, "config.json")))["model_type"]
    qwen = model_type == "colqwen2"
    modernvbert = model_type == "colmodernvbert"
    processor = modernvbert_processor(path) if modernvbert else AutoProcessor.from_pretrained(path, query_prefix="Query: ")
    cls = {"colpali": ColPaliForRetrieval, "colqwen2": ColQwen2ForRetrieval, "colmodernvbert": ColModernVBertForRetrieval}[model_type]
    m = cls.from_pretrained(path, dtype=torch.float32).eval()

    def embed(inputs, consecutive=False):
        inputs = {k: v for k, v in inputs.items() if k not in ("labels",)}
        if qwen and not consecutive and "pixel_values" in inputs:
            types = (inputs["input_ids"] == m.config.vlm_config.image_token_id).int()
            inputs["position_ids"], _ = m.vlm.get_rope_index(inputs["input_ids"], mm_token_type_ids=types,
                                                             image_grid_thw=inputs["image_grid_thw"], attention_mask=inputs["attention_mask"])
        return m(**inputs).embeddings[0].float()

    # One input at a time: no padding.
    q_inputs = [processor.process_queries(text=[t]) for t in QUERIES]
    p_inputs = [processor.process_images(images=[im]) for im in pages()]
    q = [embed(i) for i in q_inputs]
    p = [embed(i) for i in p_inputs]
    scores = [[maxsim(a, b) for b in p] for a in q]
    print(name, "scores", scores)
    if qwen:
        consecutive = [embed(i, consecutive=True) for i in p_inputs]
        print("  consecutive image positions", [[maxsim(a, b) for b in consecutive] for a in q])
    result = {
        "queries": QUERIES,
        "query_tokens": [i["input_ids"][0].tolist() for i in q_inputs],
        "query_vectors": [[r(v) for v in e] for e in q],
        "row_step": ROW_STEP,
        "page_tokens": [i["input_ids"][0].tolist() for i in p_inputs],
        "page_vectors": [[r(v) for v in e[::ROW_STEP]] for e in p],
        "scores": [[round(s, 5) for s in row] for row in scores],
    }
    if modernvbert:
        d_inputs = [processor.tokenizer(t, return_tensors="pt") for t in QUERIES]
        result["document_tokens"] = [i["input_ids"][0].tolist() for i in d_inputs]
        result["document_vectors"] = [[r(v) for v in embed({k: v for k, v in i.items() if k != "token_type_ids"})] for i in d_inputs]
    with open(os.path.join(OUT, f"visual-{name}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
    print("wrote", name, [len(t) for t in result["page_tokens"]])


for n in ["colpali-v1.3-hf", "colqwen2-v1.0-hf", "colqwen2.5-v0.2-hf", "colmodernvbert-hf"]:
    if not ONLY or n in ONLY:
        reference(n)
