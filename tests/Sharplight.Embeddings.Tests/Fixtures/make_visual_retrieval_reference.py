"""Reference outputs of visual late-interaction retrievers (ColPali, ColQwen2, ColQwen2.5, ColModernVBERT, ColQwen3) for Sharplight.Embeddings.Tests (VisualRetrievalTests).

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

ColQwen3 (TomoroAI/tomoro-colqwen3-embed-4b, `colqwen3` with remote code): transformers has no such model, so the reference rebuilds what
modeling_colqwen3.py / processing_colqwen3.py do without running them: transformers' Qwen3VLModel on the checkpoint's `vlm.model.*` tensors,
`embedding_proj_layer`, L2 norm; image prompt visual_prompt_prefix + visual_prompt_suffix through Qwen3VLProcessor (Qwen2VLImageProcessorFast with
the checkpoint's pixel bounds), queries `query_prefix + text + <|endoftext|> x 10`. Qwen3-VL computes the M-RoPE positions itself from
mm_token_type_ids, as the remote code asks it to (its processor returns them).

The qwen3_vl-typed retrievers (#571): sentence-transformers MultiVectorEncoders (VAGOsolutions/SauerkrautLM-ColQwen3-2b-v0.1,
tomaarsen/ColQwen3-VL-Embedding-2B-vdr) run through sentence-transformers itself (>= 6, encode_query / encode_document on CPU f32; the token ids
are taken from the Transformer module's input). goodman2001/colqwen3-v0.2 is colpali-engine's ColQwen3 (colpali-engine pins torch < 2.14): rebuilt
like ColQwen3Reference on transformers' Qwen3VLModel (`model.` prefix dropped), `custom_text_proj`, L2 norm, Qwen3VLProcessor with the checkpoint's
pixel bounds; queries `text + <|endoftext|> x 10` (ColQwen3Processor has no query prefix), pages the ColQwen2 image prompt.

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


class ColQwen3Reference:
    """modeling_colqwen3.ColQwen3 and processing_colqwen3.ColQwen3Processor rebuilt on transformers' Qwen3-VL (the remote code is not run)."""

    def __init__(self, path):
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, Qwen2VLImageProcessorFast, Qwen3VLConfig, Qwen3VLModel
        cfg = json.load(open(os.path.join(path, "config.json")))
        vlm = Qwen3VLConfig(text_config=cfg["text_config"], vision_config=cfg["vision_config"], image_token_id=cfg.get("image_token_id", 151655),
                            video_token_id=cfg.get("video_token_id", 151656), vision_start_token_id=cfg.get("vision_start_token_id", 151652),
                            vision_end_token_id=cfg.get("vision_end_token_id", 151653),
                            tie_word_embeddings=cfg["text_config"].get("tie_word_embeddings", False))
        self.model = Qwen3VLModel(vlm).float().eval()
        state = {}
        for f in sorted(os.listdir(path)):
            if f.endswith(".safetensors"):
                state.update(load_file(os.path.join(path, f)))
        inner = {k[len("vlm.model."):]: v.float() for k, v in state.items() if k.startswith("vlm.model.")}
        missing, unexpected = self.model.load_state_dict(inner, strict=False)
        assert not unexpected and not missing, (missing, unexpected)
        self.proj = torch.nn.Linear(cfg["text_config"]["hidden_size"], cfg["embed_dim"])
        self.proj.load_state_dict({"weight": state["embedding_proj_layer.weight"].float(), "bias": state["embedding_proj_layer.bias"].float()})
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        images = Qwen2VLImageProcessorFast.from_pretrained(path)
        # processing_colqwen3.ColQwen3Processor.from_pretrained: max_num_visual_tokens (1280) x (patch x merge)^2 pixels at most.
        tile = images.patch_size * images.merge_size
        images.max_pixels = cfg.get("max_num_visual_tokens", 1280) * tile * tile
        images.size["longest_edge"] = images.max_pixels
        self.tokenizer, self.images = tokenizer, images
        settings = json.load(open(os.path.join(path, "processor_config.json")))
        self.image_prompt = settings["visual_prompt_prefix"] + settings["visual_prompt_suffix"]
        self.query_prefix = settings.get("query_prefix", "")
        self.pad = tokenizer.pad_token
        self.image_token_id = vlm.image_token_id

    def process_queries(self, text):
        return self.tokenizer([self.query_prefix + t.strip() + self.pad * 10 for t in text], return_tensors="pt")

    def process_images(self, images):
        # Qwen3VLProcessor: the image placeholder repeated once per merged patch.
        pixels = self.images(images=images, return_tensors="pt")
        rows = int(pixels["image_grid_thw"][0].prod()) // self.images.merge_size ** 2
        text = self.image_prompt.replace("<|image_pad|>", "<|image_pad|>" * rows)
        return {**self.tokenizer([text], return_tensors="pt"), **pixels}

    def __call__(self, **inputs):
        inputs = dict(inputs)
        inputs["mm_token_type_ids"] = (inputs["input_ids"] == self.image_token_id).int()
        hidden = self.model(**inputs).last_hidden_state
        e = self.proj(hidden)
        e = e / e.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(e.dtype).eps)

        class Out:
            embeddings = e * inputs["attention_mask"].unsqueeze(-1)
        return Out()


class ColpaliEngineQwen3Reference(ColQwen3Reference):
    """colpali_engine.models.ColQwen3 / ColQwen3Processor (0.3.18) rebuilt on transformers' Qwen3-VL: a qwen3_vl checkpoint with custom_text_proj."""

    def __init__(self, path):
        from safetensors.torch import load_file
        from transformers import Qwen3VLConfig, Qwen3VLModel, Qwen3VLProcessor
        vlm = Qwen3VLConfig.from_pretrained(path)
        self.model = Qwen3VLModel(vlm).float().eval()
        state = {}
        for f in sorted(os.listdir(path)):
            if f.endswith(".safetensors"):
                state.update(load_file(os.path.join(path, f)))
        # ColQwen3._checkpoint_conversion_mapping: model.visual -> visual, model.language_model -> language_model; the lm_head is unused.
        inner = {k[len("model."):]: v.float() for k, v in state.items() if k.startswith("model.")}
        missing, unexpected = self.model.load_state_dict(inner, strict=False)
        assert not unexpected and not missing, (missing, unexpected)
        w = state["custom_text_proj.weight"]
        self.proj = torch.nn.Linear(w.shape[1], w.shape[0])
        self.proj.load_state_dict({"weight": w.float(), "bias": state["custom_text_proj.bias"].float()})
        # ColQwen3Processor is a Qwen3VLProcessor (AutoProcessor does not know its processor_class and falls back to the tokenizer).
        self.processor = Qwen3VLProcessor.from_pretrained(path)
        self.tokenizer = self.processor.tokenizer
        self.image_prompt = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|><|endoftext|>"
        self.image_token_id = vlm.image_token_id

    def process_queries(self, text):
        return self.processor(text=[t + "<|endoftext|>" * 10 for t in text], return_tensors="pt")

    def process_images(self, images):
        return self.processor(text=[self.image_prompt] * len(images), images=images, return_tensors="pt")


def sentence_transformers_reference(name, path):
    """A sentence-transformers MultiVectorEncoder: its own encode_query / encode_document, token ids from the Transformer module's input."""
    from sentence_transformers import MultiVectorEncoder
    m = MultiVectorEncoder(path, device="cpu", model_kwargs={"dtype": torch.float32})
    module = m[0]
    seen = []
    forward = module.forward

    def capture(features, **kwargs):
        seen.append(features["input_ids"])
        return forward(features, **kwargs)
    module.forward = capture

    def run(encode, item):
        seen.clear()
        e = encode([item])[0]
        return {"input_ids": seen[0]}, torch.as_tensor(e).float()

    cache = {}

    def process(encode):
        def f(items):
            inputs, e = run(encode, items[0])
            cache[id(inputs)] = e
            return inputs
        return f
    write(name, process(m.encode_query), process(m.encode_document), lambda i: cache[id(i)])


def reference(name):
    path = os.path.join(MODELS, name)
    if not os.path.isdir(path):
        print("skip", name)
        return
    if os.path.exists(os.path.join(path, "modules.json")) and "MultiVectorMask" in open(os.path.join(path, "modules.json")).read():
        sentence_transformers_reference(name, path)
        return
    if json.load(open(os.path.join(path, "config.json")))["model_type"] == "qwen3_vl":
        m = ColpaliEngineQwen3Reference(path)
        write(name, m.process_queries, m.process_images, lambda i: m(**i).embeddings[0].float())
        return
    if json.load(open(os.path.join(path, "config.json")))["model_type"] == "colqwen3":
        m = ColQwen3Reference(path)
        write(name, m.process_queries, m.process_images, lambda i: m(**i).embeddings[0].float())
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

    def documents(result):
        if modernvbert:
            d_inputs = [processor.tokenizer(t, return_tensors="pt") for t in QUERIES]
            result["document_tokens"] = [i["input_ids"][0].tolist() for i in d_inputs]
            result["document_vectors"] = [[r(v) for v in embed({k: v for k, v in i.items() if k != "token_type_ids"})] for i in d_inputs]

    def consecutive(q, p_inputs):
        if qwen:
            c = [embed(i, consecutive=True) for i in p_inputs]
            print("  consecutive image positions", [[maxsim(a, b) for b in c] for a in q])

    write(name, lambda text: processor.process_queries(text=text), lambda images: processor.process_images(images=images), embed, documents, consecutive)


def write(name, process_queries, process_images, embed, documents=None, compare=None):
    # One input at a time: no padding.
    q_inputs = [process_queries([t]) for t in QUERIES]
    p_inputs = [process_images([im]) for im in pages()]
    q = [embed(i) for i in q_inputs]
    p = [embed(i) for i in p_inputs]
    scores = [[maxsim(a, b) for b in p] for a in q]
    print(name, "scores", scores)
    if compare:
        compare(q, p_inputs)
    result = {
        "queries": QUERIES,
        "query_tokens": [i["input_ids"][0].tolist() for i in q_inputs],
        "query_vectors": [[r(v) for v in e] for e in q],
        "row_step": ROW_STEP,
        "page_tokens": [i["input_ids"][0].tolist() for i in p_inputs],
        "page_vectors": [[r(v) for v in e[::ROW_STEP]] for e in p],
        "scores": [[round(s, 5) for s in row] for row in scores],
    }
    if documents:
        documents(result)
    with open(os.path.join(OUT, f"visual-{name}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
    print("wrote", name, [len(t) for t in result["page_tokens"]])


for n in ["colpali-v1.3-hf", "colqwen2-v1.0-hf", "colqwen2.5-v0.2-hf", "colmodernvbert-hf", "tomoro-colqwen3-embed-4b",
          "SauerkrautLM-ColQwen3-2b-v0.1", "ColQwen3-VL-Embedding-2B-vdr", "colqwen3-v0.2"]:
    if not ONLY or n in ONLY:
        reference(n)
