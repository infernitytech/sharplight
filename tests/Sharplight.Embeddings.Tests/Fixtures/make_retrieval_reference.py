"""Reference outputs of late-interaction (ColBERT) and sparse (SPLADE) models for Sharplight.Embeddings.Tests (RetrievalReferenceTests).

Run with a Python environment that has torch, transformers, sentence-transformers >= 5 and pylate:
    python make_retrieval_reference.py [MODELS_DIR] [OUT_DIR]
MODELS_DIR defaults to ~/models/hf, OUT_DIR to the directory of this script.

ColBERT: PyLate's encode (queries and documents) is the reference; for Stanford checkpoints (HF_ColBERT) the script also recomputes the
vectors the way colbert-ai does (". " prefix replaced by the marker, [MASK] padding, punctuation skiplist) with plain transformers and checks
they agree. Writes the kept token ids, the normalized vectors (5 decimals) and the MaxSim scores of every query against every document.
SPLADE: sentence-transformers' SparseEncoder; writes token ids and the non-zero (index, weight) entries of every vector (encode_document).
Models whose queries are encoded differently (a Router with an inference-free SparseStaticEmbedding query side, query / document prompts,
Linkup's remote-code SpladeModel) also get query_tokens / query_vectors (encode_query).
Model names given after OUT_DIR restrict the run to them (e.g. without pylate installed: the SPLADE models only).
"""
import json
import os
import string
import sys

import torch

MODELS = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/models/hf")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)

QUERIES = [
    "What is the capital of France?",
    "how do vector databases search embeddings",
    "a",
]

DOCUMENTS = [
    "Paris is the capital and most populous city of France.",
    "The quick brown fox jumps over the lazy dog.",
    "Berlin is the capital of Germany; it has 3.7 million inhabitants!",
    "Vector databases index embeddings with approximate nearest-neighbour structures (HNSW, IVF) and search them by similarity.",
    "Ünïcödé façade café — naïve résumé.",
    " ".join(["Late-interaction retrieval keeps one vector per token and scores a document by summing, for every query token,"
              " the best match among the document's tokens."] * 4),
]


def r(values):
    return [round(float(v), 5) for v in values]


def save(name, obj):
    with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    print("wrote", name)


def maxsim(q, d):
    return float((q @ d.T).max(dim=1).values.sum())


def colbert_ai_style(path, queries, documents):
    """colbert-ai's QueryTokenizer / DocTokenizer and ColBERT.query / doc, with transformers' BertModel."""
    from transformers import AutoTokenizer, BertModel
    from safetensors.torch import load_file
    meta = json.load(open(os.path.join(path, "artifact.metadata")))
    tok = AutoTokenizer.from_pretrained(path)
    bert = BertModel.from_pretrained(path, add_pooling_layer=False, dtype=torch.float32).eval()
    linear = load_file(os.path.join(path, "model.safetensors"))["linear.weight"]
    qm = tok.convert_tokens_to_ids(meta.get("query_token_id", "[unused0]"))
    dm = tok.convert_tokens_to_ids(meta.get("doc_token_id", "[unused1]"))
    skip = {tok.encode(s, add_special_tokens=False)[0] for s in string.punctuation} if meta.get("mask_punctuation", True) else set()
    qv = []
    for q in queries:
        o = tok([". " + q], padding="max_length", truncation=True, max_length=meta["query_maxlen"], return_tensors="pt")
        ids, mask = o["input_ids"], o["attention_mask"]
        ids[:, 1] = qm
        ids[ids == tok.pad_token_id] = tok.mask_token_id
        if meta.get("attend_to_mask_tokens", False):
            mask[ids == tok.mask_token_id] = 1
        h = bert(input_ids=ids, attention_mask=mask).last_hidden_state[0] @ linear.T
        qv.append(torch.nn.functional.normalize(h, dim=-1))
    dv = []
    for d in documents:
        o = tok([". " + d], truncation="longest_first", max_length=meta["doc_maxlen"], return_tensors="pt")
        ids = o["input_ids"]
        ids[:, 1] = dm
        h = bert(input_ids=ids, attention_mask=o["attention_mask"]).last_hidden_state[0] @ linear.T
        keep = torch.tensor([t not in skip and t != tok.pad_token_id for t in ids[0].tolist()])
        dv.append(torch.nn.functional.normalize(h[keep], dim=-1))
    return qv, dv


def colbert(name):
    from pylate import models
    path = os.path.join(MODELS, name)
    if not os.path.isdir(path):
        print("skip", name)
        return
    m = models.ColBERT(model_name_or_path=path, device="cpu")
    qo = m.encode(QUERIES, is_query=True, convert_to_tensor=False, output_value=None)
    do = m.encode(DOCUMENTS, is_query=False, convert_to_tensor=False, output_value=None)

    def rows(o):
        out = []
        for ids, emb, keep in zip(o["input_ids"], o["token_embeddings"], o["masks"]):
            keep = torch.as_tensor(keep).bool()
            out.append((torch.as_tensor(ids)[keep].tolist(), torch.nn.functional.normalize(torch.as_tensor(emb)[keep].float(), dim=-1)))
        return out

    q, d = rows(qo), rows(do)
    if os.path.exists(os.path.join(path, "artifact.metadata")):
        cq, cd = colbert_ai_style(path, QUERIES, DOCUMENTS)
        worst = min(min(torch.nn.functional.cosine_similarity(a[1], b, dim=-1).min().item() for a, b in zip(q, cq)),
                    min(torch.nn.functional.cosine_similarity(a[1], b, dim=-1).min().item() for a, b in zip(d, cd)))
        assert all(a[1].shape == b.shape for a, b in zip(q + d, cq + cd)), "pylate and colbert-ai keep different rows"
        print(f"  pylate vs colbert-ai min cosine {worst:.6f}")
        assert worst > 0.9999
    save(name, {
        "queries": QUERIES,
        "documents": DOCUMENTS,
        "query_tokens": [t for t, _ in q],
        "document_tokens": [t for t, _ in d],
        "query_vectors": [[r(v) for v in e] for _, e in q],
        "document_vectors": [[r(v) for v in e] for _, e in d],
        "scores": [[round(maxsim(qe, de), 5) for _, de in d] for _, qe in q],
    })


def sparse_rows(e):
    vectors = []
    for row in e.to_dense():
        nz = torch.nonzero(row).flatten()
        vectors.append({"indices": nz.tolist(), "values": r(row[nz])})
    return vectors


def splade_tokens(m, texts, task):
    """The token ids the model runs on (the Router's route for the task; Linkup's preprocess adds its prompt)."""
    first = m[0]
    if type(first).__name__ == "SpladeSTModule":
        f = first.preprocess(texts, prompt=m.prompts.get(task))
        return [ids[mask.bool()].tolist() for ids, mask in zip(f["input_ids"], f["attention_mask"])]
    prompt = m.prompts.get(task) or ""
    f = m.tokenize([prompt + t for t in texts], task=task) if type(first).__name__ == "Router" else m.tokenize([prompt + t for t in texts])
    return [ids[mask.bool()].tolist() for ids, mask in zip(f["input_ids"], f["attention_mask"])]


def splade(name):
    from sentence_transformers import SparseEncoder
    path = os.path.join(MODELS, name)
    if not os.path.isdir(path):
        print("skip", name)
        return
    remote = os.path.exists(os.path.join(path, "custom_st.py"))
    m = SparseEncoder(path, device="cpu", trust_remote_code=remote, model_kwargs={"dtype": torch.float32})
    texts = QUERIES + DOCUMENTS
    out = {
        "texts": texts,
        "tokens": splade_tokens(m, texts, "document"),
        "vectors": sparse_rows(m.encode_document(texts, convert_to_tensor=True)),
    }
    asymmetric = remote or type(m[0]).__name__ == "Router" or any(m.prompts.get(k) for k in ("query", "document"))
    if asymmetric:
        out["query_tokens"] = splade_tokens(m, texts, "query")
        out["query_vectors"] = sparse_rows(m.encode_query(texts, convert_to_tensor=True))
    save(name, out)


ONLY = set(sys.argv[3:])
for n in ["colbertv2.0", "answerai-colbert-small-v1", "GTE-ModernColBERT-v1"]:
    if not ONLY or n in ONLY:
        colbert(n)
for n in ["splade-cocondenser-ensembledistil", "Splade_PP_en_v1", "opensearch-neural-sparse-encoding-doc-v3-distill",
          "opensearch-neural-sparse-encoding-doc-v2-mini", "opensearch-neural-sparse-encoding-multilingual-v1", "granite-embedding-30m-sparse",
          "splade-ettin-encoder-17m-gooaq", "linkup-sparseup-embed-v2"]:
    if not ONLY or n in ONLY:
        splade(n)
