"""Converts an InternVL checkpoint with InternLM2 text (OpenGVLab/InternVL2_5-2B, InternVL2_5-26B) with llama.cpp's convert_hf_to_gguf.py, which
fails on them as of llama.cpp 9fa7a33 for two reasons worked around here without touching the llama.cpp checkout:
- llm_config's vocab_size (92553) counts added_tokens.json, but InternLM2Model.set_vocab reads that many sentencepiece pieces (92544) before
  appending the added tokens (IndexError: piece id is out of range): the read is capped at the sentencepiece vocabulary.
- gguf.SpecialVocab finds no eos (KeyError: 'eos'): the top-level config has no bos/eos_token_id (they sit in llm_config), so the converter runs on
  an overlay dir (symlinks plus a config.json with llm_config's bos/eos ids at the top). eos then becomes <|im_end|> (92542) as for InternLM2 chat.

Usage: python -I convert_internlm2_internvl.py <llama.cpp dir> <checkpoint dir> [convert_hf_to_gguf.py arguments...]
  e.g. ... --outtype q8_0 --outfile InternVL2_5-26B-Q8_0.gguf   /   ... --mmproj --outtype f16 --outfile mmproj-InternVL2_5-26B-f16.gguf
(needs torch, transformers, sentencepiece and protobuf in the environment).
"""
import json
import os
import runpy
import sys
import tempfile

llama, checkpoint = sys.argv[1], os.path.abspath(sys.argv[2])
sys.path[:0] = [llama, os.path.join(llama, "gguf-py")]
from conversion import internlm  # noqa: E402

original = internlm.InternLM2Model.set_vocab


def set_vocab(self):
    from sentencepiece import SentencePieceProcessor
    sp = SentencePieceProcessor()
    sp.LoadFromFile(str(self.dir_model / "tokenizer.model"))
    saved = self.hparams.get("vocab_size")
    self.hparams["vocab_size"] = min(saved or sp.vocab_size(), sp.vocab_size())
    try:
        original(self)
    finally:
        self.hparams["vocab_size"] = saved


internlm.InternLM2Model.set_vocab = set_vocab

with tempfile.TemporaryDirectory() as tmp:
    # Named like the checkpoint: the converter derives general.name / basename from the directory.
    overlay = os.path.join(tmp, os.path.basename(checkpoint))
    os.mkdir(overlay)
    for name in os.listdir(checkpoint):
        if name != "config.json":
            os.symlink(os.path.join(checkpoint, name), os.path.join(overlay, name))
    config = json.load(open(os.path.join(checkpoint, "config.json")))
    for key in ("bos_token_id", "eos_token_id"):
        config.setdefault(key, config["llm_config"][key])
    with open(os.path.join(overlay, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    sys.argv = [os.path.join(llama, "convert_hf_to_gguf.py"), overlay] + sys.argv[3:]
    runpy.run_path(sys.argv[0], run_name="__main__")
