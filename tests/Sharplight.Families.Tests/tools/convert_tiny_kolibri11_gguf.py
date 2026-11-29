"""
Converts a tiny Kolibri 1.1 checkpoint (mk_tiny_kolibri11.py) to an f32 GGUF with the converter of llama.cpp PR #32891 (Kolibri11Model).
The converter only accepts the sparse-attention constants llama.cpp implements (8 sink tokens, 128 local tokens, index heads = heads / kv heads,
kv_cache_qat) and refuses the small budgets of tiny-random-kolibri1_1. This script lets it through (the check sees the supported values while
set_gguf_parameters runs) and then writes the checkpoint's own values for the keys llama.cpp has no counterpart of, where they differ from its constants:

    kolibri1.attention.indexer.sink_tokens   (u32)  index_num_sink_tokens
    kolibri1.attention.indexer.local_tokens  (u32)  index_num_local_tokens
    kolibri1.attention.indexer.head_count    (u32)  index_num_heads

llama.cpp itself ignores these keys and keeps using its constants, so its output for such a file is not a reference (use
tiny-random-kolibri1_1-llamacpp, converted by the converter itself, for that). The BPE pre-tokenizer check is relaxed to GPT-2 like in
convert_tiny_gguf.py.

    python convert_tiny_kolibri11_gguf.py <llama.cpp source> <checkpoint directory> <output .gguf>
"""
import json, os, shutil, sys, tempfile

llama, source, output = sys.argv[1:4]
sys.path.insert(0, llama)
sys.path.insert(0, os.path.join(llama, "gguf-py"))

with tempfile.TemporaryDirectory() as work:
    for name in os.listdir(source):
        if name != "reference_logits.json" and not os.path.isdir(os.path.join(source, name)):
            shutil.copy(os.path.join(source, name), work)

    import convert_hf_to_gguf
    from conversion.base import TextModel
    from conversion import kolibri1
    TextModel.get_vocab_base_pre = lambda self, tokenizer: os.environ.get("TINY_PRE", "gpt-2")

    base_parameters = kolibri1.Kolibri11Model.set_gguf_parameters
    def parameters(self):
        hp = self.hparams
        constants = {"index_num_sink_tokens": 8, "index_num_local_tokens": 128,
                     "index_num_heads": hp["num_attention_heads"] // hp["num_key_value_heads"]}
        actual = {key: hp.get(key) for key in (*constants, "kv_cache_qat")}
        hp.update(constants, kv_cache_qat=True)
        try:
            base_parameters(self)
        finally:
            hp.update(actual)
        keys = {"index_num_sink_tokens": "sink_tokens", "index_num_local_tokens": "local_tokens", "index_num_heads": "head_count"}
        for key, suffix in keys.items():
            if actual[key] != constants[key]:
                self.gguf_writer.add_uint32(f"{self.gguf_writer.arch}.attention.indexer.{suffix}", actual[key])
    kolibri1.Kolibri11Model.set_gguf_parameters = parameters

    sys.argv = [sys.argv[0], work, "--outtype", "f32", "--outfile", output]
    convert_hf_to_gguf.main()
