"""
Writes tiny-random-qwen4-moe: a tiny random checkpoint of the official Qwen4 MoE release (HF qwen4_moe, Qwen/Qwen4-35B-A3B) in the
release's own folder layout (issue #1391): config.json of the release with every width cut down, the release's remote-code tokenizer
files in the model folder (tiktoken.model, tokenization_qwen4.py, tokenizer_config.json) and the conventional transformers tokenizer
with its Jinja chat template in tokenizer-compat/. Random weights (f32, norm offsets spread), a 1-layer vision tower, no MTP weights
(transformers drops them). Prints the greedy ids of the transformers module (f32, CPU) for the test prompts of FamilyGenerationTests,
tokenized with the tokenizer-compat tokenizer, and writes the logits of the last prompt position of the first prompt to
reference_logits.json ({"prompt", "prompt_ids", "logits"}).

    python mk_tiny_qwen4_moe.py <release dir with config.json + tokenizer files> <model dir>

Needs torch and transformers with qwen4_moe (5.27.0.dev0 from main was used).
"""
import json, os, shutil, sys
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

src, path = sys.argv[1], sys.argv[2]
PROMPTS = ["The capital of France is", "Hi there<|endoftext|>The capital of France is"]
NEW_TOKENS = 16

os.makedirs(os.path.join(path, "tokenizer-compat"), exist_ok=True)
for name in ["tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py", "tokenizer_config.json", "generation_config.json",
             "preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json",
             "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/chat_template.jinja",
             "tokenizer-compat/vocab.json", "tokenizer-compat/merges.txt"]:
    shutil.copy(os.path.join(src, name), os.path.join(path, name))

cfg = json.load(open(os.path.join(src, "config.json")))
text = cfg["text_config"]
layers = 4
text.update({
    "hidden_size": 16, "ple_embed_dim": 16, "head_dim": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
    "num_hidden_layers": layers, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8,
    "hc_lowrank": 8, "indexer_n_heads": 2, "indexer_head_dim": 32,
    # Two n-gram heads (orders 2 and 3, one head each) of 8-wide rows; small prime vocabularies, 4 shards.
    "heads_per_ngram": 1, "ngram_vocab_size_base": 1000, "make_ngram_vocab_size_divisible_by": 64, "split_ngram_parts": 4,
    "initializer_range": 0.2, "dtype": "float32",
})
text["rope_parameters"]["mrope_section"] = [3, 3, 2]   # 8 rotary pairs = 64 * 0.25 / 2
vision = cfg["vision_config"]
vision.update({"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 16})
json.dump(cfg, open(os.path.join(path, "config.json"), "w"), indent=2)

config = AutoConfig.from_pretrained(path)
torch.manual_seed(1391)
model = transformers.Qwen4MoeForConditionalGeneration(config).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("norm.weight") or "layernorm" in name:
            p.normal_(0.0, 0.1)
model.save_pretrained(path)

tokenizer = AutoTokenizer.from_pretrained(path, subfolder="tokenizer-compat")
with torch.no_grad():
    for i, prompt in enumerate(PROMPTS):
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        out = model.generate(ids, max_new_tokens=NEW_TOKENS, do_sample=False)[0, ids.shape[1]:].tolist()
        if i == 0:
            logits = model(ids).logits[0, -1].float()
            top = logits.topk(2).values
            print("first-step margin", (top[0] - top[1]).item())
            json.dump({"prompt": prompt, "prompt_ids": ids[0].tolist(), "logits": logits.tolist()},
                      open(os.path.join(path, "reference_logits.json"), "w"))
        print(repr(prompt), "->", out)
print("written", path)
