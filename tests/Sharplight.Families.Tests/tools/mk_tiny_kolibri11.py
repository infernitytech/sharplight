"""
Builds tiny random Kolibri 1.1 checkpoints (HF model_type kolibri1_1, transformers' Kolibri1_1ForCausalLM) in fp32 safetensors, with the
GPT-2-style tokenizer of tiny-random-GPTNeoXForCausalLM (vocabulary 1024).

    python mk_tiny_kolibri11.py <models/hf directory> [variant ...]

Variants (all when none is named):
  tiny-random-kolibri1_1           small sparse-attention budgets (4 top-k keys, 2 sink, 4 local, pool 16 in blocks of 4, 2 indexer heads),
                                   so that a ~50-token sequence exercises sinks, local window, top-k selection and the pool.
                                   Not convertible by llama.cpp (convert_tiny_kolibri11_gguf.py bypasses its checks).
  tiny-random-kolibri1_1-llamacpp  the constants llama.cpp's converter requires (8 sink, 128 local, index heads = heads / kv heads, kv_cache_qat),
                                   pool 16384 (default: no pool selection below 16K keys). Needs a prompt over 8 + 128 + 8 = 144 tokens
                                   to select anything (prompt_long.txt next to it).

Layers: S sliding attention (rotary), I indexed attention (NoPE, sparse). Layer 3 reindexes the pool of layer 1 with the K/V of layer 1,
layer 7 reindexes the pool of layer 5 with the K/V of layer 1 (shared-KV layers have no k_proj / v_proj / k_norm in transformers).
Norm weights are randomized like in mk_tiny_decoders.py, and the query / key norm weights are scaled up so the indexer scores are far from 0.
Reference ids and logits: HF_ATTN_IMPL=eager hf_greedy_reference.py --logits (the sparse layers need an explicit mask).
"""
import os, sys, shutil, torch
from transformers import Kolibri1_1Config, Kolibri1_1ForCausalLM

root = os.path.expanduser(sys.argv[1])
tokenizer_dir = os.path.join(root, "tiny-random-GPTNeoXForCausalLM")
VOCAB = 1024
S, I = "sliding_attention", "indexed_attention"

common = dict(vocab_size=VOCAB, bos_token_id=0, eos_token_id=0, pad_token_id=0, hidden_size=64, num_hidden_layers=8,
              layer_types=[S, I, S, I, S, I, S, I], sliding_window=8, head_dim=16, index_layers=[1, 5],
              kv_source_layers=[0, 1, 2, 1, 4, 5, 6, 1], mlp_only_layers=[0], mlp_only_intermediate_size=96, moe_intermediate_size=48,
              shared_expert_intermediate_size=80, num_experts=4, num_experts_per_tok=2, norm_topk_prob=True, tie_word_embeddings=False)

variants = {
    "tiny-random-kolibri1_1": dict(num_attention_heads=4, num_key_value_heads=2, index_num_heads=2, index_topk=4, index_num_sink_tokens=2,
                                   index_num_local_tokens=4, index_pool_size=16, index_compression=4, max_position_embeddings=512),
    "tiny-random-kolibri1_1-llamacpp": dict(num_attention_heads=8, num_key_value_heads=2, index_num_heads=4, index_topk=8,
                                            index_num_sink_tokens=8, index_num_local_tokens=128, index_pool_size=16384, index_compression=16,
                                            max_position_embeddings=1024, kv_cache_qat=True),   # kv_cache_qat: read by llama.cpp's converter only
}
only = sys.argv[2:]

for name, arguments in variants.items():
    if only and name not in only:
        continue
    config = Kolibri1_1Config(**common, **arguments)
    config.validate_architecture()
    torch.manual_seed(0)
    model = Kolibri1_1ForCausalLM._from_config(config)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dim() == 1:
                p.copy_(1.0 + 0.3 * torch.randn_like(p) if n.endswith("weight") else 0.3 * torch.randn_like(p))
                if n.endswith(("q_norm.weight", "k_norm.weight")):
                    p.mul_(2.0)   # larger indexer scores: selection ties / near-ties become unlikely
            else:
                p.copy_(torch.randn_like(p) * 0.15)
    out = os.path.join(root, name)
    model.save_pretrained(out, safe_serialization=True)
    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"]:
        src = os.path.join(tokenizer_dir, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out, f))
    print("wrote", out)
