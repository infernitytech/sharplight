#!/usr/bin/env python3
"""Writes a tiny random glm4moe GGUF with NextN (MTP) blocks, for quantize plan parity (#339).

    make_glm4moe_nextn_gguf.py <out.gguf> <trunk layers> <nextn layers> <llama.cpp/gguf-py> <GGUF to copy the tokenizer from>

hidden 256 (whole K-quant blocks), one leading dense layer, 4 routed experts + 1 shared expert, 4 query heads / 1 kv head. The NextN
blocks are blk.<trunk>.. with attention, MoE, nextn.eh_proj / enorm / hnorm / shared_head_norm, as HEAD's convert_hf_to_gguf writes
GLM-4.5 / 4.7 (`nextn_predict_layers`). Compare `llama-quantize --allow-requantize --dry-run` with `sharplight-convert quantize --dry-run
--list` of the converted package via quantize_plan_compare.py.
"""
import sys
sys.path.insert(0, sys.argv[4])
import numpy as np, gguf
out, trunk, nextn = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
src = gguf.GGUFReader(sys.argv[5])
H, F, FE, E, V, NH, NKV, HD = 256, 512, 256, 4, 1024, 4, 1, 64
w = gguf.GGUFWriter(out, 'glm4moe')
w.add_name('tiny-glm4moe-nextn'); w.add_type('model')
w.add_block_count(trunk + nextn); w.add_context_length(256); w.add_embedding_length(H); w.add_feed_forward_length(F)
w.add_head_count(NH); w.add_head_count_kv(NKV); w.add_key_length(HD); w.add_value_length(HD); w.add_layer_norm_rms_eps(1e-5)
w.add_rope_dimension_count(HD // 2); w.add_rope_freq_base(10000.0)
w.add_expert_count(E); w.add_expert_used_count(2); w.add_expert_feed_forward_length(FE); w.add_expert_shared_count(1)
w.add_leading_dense_block_count(1); w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID); w.add_expert_weights_scale(1.0)
w.add_expert_weights_norm(True); w.add_nextn_predict_layers(nextn); w.add_file_type(0); w.add_vocab_size(V)
for k, f in src.fields.items():
    if not k.startswith('tokenizer.'):
        continue
    t = f.types[0]
    if t == gguf.GGUFValueType.ARRAY:
        sub = f.types[1]
        vals = [bytes(f.parts[i]).decode() if sub == gguf.GGUFValueType.STRING else f.parts[i].tolist()[0] for i in f.data]
        w.add_array(k, vals)
    elif t == gguf.GGUFValueType.STRING:
        w.add_string(k, bytes(f.parts[-1]).decode())
    else:
        w.add_key_value(k, f.parts[-1].tolist()[0], t)
rng = np.random.default_rng(0)
def T(name, *shape):  # numpy shape (rows..., cols)
    w.add_tensor(name, (rng.standard_normal(shape) * 0.05).astype(np.float32))
T('token_embd.weight', V, H); T('output_norm.weight', H); T('output.weight', V, H)
for b in range(trunk + nextn):
    p = f'blk.{b}.'
    T(p + 'attn_norm.weight', H); T(p + 'post_attention_norm.weight', H)
    T(p + 'attn_q.weight', NH * HD, H); T(p + 'attn_k.weight', NKV * HD, H); T(p + 'attn_v.weight', NKV * HD, H)
    T(p + 'attn_q.bias', NH * HD); T(p + 'attn_k.bias', NKV * HD); T(p + 'attn_v.bias', NKV * HD)
    T(p + 'attn_output.weight', H, NH * HD)
    if b == 0:
        T(p + 'ffn_gate.weight', F, H); T(p + 'ffn_up.weight', F, H); T(p + 'ffn_down.weight', H, F)
    else:
        T(p + 'ffn_gate_inp.weight', E, H); T(p + 'exp_probs_b.bias', E)
        T(p + 'ffn_gate_exps.weight', E, FE, H); T(p + 'ffn_up_exps.weight', E, FE, H); T(p + 'ffn_down_exps.weight', E, H, FE)
        T(p + 'ffn_gate_shexp.weight', FE, H); T(p + 'ffn_up_shexp.weight', FE, H); T(p + 'ffn_down_shexp.weight', H, FE)
    if b >= trunk:
        T(p + 'nextn.eh_proj.weight', H, 2 * H); T(p + 'nextn.enorm.weight', H); T(p + 'nextn.hnorm.weight', H)
        T(p + 'nextn.shared_head_norm.weight', H)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
