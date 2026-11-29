#!/usr/bin/env python3
"""Compares per-weight types of `llama-quantize --dry-run` with `sharplight-convert quantize --dry-run --list`.

    quantize_plan_compare.py <llama-quantize log> <sharplight-convert log> [--show N]

GGUF tensor names are mapped to canonical names (plain decoders, MoE experts / shared experts, MLA, delta attention with separate
q / k / v, hyper-connections, sparse indexers, NextN). Tensors without a canonical counterpart in the table are skipped and counted.
llama.cpp turns a weight whose rows fit no block of the chosen type (nor its fallback) into f16, and so does Sharplight for f32
sources (#340); bf16 sources stay bf16 there (f16 can overflow), so such pairs (bf16 source, llama f16, ours bf16) are counted apart.
"""
import re
import sys

PLAIN = {
    'attn_q': 'attention.q', 'attn_k': 'attention.k', 'attn_v': 'attention.v', 'attn_output': 'attention.o', 'attn_qkv': 'attention.qkv',
    'attn_gate': 'attention.gate',
    'ffn_down': 'mlp.down', 'ffn_gate': 'mlp.gate', 'ffn_up': 'mlp.up',
    'ffn_down_exps': 'mlp.experts.down', 'ffn_gate_exps': 'mlp.experts.gate', 'ffn_up_exps': 'mlp.experts.up',
    'ffn_down_shexp': 'mlp.shared.down', 'ffn_gate_shexp': 'mlp.shared.gate', 'ffn_up_shexp': 'mlp.shared.up',
    'ffn_gate_inp': 'mlp.router',
    'ffn_latent_down': 'mlp.latent_down', 'ffn_latent_up': 'mlp.latent_up',
    # MLA
    'attn_q_a': 'attention.q_down', 'attn_q_b': 'attention.q_up', 'attn_kv_a_mqa': 'attention.kv_down', 'attn_kv_b': 'attention.kv_up',
    'attn_k_b': 'attention.k_up', 'attn_v_b': 'attention.v_up',
    # hyper-connections
    'hc_attn_fn': 'attention_hc.fn', 'hc_ffn_fn': 'mlp_hc.fn',
    # sparse indexers
    'indexer.attn_q_b': 'attention.indexer.q_up', 'indexer.attn_k': 'attention.indexer.k', 'indexer.proj': 'attention.indexer.head_weights',
    'indexer_compressor_gate': 'attention.indexer.pool_gate', 'indexer_compressor_ape': 'attention.indexer.pool_position',
    'indexer.q_proj': 'attention.block_indexer.q', 'indexer.k_proj': 'attention.block_indexer.k',
    # NextN
    'nextn.eh_proj': 'fc',
}

# Delta-attention layers (blocks holding ssm_* tensors) with separate q / k / v: Kimi-Linear, GLM-5-Next, Raon-1 mini.
DELTA = {
    'attn_q': 'linear_attention.q', 'attn_k': 'linear_attention.k', 'attn_v': 'linear_attention.v', 'attn_output': 'linear_attention.out',
    'ssm_beta': 'linear_attention.beta', 'ssm_f_a': 'linear_attention.decay_down', 'ssm_f_b': 'linear_attention.decay_up',
    'ssm_g_a': 'linear_attention.gate_down', 'ssm_g_b': 'linear_attention.gate_up', 'ssm_g': 'linear_attention.gate',
    'ssm_rda': 'linear_attention.write',
}

LINE = re.compile(r'\]\s+(\S+)\s+- \[.*type =\s+(\S+), size = .*?(?:\((\S+)\))?$')


def read_llama(path):
    rows = []
    for line in open(path, errors='replace'):
        g = LINE.search(line.strip())
        if g:
            rows.append((g.group(1), g.group(2).lower(), (g.group(3) or g.group(2)).lower()))
    return rows


def canonical(name, delta_blocks, trunk_layers):
    if name == 'token_embd.weight':
        return 'token_embedding.weight'
    if name == 'output.weight':
        return 'lm_head.weight'
    b = re.match(r'blk\.(\d+)\.(.+)\.weight$', name)
    if not b:
        return None
    block, suffix = int(b.group(1)), b.group(2)
    table = DELTA if block in delta_blocks and suffix in DELTA else PLAIN
    if suffix not in table:
        return None
    if trunk_layers is not None and block >= trunk_layers:
        return f'mtp.layers.{block - trunk_layers}.{table[suffix]}.weight'
    return f'layers.{block}.{table[suffix]}.weight'


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    show = 20
    if '--show' in sys.argv:
        show = int(sys.argv[sys.argv.index('--show') + 1])
        args.remove(str(show))
    rows = read_llama(args[0])
    delta_blocks = {int(m.group(1)) for n, _, _ in rows if (m := re.match(r'blk\.(\d+)\.ssm_', n))}
    nextn = [int(m.group(1)) for n, _, _ in rows if (m := re.match(r'blk\.(\d+)\.nextn\.', n))]
    trunk = min(nextn) if nextn else None
    ours = {}
    for line in open(args[1], errors='replace'):
        g = re.match(r'\s+(\S+)\s+(\S+)\s+-> (\S+)', line)
        if g:
            ours[g.group(1)] = (g.group(2).lower(), g.group(3).lower())
    compared, skipped, bad, kept_bf16 = 0, [], [], 0
    for name, src, dst in rows:
        c = canonical(name, delta_blocks, trunk)
        if c is None or c not in ours:
            if dst != src or c is not None:
                skipped.append(name)
            continue
        compared += 1
        mine = ours[c][1]
        if mine != dst and dst == 'f16' and src == 'bf16' and mine == 'bf16':
            kept_bf16 += 1
        elif mine != dst:
            bad.append((c, name, src, dst, mine))
    for c, name, src, dst, mine in bad[:show]:
        print(f'diff {c} ({name}, {src}): llama {dst}, ours {mine}')
    if skipped:
        print(f'{len(skipped)} tensors without a compared canonical weight, e.g. {", ".join(skipped[:5])}')
    if kept_bf16:
        print(f'{kept_bf16} bf16 weights with rows that fit no block: llama f16, ours bf16 (expected)')
    print(f'{args[0]}: {compared} weights compared, {len(bad)} differ')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
