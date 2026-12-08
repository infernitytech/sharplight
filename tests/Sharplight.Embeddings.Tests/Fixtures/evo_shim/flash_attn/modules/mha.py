"""CPU shim of flash_attn.modules.mha.MHA (self-attention only, MHA / GQA, causal, rotary), with a simple KV cache for decoding."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from flash_attn.layers.rotary import RotaryEmbedding


class MHA(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        num_heads_kv=None,
        cross_attn=False,
        qkv_proj_bias=True,
        out_proj_bias=True,
        dropout=0.0,
        softmax_scale=None,
        causal=False,
        layer_idx=None,
        dwconv=False,
        rotary_emb_dim=0,
        rotary_emb_base=10000.0,
        rotary_emb_scale_base=None,
        rotary_emb_interleaved=False,
        use_alibi=False,
        window_size=(-1, -1),
        fused_bias_fc=False,
        use_flash_attn=False,
        return_residual=False,
        checkpointing=False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert not cross_attn and not dwconv and not use_alibi
        self.embed_dim = embed_dim
        self.cross_attn = False
        self.causal = causal
        self.layer_idx = layer_idx
        self.rotary_emb_dim = rotary_emb_dim
        self.softmax_scale = softmax_scale
        self.num_heads = num_heads
        self.num_heads_kv = num_heads_kv if num_heads_kv is not None else num_heads
        assert self.num_heads % self.num_heads_kv == 0
        assert embed_dim % num_heads == 0
        self.head_dim = embed_dim // num_heads
        qkv_dim = self.head_dim * (self.num_heads + 2 * self.num_heads_kv)
        self.kv_dim = 2 * self.head_dim * self.num_heads_kv
        if self.rotary_emb_dim > 0:
            self.rotary_emb = RotaryEmbedding(
                self.rotary_emb_dim, base=rotary_emb_base, scale_base=rotary_emb_scale_base,
                interleaved=rotary_emb_interleaved, device=device,
            )
        self.Wqkv = nn.Linear(embed_dim, qkv_dim, bias=qkv_proj_bias, device=device, dtype=dtype)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=out_proj_bias, device=device, dtype=dtype)

    def forward(self, x, inference_params=None, **kwargs):
        seqlen_offset = 0 if inference_params is None else inference_params.seqlen_offset
        qkv = self.Wqkv(x)
        q = qkv[..., : self.num_heads * self.head_dim]
        kv = qkv[..., self.num_heads * self.head_dim :]
        q = rearrange(q, "... (h d) -> ... h d", d=self.head_dim)
        kv = rearrange(kv, "... (two hkv d) -> ... two hkv d", two=2, d=self.head_dim)
        k, v = kv[..., 0, :, :], kv[..., 1, :, :]
        if self.rotary_emb_dim > 0:
            q, k = self.rotary_emb(q, k, seqlen_offset=seqlen_offset)
        if inference_params is not None:
            cache = inference_params.key_value_memory_dict
            if self.layer_idx in cache and seqlen_offset > 0:
                pk, pv = cache[self.layer_idx]
                k, v = torch.cat([pk, k], dim=1), torch.cat([pv, v], dim=1)
            cache[self.layer_idx] = (k, v)
        k = repeat(k, "b s h d -> b s (h g) d", g=self.num_heads // self.num_heads_kv)
        v = repeat(v, "b s h d -> b s (h g) d", g=self.num_heads // self.num_heads_kv)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # b h s d
        scale = self.softmax_scale or 1.0 / math.sqrt(self.head_dim)
        if q.shape[2] == k.shape[2]:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal, scale=scale)
        else:  # decoding: queries are the last rows of the key range
            sq, sk = q.shape[2], k.shape[2]
            mask = torch.ones(sq, sk, dtype=torch.bool).tril(diagonal=sk - sq)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        o = rearrange(o.transpose(1, 2), "b s h d -> b s (h d)")
        return self.out_proj(o)
