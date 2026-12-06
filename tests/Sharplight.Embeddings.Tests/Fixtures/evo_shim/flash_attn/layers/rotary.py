"""CPU shim of flash_attn.layers.rotary.RotaryEmbedding (flash-attn 2.x semantics, non-interleaved / GPT-NeoX rotate-half, no xpos scale)."""
import torch
from einops import rearrange


def rotate_half(x, interleaved=False):
    if not interleaved:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return rearrange(torch.stack((-x2, x1), dim=-1), "... d two -> ... (d two)", two=2)


def apply_rotary_emb_torch(x, cos, sin, interleaved=False):
    """x: (batch, seqlen, nheads, headdim); cos, sin: (seqlen, rotary_dim / 2). Rotates the first rotary_dim channels."""
    ro_dim = cos.shape[-1] * 2
    assert ro_dim <= x.shape[-1]
    cos = repeat_half(cos, interleaved)
    sin = repeat_half(sin, interleaved)
    return torch.cat(
        [x[..., :ro_dim] * cos + rotate_half(x[..., :ro_dim], interleaved) * sin, x[..., ro_dim:]], dim=-1
    )


def repeat_half(c, interleaved):
    c = c[:, None, :]  # (seqlen, 1, d/2)
    if not interleaved:
        return torch.cat([c, c], dim=-1)
    return rearrange(torch.stack([c, c], dim=-1), "... d two -> ... (d two)", two=2)


class RotaryEmbedding(torch.nn.Module):
    def __init__(self, dim, base=10000.0, interleaved=False, scale_base=None, pos_idx_in_fp32=True, device=None):
        super().__init__()
        self.dim = dim
        self.base = float(base)
        self.pos_idx_in_fp32 = pos_idx_in_fp32
        inv_freq = self._compute_inv_freq(device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.interleaved = interleaved
        self.scale_base = scale_base
        scale = (
            (torch.arange(0, dim, 2, device=device, dtype=torch.float32) + 0.4 * dim) / (1.4 * dim)
            if scale_base is not None
            else None
        )
        self.register_buffer("scale", scale, persistent=False)
        self._seq_len_cached = 0
        self._cos_cached = None
        self._sin_cached = None
        self._cos_k_cached = None
        self._sin_k_cached = None

    def _compute_inv_freq(self, device=None):
        return 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim))

    def _update_cos_sin_cache(self, seqlen, device=None, dtype=None):
        if (
            seqlen > self._seq_len_cached
            or self._cos_cached is None
            or self._cos_cached.device != device
            or self._cos_cached.dtype != dtype
        ):
            self._seq_len_cached = seqlen
            if self.pos_idx_in_fp32:
                t = torch.arange(seqlen, device=device, dtype=torch.float32)
                inv_freq = self.inv_freq if self.inv_freq.dtype == torch.float32 else self._compute_inv_freq(device=device)
            else:
                t = torch.arange(seqlen, device=device, dtype=self.inv_freq.dtype)
                inv_freq = self.inv_freq
            freqs = torch.outer(t, inv_freq)
            assert self.scale is None, "xpos scale not supported by the shim"
            self._cos_cached = torch.cos(freqs).to(dtype)
            self._sin_cached = torch.sin(freqs).to(dtype)

    def forward(self, q, k, seqlen_offset=0):
        """q, k: (batch, seqlen, nheads, headdim). Returns rotated (q, k); positions seqlen_offset .. seqlen_offset+seqlen-1."""
        seqlen = q.shape[1]
        self._update_cos_sin_cache(seqlen + seqlen_offset, device=q.device, dtype=q.dtype)
        cos = self._cos_cached[seqlen_offset : seqlen_offset + seqlen]
        sin = self._sin_cached[seqlen_offset : seqlen_offset + seqlen]
        return (
            apply_rotary_emb_torch(q, cos, sin, self.interleaved),
            apply_rotary_emb_torch(k, cos, sin, self.interleaved),
        )
