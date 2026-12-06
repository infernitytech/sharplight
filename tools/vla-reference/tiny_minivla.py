"""The tiny Qwen2.5 of mk_tiny_minivla.py (issue #1911): openvla-mini builds its language model from Qwen/Qwen2.5-0.5B's config, which this patch
replaces by a two-layer Qwen2 with the real vocabulary (head size 64 as Qwen2.5-0.5B, grouped-query attention with one KV head)."""
import transformers
from transformers import Qwen2Config

TINY = dict(hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, vocab_size=151936,
            max_position_embeddings=32768, rope_theta=1000000.0, rms_norm_eps=1e-6, tie_word_embeddings=True, use_sliding_window=False,
            sliding_window=32768, bos_token_id=151643, eos_token_id=151643)


def patch_qwen_config(model_dir=None):
    original = transformers.AutoConfig.from_pretrained

    def tiny(name, *args, **kwargs):
        if str(name).startswith("Qwen/Qwen2.5"):
            return Qwen2Config(**TINY)
        return original(name, *args, **kwargs)

    transformers.AutoConfig.from_pretrained = tiny
