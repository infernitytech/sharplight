"""Tiny widths for LeRobot's PI0FastPolicy (issue #1906), patched in by mk_tiny_pi0_fast.py and by reference_pi0_fast.py when the model folder has
the `sharplight_tiny_pi0_fast` marker. The structure is the real one (PaliGemma: SigLIP tower, projector, Gemma language model); only widths and
depths shrink. LeRobot's Gemma variant table has eight heads and one key-value head, and Sharplight's importer derives the SigLIP head count from
the So400m head size (72), so the tiny model keeps both.
"""

VLM = dict(width=64, depth=2, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=16)
VISION = dict(hidden_size=144, num_hidden_layers=2, num_attention_heads=2, intermediate_size=96)


def patch():
    """Makes PI0FastPolicy build the tiny widths (call before constructing it)."""
    import lerobot.policies.pi0_fast.modeling_pi0_fast as m

    m.get_gemma_config = lambda variant: m.GemmaConfig(**VLM)
    build = m.PaliGemmaForConditionalGenerationWithPiGemma

    # PI0FastPaliGemma sets the So400m tower and the 2B projection width on the config before it builds the VLM: shrink them there.
    def paligemma(config):
        for k, v in VISION.items():
            setattr(config.vision_config, k, v)
        config.vision_config.projection_dim = VLM["width"]
        return build(config=config)

    m.PaliGemmaForConditionalGenerationWithPiGemma = paligemma
