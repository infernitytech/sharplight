"""Tiny widths for LeRobot's PI0Policy (issue #1805), patched in by mk_tiny_pi0.py and by reference_pi0.py when the model folder has the
`sharplight_tiny_pi0` marker. The structure is the real one (PaliGemma + Gemma action expert sharing attention, SigLIP tower, the projections);
only widths and depths shrink. LeRobot hard-codes eight attention heads in the shared attention, and Sharplight's importer derives the SigLIP
head count from the So400m head size (72), so the tiny model keeps both.
"""

VLM = dict(width=64, depth=2, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=16)
EXPERT = dict(width=32, depth=2, mlp_dim=64, num_heads=8, num_kv_heads=1, head_dim=16)
VISION = dict(hidden_size=144, num_hidden_layers=2, num_attention_heads=2, intermediate_size=96)


def patch():
    """Makes PI0Policy build the tiny widths (call before constructing it)."""
    import lerobot.policies.pi0.modeling_pi0 as m

    m.get_gemma_config = lambda variant: m.GemmaConfig(**(VLM if variant == "gemma_2b" else EXPERT))
    build = m.PaliGemmaForConditionalGenerationWithPiGemma

    # PaliGemmaWithExpertModel sets the So400m tower and the 2B projection width on the config before it builds the VLM: shrink them there.
    def paligemma(config):
        for k, v in VISION.items():
            setattr(config.vision_config, k, v)
        config.vision_config.projection_dim = VLM["width"]
        return build(config=config)

    m.PaliGemmaForConditionalGenerationWithPiGemma = paligemma
