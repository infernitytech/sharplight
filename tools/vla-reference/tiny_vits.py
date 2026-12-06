"""The tiny timm towers of mk_tiny_openvla.py (issue #29), created under the real timm ids so that the remote code builds them."""
from timm.models.vision_transformer import VisionTransformer


def tiny(name, pretrained=False, num_classes=0, img_size=224, act_layer=None, **kwargs):
    if "dinov2" in name:
        return VisionTransformer(img_size=img_size, patch_size=14, embed_dim=128, depth=3, num_heads=2, init_values=1e-5, reg_tokens=4,
                                 no_embed_class=True, num_classes=num_classes, act_layer=act_layer)
    if "siglip" in name:
        return VisionTransformer(img_size=img_size, patch_size=14, embed_dim=144, depth=3, num_heads=2, mlp_ratio=3.7362, class_token=False,
                                 global_pool="map", num_classes=num_classes, act_layer=act_layer)
    raise ValueError(name)
