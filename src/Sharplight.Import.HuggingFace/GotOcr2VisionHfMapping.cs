using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The image tower of GOT-OCR 2.0 (<c>vision_tower.*</c>, <c>multi_modal_projector.*</c>; with or without transformers 5's <c>model.</c> prefix,
/// which <see cref="GotOcr2HfMapping"/> strips) → the canonical SAM stage of <see cref="Vision.SamParameters"/>: the projector's
/// <c>conv_upsampler1</c> / <c>conv_upsampler2</c> are the downsampling convolutions, <c>multimodal_projector</c> the projector.
/// </summary>
internal static partial class GotOcr2VisionHfMapping
{
    [GeneratedRegex(@"^vision_tower\.layers\.(\d+)\.(.+)$")]
    private static partial Regex Layer();

    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["layer_norm1.weight"] = "input_norm.weight",
        ["layer_norm1.bias"] = "input_norm.bias",
        ["layer_norm2.weight"] = "post_attention_norm.weight",
        ["layer_norm2.bias"] = "post_attention_norm.bias",
        ["attn.qkv.weight"] = "attention.qkv.weight",
        ["attn.qkv.bias"] = "attention.qkv.bias",
        ["attn.proj.weight"] = "attention.o.weight",
        ["attn.proj.bias"] = "attention.o.bias",
        ["attn.rel_pos_h"] = "attention.rel_pos_h.weight",
        ["attn.rel_pos_w"] = "attention.rel_pos_w.weight",
        ["mlp.lin1.weight"] = "mlp.up.weight",
        ["mlp.lin1.bias"] = "mlp.up.bias",
        ["mlp.lin2.weight"] = "mlp.down.weight",
        ["mlp.lin2.bias"] = "mlp.down.bias",
    };

    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["vision_tower.patch_embed.projection.weight"] = "vision.sam.patch_embed.weight",
        ["vision_tower.patch_embed.projection.bias"] = "vision.sam.patch_embed.bias",
        ["vision_tower.neck.conv1.weight"] = "vision.sam.neck.conv1.weight",
        ["vision_tower.neck.layer_norm1.weight"] = "vision.sam.neck.norm1.weight",
        ["vision_tower.neck.layer_norm1.bias"] = "vision.sam.neck.norm1.bias",
        ["vision_tower.neck.conv2.weight"] = "vision.sam.neck.conv2.weight",
        ["vision_tower.neck.layer_norm2.weight"] = "vision.sam.neck.norm2.weight",
        ["vision_tower.neck.layer_norm2.bias"] = "vision.sam.neck.norm2.bias",
        ["multi_modal_projector.conv_upsampler1.weight"] = "vision.sam.downsample.0.weight",
        ["multi_modal_projector.conv_upsampler2.weight"] = "vision.sam.downsample.1.weight",
        ["multi_modal_projector.multimodal_projector.weight"] = "vision.projector.weight",
        ["multi_modal_projector.multimodal_projector.bias"] = "vision.projector.bias",
    };

    /// <summary>Whether a checkpoint tensor (without a leading <c>model.</c>) belongs to the image tower or its projector.</summary>
    public static bool IsTowerTensor(string name)
        => name.StartsWith("vision_tower.", StringComparison.Ordinal) || name.StartsWith("multi_modal_projector.", StringComparison.Ordinal);

    /// <summary>The canonical weight of one tower tensor; null when it is not known.</summary>
    public static WeightInfo? MapTowerTensor(string name, SafetensorsTensor t)
    {
        var w = t.ToWeightInfo();
        if (s_global.TryGetValue(name, out var canonical))
        {
            return WeightTransforms.Plain(w, canonical);
        }

        if (name == "vision_tower.pos_embed")
        {
            // [1, grid, grid, width] → [grid², width].
            return w.As("vision.sam.position_embedding.weight", new Tensors.Shape(w.Shape[1].Fixed * w.Shape[2].Fixed, w.Shape[3].Fixed));
        }

        var m = Layer().Match(name);
        return m.Success && s_layer.TryGetValue(m.Groups[2].Value, out var layerName)
            ? WeightTransforms.Plain(w, $"vision.sam.layers.{m.Groups[1].Value}.{layerName}")
            : null;
    }
}
