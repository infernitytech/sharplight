using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The hyper-parameters of a FLUX.1 ControlNet (canonical keys <c>controlnet.flux.*</c>, weights <c>controlnet.*</c>): a copy of the FLUX
/// transformer's embedders and of its first dual- and single-stream blocks (<c>controlnet.img_in</c>, <c>controlnet.txt_in</c>,
/// <c>controlnet.time_in|guidance_in|vector_in.*</c>, <c>controlnet.double.{i}.*</c>, <c>controlnet.single.{i}.*</c>, named as the
/// transformer's), the projection of the control image's packed VAE latents added to its image tokens (<c>controlnet.control_in</c>) and one
/// residual projection per block (<c>controlnet.blocks.{i}</c>, <c>controlnet.single_blocks.{i}</c>). Width, heads and RoPE axes are the
/// transformer's.
/// </summary>
internal sealed record FluxControlNetHyperParameters
{
    /// <summary>Metadata key of the dual-stream block count.</summary>
    public const string DoubleLayersKey = ControlNetHyperParameters.Prefix + "flux.double_layers";

    /// <summary>Metadata key of the single-stream block count.</summary>
    public const string SingleLayersKey = ControlNetHyperParameters.Prefix + "flux.single_layers";

    /// <summary>The canonical weight prefix.</summary>
    public const string WeightPrefix = ControlNetHyperParameters.WeightPrefix;

    /// <summary>Dual-stream blocks.</summary>
    public required int DoubleLayers { get; init; }

    /// <summary>Single-stream blocks.</summary>
    public required int SingleLayers { get; init; }

    /// <summary>Whether a source holds a FLUX ControlNet.</summary>
    /// <param name="source">The canonical source.</param>
    public static bool IsPresent(ModelSource source) => source.Has(DoubleLayersKey);

    /// <summary>Reads the keys under <c>controlnet.flux.</c>.</summary>
    /// <param name="source">The canonical source.</param>
    public static FluxControlNetHyperParameters Read(ModelSource source)
        => new() { DoubleLayers = source.Get(DoubleLayersKey, 0), SingleLayers = source.Get(SingleLayersKey, 0) };
}
