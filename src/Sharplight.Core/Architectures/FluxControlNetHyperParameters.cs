using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The hyper-parameters of a FLUX.1 ControlNet (canonical keys <c>controlnet.flux.*</c>, weights <c>controlnet.*</c>; the second and later
/// ControlNets of a multi-ControlNet set under <c>controlnet2.</c>, <c>controlnet3.</c>, ..., see <see cref="ControlNetHyperParameters.PrefixOf"/>):
/// a copy of the FLUX transformer's embedders and of its first dual- and single-stream blocks (<c>controlnet.img_in</c>, <c>controlnet.txt_in</c>,
/// <c>controlnet.time_in|guidance_in|vector_in.*</c>, <c>controlnet.double.{i}.*</c>, <c>controlnet.single.{i}.*</c>, named as the
/// transformer's), the projection of the control image's packed VAE latents added to its image tokens (<c>controlnet.control_in</c>) and one
/// residual projection per block (<c>controlnet.blocks.{i}</c>, <c>controlnet.single_blocks.{i}</c>). Width, heads and RoPE axes are the
/// transformer's. Union ControlNets add the control-mode embeddings (<c>controlnet.mode_embedding.weight</c> [modes, D], key
/// <c>controlnet.flux.modes</c>); XLabs ControlNets take the control image's pixels through a hint block
/// (<c>controlnet.condition_embedding.{input_conv, blocks.{i}, output_conv}</c>, key <c>controlnet.flux.hint</c>) whose packed output
/// <c>controlnet.control_in</c> projects.
/// </summary>
internal sealed record FluxControlNetHyperParameters
{
    /// <summary>Metadata key of the first ControlNet's dual-stream block count.</summary>
    public const string DoubleLayersKey = ControlNetHyperParameters.Prefix + DoubleLayersSuffix;

    /// <summary>Metadata key of the first ControlNet's single-stream block count.</summary>
    public const string SingleLayersKey = ControlNetHyperParameters.Prefix + SingleLayersSuffix;

    private const string DoubleLayersSuffix = "flux.double_layers";
    private const string SingleLayersSuffix = "flux.single_layers";
    private const string ModesSuffix = "flux.modes";
    private const string HintSuffix = "flux.hint";

    /// <summary>The ControlNet's weight (and metadata) prefix: <c>controlnet.</c>, <c>controlnet2.</c>, ...</summary>
    public string WeightPrefix { get; init; } = ControlNetHyperParameters.WeightPrefix;

    /// <summary>Dual-stream blocks.</summary>
    public required int DoubleLayers { get; init; }

    /// <summary>Single-stream blocks.</summary>
    public required int SingleLayers { get; init; }

    /// <summary>Control modes of a union ControlNet (rows of <c>mode_embedding</c>), 0 for single-mode ControlNets.</summary>
    public int Modes { get; init; }

    /// <summary>Whether the ControlNet takes the control image's pixels through a hint block (XLabs) instead of its VAE latents.</summary>
    public bool Hint { get; init; }

    /// <summary>Whether a source holds a FLUX ControlNet.</summary>
    /// <param name="source">The canonical source.</param>
    public static bool IsPresent(ModelSource source) => source.Has(DoubleLayersKey);

    /// <summary>Reads the first ControlNet's keys (under <c>controlnet.flux.</c>).</summary>
    /// <param name="source">The canonical source.</param>
    public static FluxControlNetHyperParameters Read(ModelSource source) => Read(source, ControlNetHyperParameters.Prefix);

    /// <summary>Reads every ControlNet of the source, in role order (<c>controlnet</c>, <c>controlnet:2</c>, ...).</summary>
    /// <param name="source">The canonical source.</param>
    public static IReadOnlyList<FluxControlNetHyperParameters> ReadAll(ModelSource source)
    {
        var nets = new List<FluxControlNetHyperParameters>();
        while (source.Has(ControlNetHyperParameters.PrefixOf(nets.Count) + DoubleLayersSuffix))
        {
            nets.Add(Read(source, ControlNetHyperParameters.PrefixOf(nets.Count)));
        }

        return nets;
    }

    private static FluxControlNetHyperParameters Read(ModelSource source, string prefix)
        => new()
        {
            WeightPrefix = prefix,
            DoubleLayers = source.Get(prefix + DoubleLayersSuffix, 0),
            SingleLayers = source.Get(prefix + SingleLayersSuffix, 0),
            Modes = source.Get(prefix + ModesSuffix, 0),
            Hint = source.Get(prefix + HintSuffix, false),
        };
}
