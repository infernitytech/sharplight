using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The hyper-parameters of a ControlNet (canonical keys <c>controlnet.*</c>, weights <c>controlnet.*</c>): a copy of the UNet's time
/// embedding, input convolution, down path and middle block (<c>controlnet.unet.*</c>, the UNet keys; weights <c>controlnet.{input_conv,
/// time_embedding, class_embedding, down, mid}.*</c> named as the UNet's), the control image's embedding (<c>controlnet.condition_embedding.
/// {input_conv, blocks.{i}, output_conv}</c>) and the zero convolutions that turn its skip features into residuals of the UNet's
/// (<c>controlnet.zero_convs.{i}</c>, <c>controlnet.mid_zero_conv</c>).
/// </summary>
internal sealed record ControlNetHyperParameters
{
    /// <summary>The metadata prefix.</summary>
    public const string Prefix = "controlnet.";

    /// <summary>The canonical weight prefix.</summary>
    public const string WeightPrefix = "controlnet.";

    /// <summary>
    /// The weight and metadata prefix of ControlNet <paramref name="index"/> of a multi-ControlNet set: <c>controlnet.</c> for the first (role
    /// <c>controlnet</c>), <c>controlnet{index + 1}.</c> for the others (roles <c>controlnet:2</c>, <c>controlnet:3</c>, ...).
    /// </summary>
    /// <param name="index">The ControlNet's index (0 = the first).</param>
    public static string PrefixOf(int index) => index == 0 ? Prefix : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"controlnet{index + 1}.");

    /// <summary>The copied UNet half.</summary>
    public required UNetHyperParameters UNet { get; init; }

    /// <summary>Channels of the control image (3).</summary>
    public required int ConditionChannels { get; init; }

    /// <summary>Channels of the control image's embedding levels (16, 32, 96, 256), each after the first at half the resolution.</summary>
    public required int[] ConditionEmbeddingChannels { get; init; }

    /// <summary>The ControlNet's weight (and metadata) prefix: <c>controlnet.</c>, <c>controlnet2.</c>, ... (<see cref="PrefixOf"/>).</summary>
    public string KeyPrefix { get; init; } = Prefix;

    /// <summary>Whether a source holds a ControlNet.</summary>
    /// <param name="source">The canonical source.</param>
    public static bool IsPresent(ModelSource source) => source.Has(Prefix + "unet.in_channels");

    /// <summary>Reads the keys under <c>controlnet.</c>.</summary>
    /// <param name="source">The canonical source.</param>
    public static ControlNetHyperParameters Read(ModelSource source) => Read(source, Prefix);

    /// <summary>Reads the keys of the ControlNet under <paramref name="prefix"/> (<see cref="PrefixOf"/>).</summary>
    /// <param name="source">The canonical source.</param>
    /// <param name="prefix">The ControlNet's metadata and weight prefix.</param>
    public static ControlNetHyperParameters Read(ModelSource source, string prefix)
        => new()
        {
            UNet = UNetHyperParameters.Read(source, prefix),
            ConditionChannels = source.Get(prefix + "condition_channels", 3),
            ConditionEmbeddingChannels = source.Get<int[]>(prefix + "condition_embedding_channels", [16, 32, 96, 256]),
            KeyPrefix = prefix,
        };

    /// <summary>
    /// The UNet ControlNets of a source in role order: <c>controlnet.</c>, then <c>controlnet2.</c>, ... as long as they are present (a
    /// multi-ControlNet set, diffusers' <c>MultiControlNetModel</c>); empty without one.
    /// </summary>
    /// <param name="source">The canonical source.</param>
    public static IReadOnlyList<ControlNetHyperParameters> ReadAll(ModelSource source)
    {
        var nets = new List<ControlNetHyperParameters>();
        while (source.Has(PrefixOf(nets.Count) + "unet.in_channels"))
        {
            nets.Add(Read(source, PrefixOf(nets.Count)));
        }

        return nets;
    }
}
