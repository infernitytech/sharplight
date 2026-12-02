using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The hyper-parameters of an SD3 / SD3.5 ControlNet (diffusers' <c>SD3ControlNetModel</c>; canonical keys <c>controlnet.sd3.*</c>, weights
/// <c>controlnet.*</c>; the second and later ControlNets of a multi-ControlNet set under <c>controlnet2.</c>, ... as
/// <see cref="ControlNetHyperParameters.PrefixOf"/> names them): a copy of the SD3 transformer's timestep and pooled-text embedders
/// (<c>controlnet.time_in|vector_in.*</c>), optionally its patch and position embedding (<c>controlnet.patch_embed</c>, <c>controlnet.pos_embed</c>;
/// without them it takes the transformer's) and text projection (<c>controlnet.txt_in</c>, with joint blocks only), its blocks
/// (<c>controlnet.joint.{i}.*</c> named as the transformer's: joint-attention blocks that all update the text stream (InstantX), or image-only
/// blocks with just <c>img_mod</c>, <c>img_attn.qkv|proj</c> and <c>img_mlp</c> (SD3.5 Large)), the patch embedding of the control latents
/// (<c>controlnet.control_in</c>) and one residual projection per block (<c>controlnet.blocks.{i}</c>).
/// </summary>
internal sealed record Sd3ControlNetHyperParameters
{
    /// <summary>Metadata key of the first ControlNet's block count.</summary>
    public const string LayersKey = ControlNetHyperParameters.Prefix + LayersSuffix;

    private const string LayersSuffix = "sd3.layers";

    /// <summary>The ControlNet's weight (and metadata) prefix: <c>controlnet.</c>, <c>controlnet2.</c>, ...</summary>
    public string WeightPrefix { get; init; } = ControlNetHyperParameters.WeightPrefix;

    /// <summary>Blocks.</summary>
    public required int Layers { get; init; }

    /// <summary>Model width.</summary>
    public required int HiddenSize { get; init; }

    /// <summary>Attention heads.</summary>
    public required int HeadCount { get; init; }

    /// <summary>Whether the blocks are joint-attention blocks over the text and image tokens (false: image-only blocks without text).</summary>
    public required bool Joint { get; init; }

    /// <summary>Side of the ControlNet's own position grid in tokens; 0 when it takes the transformer's patch and position embedding.</summary>
    public required int PositionGrid { get; init; }

    /// <summary>The first blocks with a second, image-only attention.</summary>
    public int DualAttentionLayers { get; init; }

    /// <summary>
    /// diffusers' <c>force_zeros_for_pooled_projection</c>: the ControlNet takes zeros as its pooled text embedding, and the pipeline scales the
    /// control image's VAE latents without subtracting the VAE's shift.
    /// </summary>
    public required bool ZeroPooled { get; init; }

    /// <summary>
    /// diffusers' <c>extra_conditioning_channels</c>: channels of the control input beyond the VAE latents. 1 for inpainting ControlNets
    /// (alimama-creative/SD3-Controlnet-Inpainting, <c>StableDiffusion3ControlNetInpaintingPipeline</c>): the latents of the image with the
    /// masked pixels black, then the mask at latent resolution inverted (1 = keep). Their pipeline always zeroes the pooled text and always
    /// shifts the latents, whatever <see cref="ZeroPooled"/> says.
    /// </summary>
    public int ExtraChannels { get; init; }

    /// <summary>Whether the ControlNet is an inpainting ControlNet (<see cref="ExtraChannels"/> &gt; 0).</summary>
    public bool Inpainting => ExtraChannels > 0;

    /// <summary>Width per head.</summary>
    public int HeadDim => HiddenSize / HeadCount;

    /// <summary>Whether a source holds an SD3 ControlNet.</summary>
    /// <param name="source">The canonical source.</param>
    public static bool IsPresent(ModelSource source) => source.Has(LayersKey);

    /// <summary>Reads every ControlNet of the source, in role order (<c>controlnet</c>, <c>controlnet:2</c>, ...).</summary>
    /// <param name="source">The canonical source.</param>
    public static IReadOnlyList<Sd3ControlNetHyperParameters> ReadAll(ModelSource source)
    {
        var nets = new List<Sd3ControlNetHyperParameters>();
        while (source.Has(ControlNetHyperParameters.PrefixOf(nets.Count) + LayersSuffix))
        {
            string p = ControlNetHyperParameters.PrefixOf(nets.Count);
            nets.Add(new Sd3ControlNetHyperParameters
            {
                WeightPrefix = p,
                Layers = source.Get<int>(p + LayersSuffix),
                HiddenSize = source.Get<int>(p + "sd3.hidden_size"),
                HeadCount = source.Get<int>(p + "sd3.head_count"),
                Joint = source.Get(p + "sd3.joint", true),
                PositionGrid = source.Get(p + "sd3.position_grid", 0),
                DualAttentionLayers = source.Get(p + "sd3.dual_attention_layers", 0),
                ZeroPooled = source.Get(p + "sd3.zero_pooled", true),
                ExtraChannels = source.Get(p + "sd3.extra_channels", 0),
            });
        }

        return nets;
    }
}
