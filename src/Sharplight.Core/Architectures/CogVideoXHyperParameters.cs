using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>Hyper-parameters of a CogVideoX transformer, read from <c>cogvideox.transformer.*</c>.</summary>
internal sealed record CogVideoXHyperParameters
{
    /// <summary>Latent channels of the input and the prediction.</summary>
    public required int LatentChannels { get; init; }

    /// <summary>Model width.</summary>
    public required int HiddenSize { get; init; }

    /// <summary>Attention heads.</summary>
    public required int HeadCount { get; init; }

    /// <summary>Transformer blocks.</summary>
    public required int LayerCount { get; init; }

    /// <summary>Latent pixels per token along each spatial axis.</summary>
    public required int PatchSize { get; init; }

    /// <summary>Width of the text conditioning (the T5 hidden size).</summary>
    public required int TextDim { get; init; }

    /// <summary>Epsilon of the block norms.</summary>
    public required float NormEps { get; init; }

    /// <summary>3-D RoPE on the video tokens (CogVideoX-5B) instead of the added sinusoidal positions (2B).</summary>
    public required bool Rotary { get; init; }

    /// <summary>Latent width and height of the RoPE base grid.</summary>
    public required int SampleWidth { get; init; }

    /// <summary>Latent height of the RoPE base grid.</summary>
    public required int SampleHeight { get; init; }

    /// <summary>Spatial divisor of the sinusoidal positions.</summary>
    public required float SpatialInterpolationScale { get; init; }

    /// <summary>Temporal divisor of the sinusoidal positions.</summary>
    public required float TemporalInterpolationScale { get; init; }

    /// <summary>Width per head.</summary>
    public int HeadDim => HiddenSize / HeadCount;

    /// <summary>Reads the keys.</summary>
    /// <param name="source">The canonical source.</param>
    /// <param name="prefix">The architecture prefix (<c>cogvideox.</c>).</param>
    public static CogVideoXHyperParameters Read(ModelSource source, string prefix)
    {
        string p = prefix + "transformer.";
        return new CogVideoXHyperParameters
        {
            LatentChannels = source.Get<int>(p + "latent_channels"),
            HiddenSize = source.Get<int>(p + "hidden_size"),
            HeadCount = source.Get<int>(p + "head_count"),
            LayerCount = source.Get<int>(p + "layer_count"),
            PatchSize = source.Get(p + "patch_size", 2),
            TextDim = source.Get(p + "text_dim", 4096),
            NormEps = source.Get(p + "norm_eps", 1e-5f),
            Rotary = source.Get(p + "rotary", false),
            SampleWidth = source.Get(p + "sample_width", 90),
            SampleHeight = source.Get(p + "sample_height", 60),
            SpatialInterpolationScale = source.Get(p + "spatial_interpolation_scale", 1.875f),
            TemporalInterpolationScale = source.Get(p + "temporal_interpolation_scale", 1f),
        };
    }
}
