using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>Hyper-parameters of a CogVideoX transformer, read from <c>cogvideox.transformer.*</c>.</summary>
internal sealed record CogVideoXHyperParameters
{
    /// <summary>Latent channels of the input (twice <see cref="OutChannels"/> for image-to-video: the encoded start image appended).</summary>
    public required int LatentChannels { get; init; }

    /// <summary>Latent channels of the prediction.</summary>
    public required int OutChannels { get; init; }

    /// <summary>Latent frames per token (2 for CogVideoX 1.5: the latent frames must be a multiple of it).</summary>
    public required int TemporalPatchSize { get; init; }

    /// <summary>Width of the offset embedding added to the time embedding (CogVideoX1.5-5B-I2V; 0: none).</summary>
    public required int OffsetDim { get; init; }

    /// <summary>
    /// A learned position table <c>patch_embed.pos_embedding</c> [1, text + tokens, D] over the joint sequence (CogVideoX-5b-I2V), used at
    /// the sample size and frame count; other frame counts take the sinusoidal table as diffusers does.
    /// </summary>
    public required bool LearnedPositions { get; init; }

    /// <summary>Text rows of the learned position table.</summary>
    public required int MaxTextLength { get; init; }

    /// <summary>Video frames the position tables were built for (latent frames (n − 1) / 4 + 1).</summary>
    public required int SampleFrames { get; init; }

    /// <summary>Temporal compression of the VAE (video frames per latent frame).</summary>
    public required int TemporalCompression { get; init; }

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

    /// <summary>Latent frames the denoiser runs for a video of <paramref name="latentFrames"/> latent frames: rounded up to whole temporal patches.</summary>
    /// <param name="latentFrames">Latent frames of the video.</param>
    public long DenoiseFrames(long latentFrames) => (latentFrames + TemporalPatchSize - 1) / TemporalPatchSize * TemporalPatchSize;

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
            OutChannels = source.Get(p + "out_channels", source.Get<int>(p + "latent_channels")),
            TemporalPatchSize = source.Get(p + "temporal_patch_size", 1),
            OffsetDim = source.Get(p + "ofs_dim", 0),
            LearnedPositions = source.Get(p + "learned_positions", false),
            MaxTextLength = source.Get(p + "max_text_length", 226),
            SampleFrames = source.Get(p + "sample_frames", 49),
            TemporalCompression = source.Get(p + "temporal_compression", 4),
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
