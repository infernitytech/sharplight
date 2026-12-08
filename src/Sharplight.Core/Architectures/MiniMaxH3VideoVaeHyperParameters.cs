using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// Hyper-parameters of the MiniMax H3 video VAE (diffusers <c>AutoencoderKLMiniMaxH3</c>), read from <c>minimax_h3.vae.*</c>: a causal 3-D CNN
/// encoder and a non-causal ViT decoder (<see cref="MiniMaxH3VideoVaeGraphBuilder"/>), with the clip / tile geometry the host side
/// (<see cref="MiniMaxH3VideoVae"/>) chunks videos by.
/// </summary>
internal sealed record MiniMaxH3VideoVaeHyperParameters
{
    /// <summary>The metadata key prefix after the architecture prefix.</summary>
    public const string Key = "vae.";

    /// <summary>Latent channels (24).</summary>
    public required int LatentChannels { get; init; }

    /// <summary>Encoder channels per level.</summary>
    public required int[] BlockChannels { get; init; }

    /// <summary>Residual blocks per encoder level.</summary>
    public required int LayersPerBlock { get; init; }

    /// <summary>Spatial stride of each level's downsampling (1: no spatial downsampling).</summary>
    public required int[] SpatialFactors { get; init; }

    /// <summary>Temporal stride of each level's downsampling (1: no temporal downsampling).</summary>
    public required int[] TemporalFactors { get; init; }

    /// <summary>Group norm groups of the encoder.</summary>
    public required int Groups { get; init; }

    /// <summary>Group norm epsilon of the encoder.</summary>
    public required float NormEps { get; init; }

    /// <summary>Decoder transformer blocks.</summary>
    public required int DecoderLayers { get; init; }

    /// <summary>Decoder attention heads.</summary>
    public required int DecoderHeads { get; init; }

    /// <summary>Decoder head width.</summary>
    public required int DecoderHeadDim { get; init; }

    /// <summary>Learned register tokens appended to the decoder's tokens (a zero token follows them).</summary>
    public required int RegisterTokens { get; init; }

    /// <summary>Hidden width of the decoder's SwiGLU feed-forward.</summary>
    public required int DecoderFfnDim { get; init; }

    /// <summary>Rotary base of the decoder.</summary>
    public required float RopeTheta { get; init; }

    /// <summary>Rotary frequencies per position axis (t, h, w): 6 · F head channels are rotated.</summary>
    public required int RopeFrequencies { get; init; }

    /// <summary>Norm epsilon of the decoder.</summary>
    public required float DecoderNormEps { get; init; }

    /// <summary>Pixel frames the encoder encodes at a time (17).</summary>
    public required int ClipLength { get; init; }

    /// <summary>Trailing latent frames dropped after encoding a video (3).</summary>
    public required int TokenDrop { get; init; }

    /// <summary>Per-channel latent mean (the transformer works on (latent − mean) / std).</summary>
    public required float[] LatentsMean { get; init; }

    /// <summary>Per-channel latent standard deviation.</summary>
    public required float[] LatentsStd { get; init; }

    /// <summary>Spatial tile size in pixels (256; the released model encodes and decodes in blended tiles).</summary>
    public required int TileSize { get; init; }

    /// <summary>Minimum overlap of neighbouring tiles in pixels (64).</summary>
    public required int TileOverlap { get; init; }

    /// <summary>Pixels per latent pixel (the product of the spatial factors, 16).</summary>
    public int SpatialDownscale => SpatialFactors.Aggregate(1, (a, b) => a * b);

    /// <summary>Pixel frames per latent frame (the product of the temporal factors, 4).</summary>
    public int TemporalDownscale => TemporalFactors.Aggregate(1, (a, b) => a * b);

    /// <summary>Width of the decoder's tokens.</summary>
    public int DecoderDim => DecoderHeads * DecoderHeadDim;

    /// <summary>Whether the source has the VAE (its metadata).</summary>
    /// <param name="source">The canonical source.</param>
    /// <param name="prefix">The architecture prefix (<c>minimax_h3.</c>).</param>
    public static bool Present(ModelSource source, string prefix) => source.Has(prefix + Key + "latent_channels");

    /// <summary>Reads the keys from a built model's source metadata (what a generator holds).</summary>
    /// <param name="definition">The model definition.</param>
    public static MiniMaxH3VideoVaeHyperParameters Read(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        var source = new ModelSource
        {
            Format = "",
            Architecture = definition.Architecture,
            Metadata = definition.SourceMetadata,
            Weights = new Dictionary<string, WeightInfo>(),
        };
        return Read(source, MiniMaxH3Adapter.Architecture + ".");
    }

    /// <summary>Reads the keys.</summary>
    /// <param name="source">The canonical source.</param>
    /// <param name="prefix">The architecture prefix (<c>minimax_h3.</c>).</param>
    public static MiniMaxH3VideoVaeHyperParameters Read(ModelSource source, string prefix)
    {
        string p = prefix + Key;
        int latent = source.Get<int>(p + "latent_channels");
        return new MiniMaxH3VideoVaeHyperParameters
        {
            LatentChannels = latent,
            BlockChannels = source.Get<int[]>(p + "block_channels"),
            LayersPerBlock = source.Get(p + "layers_per_block", 2),
            SpatialFactors = source.Get<int[]>(p + "spatial_factors", [2, 2, 2, 2, 1, 1]),
            TemporalFactors = source.Get<int[]>(p + "temporal_factors", [1, 2, 2, 1, 1, 1]),
            Groups = source.Get(p + "groups", 32),
            NormEps = source.Get(p + "norm_eps", 1e-6f),
            DecoderLayers = source.Get<int>(p + "decoder_layers"),
            DecoderHeads = source.Get<int>(p + "decoder_heads"),
            DecoderHeadDim = source.Get(p + "decoder_head_dim", 64),
            RegisterTokens = source.Get(p + "register_tokens", 4),
            DecoderFfnDim = source.Get<int>(p + "decoder_ffn_dim"),
            RopeTheta = source.Get(p + "rope_theta", 100f),
            RopeFrequencies = source.Get<int>(p + "rope_frequencies"),
            DecoderNormEps = source.Get(p + "decoder_norm_eps", 1e-5f),
            ClipLength = source.Get(p + "clip_length", 17),
            TokenDrop = source.Get(p + "token_drop", 3),
            LatentsMean = source.Get(p + "latents_mean", new float[latent]),
            LatentsStd = source.Get(p + "latents_std", Enumerable.Repeat(1f, latent).ToArray()),
            TileSize = source.Get(p + "tile_size", 256),
            TileOverlap = source.Get(p + "tile_overlap", 64),
        };
    }
}
