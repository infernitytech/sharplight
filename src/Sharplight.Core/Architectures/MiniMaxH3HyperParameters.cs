using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>Hyper-parameters of the MiniMax H3 audio-video transformer (canonical metadata <c>{architecture}.transformer.*</c>).</summary>
internal sealed record MiniMaxH3HyperParameters
{
    /// <summary>Width of the residual stream.</summary>
    public required int HiddenSize { get; init; }

    /// <summary>Transformer blocks.</summary>
    public required int Layers { get; init; }

    /// <summary>Token refiner blocks over the text rows.</summary>
    public required int RefinerLayers { get; init; }

    /// <summary>Attention heads; heads × <see cref="HeadDim"/> is wider than <see cref="HiddenSize"/>.</summary>
    public required int HeadCount { get; init; }

    /// <summary>Channels per attention head.</summary>
    public required int HeadDim { get; init; }

    /// <summary>Inner width of the SwiGLU feed-forwards.</summary>
    public required int FfnDim { get; init; }

    /// <summary>Channels of the video latents.</summary>
    public required int LatentChannels { get; init; }

    /// <summary>Channels of the audio latents.</summary>
    public required int AudioChannels { get; init; }

    /// <summary>Width of the text conditioning.</summary>
    public required int TextDim { get; init; }

    /// <summary>Width of the time embedding every AdaLN projection reads.</summary>
    public required int TimeEmbedDim { get; init; }

    /// <summary>Channels of the sinusoidal timestep embedding (the time-embedder form).</summary>
    public required int FrequencyDim { get; init; }

    /// <summary>
    /// Grid points of the time-embedding curve table (<c>adaln_t_table</c>) of the pruned form, which replaces the time embedder and the
    /// full-width AdaLN projections by a small basis of the embedding curve; 0 for the form with a time embedder.
    /// </summary>
    public required int CurveGrid { get; init; }

    /// <summary>Rotary frequencies per position axis; 2 · 3 · this many of the head channels rotate.</summary>
    public required int RopeFrequencies { get; init; }

    /// <summary>Base of the rotary frequency series.</summary>
    public required float RopeTheta { get; init; }

    /// <summary>Epsilon of the block norms.</summary>
    public required float NormEps { get; init; }

    /// <summary>Epsilon of the per-head query / key norms.</summary>
    public required float QkNormEps { get; init; }

    /// <summary>Epsilon of the token refiner's output norm and of the final norm.</summary>
    public required float FinalNormEps { get; init; }

    /// <summary>Spatial patch edge (the temporal patch is 1).</summary>
    public int PatchSize => 2;

    /// <summary>Features of one video row: a 1×2×2 latent patch.</summary>
    public int PatchDim => LatentChannels * PatchSize * PatchSize;

    /// <summary>Width of the attention projections.</summary>
    public int InnerDim => HeadCount * HeadDim;

    /// <summary>Reads the hyper-parameters.</summary>
    /// <param name="source">The model source.</param>
    /// <param name="prefix">The architecture's metadata prefix (<c>minimax_h3.</c>).</param>
    public static MiniMaxH3HyperParameters Read(ModelSource source, string prefix)
    {
        string p = prefix + "transformer.";
        return new MiniMaxH3HyperParameters
        {
            HiddenSize = source.Get<int>(p + "hidden_size"),
            Layers = source.Get<int>(p + "layer_count"),
            RefinerLayers = source.Get<int>(p + "refiner_layer_count"),
            HeadCount = source.Get<int>(p + "head_count"),
            HeadDim = source.Get<int>(p + "head_dim"),
            FfnDim = source.Get<int>(p + "ffn_dim"),
            LatentChannels = source.Get(p + "latent_channels", 24),
            AudioChannels = source.Get(p + "audio_channels", 32),
            TextDim = source.Get<int>(p + "text_dim"),
            TimeEmbedDim = source.Get<int>(p + "time_embed_dim"),
            FrequencyDim = source.Get(p + "freq_dim", 256),
            CurveGrid = source.Get(p + "curve_grid", 0),
            RopeFrequencies = source.Get(p + "rope_frequencies", 16),
            RopeTheta = source.Get(p + "rope_theta", 10000f),
            NormEps = source.Get(p + "norm_eps", 1e-5f),
            QkNormEps = source.Get(p + "qk_norm_eps", 1e-5f),
            FinalNormEps = source.Get(p + "final_norm_eps", 1e-5f),
        };
    }
}
