using Sharplight.Audio;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>The hyper-parameters of a MusicGen model (canonical architecture <see cref="Architecture"/>, see <see cref="MusicGenAdapter"/>).</summary>
/// <param name="TextLayers">Layers of the T5 text encoder.</param>
/// <param name="TextHidden">Width of the text encoder.</param>
/// <param name="TextHeads">Attention heads of the text encoder.</param>
/// <param name="TextHeadDim">Width per head of the text encoder.</param>
/// <param name="TextEps">RMS norm epsilon of the text encoder.</param>
/// <param name="TextBuckets">Relative position buckets of the text encoder.</param>
/// <param name="TextMaxDistance">Distance from which the last relative position bucket applies.</param>
/// <param name="TextMaxTokens">The most tokens of a prompt.</param>
/// <param name="Layers">Decoder layers.</param>
/// <param name="Hidden">Decoder width.</param>
/// <param name="Heads">Decoder attention heads.</param>
/// <param name="Codebooks">Codebooks (streams of codes the decoder predicts per step).</param>
/// <param name="Vocabulary">Codes per codebook (the start and padding code is this value).</param>
/// <param name="MaxSteps">The most decoder steps (positions of the sinusoidal table).</param>
/// <param name="Eps">LayerNorm epsilon of the decoder.</param>
/// <param name="Guidance">The default classifier-free guidance scale.</param>
/// <param name="FrameRate">Code frames per second.</param>
/// <param name="Channels">Audio channels: 1, or 2 for the stereo models (their codebooks alternate left and right, each pair shares a delay).</param>
/// <param name="ChromaBins">
/// Chroma bins of the melody models (<c>musicgen_melody</c>), 0 for the others. Melody models have no cross-attention: the conditioning rows (the projected chroma of a
/// reference melody, repeated to <paramref name="ChromaRows"/> rows, then the projected text states) are prepended to the decoder's sequence and attended causally.
/// </param>
/// <param name="ChromaRows">The conditioning rows of the chroma (<c>chroma_length</c>, 235).</param>
internal sealed record MusicGenParameters(int TextLayers, int TextHidden, int TextHeads, int TextHeadDim, float TextEps, int TextBuckets, int TextMaxDistance, int TextMaxTokens,
    int Layers, int Hidden, int Heads, int Codebooks, int Vocabulary, int MaxSteps, float Eps, float Guidance, double FrameRate, int Channels = 1, int ChromaBins = 0,
    int ChromaRows = 0)
{
    /// <summary>True for the melody models, whose conditioning is prepended to the decoder's sequence instead of cross-attended.</summary>
    public bool Prepended => ChromaBins > 0;

    /// <summary>The most conditioning rows of a melody model (chroma rows and prompt tokens), 0 for the others.</summary>
    public int ConditionRows => Prepended ? ChromaRows + TextMaxTokens : 0;

    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "musicgen";

    /// <summary>Reads the parameters of a canonical source.</summary>
    /// <param name="source">A source of architecture <see cref="Architecture"/>.</param>
    public static MusicGenParameters From(ModelSource source) => new(
        source.Arch<int>("text.layer_count"), source.Arch<int>("text.hidden_size"), source.Arch<int>("text.attention.head_count"), source.Arch<int>("text.head_dim"),
        source.Arch("text.norm_eps", 1e-6f), source.Arch<int>("text.relative_buckets"), source.Arch<int>("text.relative_max_distance"), source.Arch<int>("text.context_length"),
        source.Arch<int>("layer_count"), source.Arch<int>("hidden_size"), source.Arch<int>("attention.head_count"), source.Arch<int>("codebook_count"),
        source.Arch<int>("vocabulary"), source.Arch<int>("max_steps"), source.Arch("norm_eps", 1e-5f), source.Arch("guidance_scale", 3f), source.Arch<double>("frame_rate"), source.Arch("audio_channels", 1),
        source.Arch("chroma.bins", 0), source.Arch("chroma.rows", 0));

    /// <summary>The chroma feature extractor of a melody model.</summary>
    /// <param name="source">A source of architecture <see cref="Architecture"/> with <c>chroma.bins</c>.</param>
    public static MelodyChromaSettings Chroma(ModelSource source) => new(
        source.Arch("chroma.sample_rate", 32000), source.Arch("chroma.fft_size", 16384), source.Arch("chroma.hop_length", 4096), source.Arch("chroma.bins", 12),
        source.Arch("chroma.max_samples", 960000));

    /// <summary>The codec's parameters (canonical keys under <c>codec.</c>).</summary>
    /// <param name="source">A source of architecture <see cref="Architecture"/>.</param>
    public static EncodecParameters Codec(ModelSource source) => new(
        source.Arch<int>("codec.sample_rate"), source.Arch<int>("codec.hidden_size"), source.Arch<int>("codec.num_filters"), source.Arch<int>("codec.kernel_size"),
        source.Arch<int>("codec.last_kernel_size"), source.Arch<int>("codec.residual_kernel_size"), source.Arch<int>("codec.dilation_growth_rate"), source.Arch<int>("codec.residual_layers"),
        source.Arch<int>("codec.compress"), source.Arch<int>("codec.lstm_layers"), source.Arch<long[]>("codec.upsampling_ratios"), source.Arch<int>("codec.codebook_size"),
        source.Arch<int>("codec.codebook_dim"), source.Arch<int>("codec.codebook_count"), source.Arch<int>("codec.codebook_count"), source.Arch("codec.conv_shortcut", true),
        source.Arch("codec.causal", true));
}
