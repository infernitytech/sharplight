using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// openbmb's MiniCPM-o audio GGUF (<c>MiniCPM-o-4_5-gguf/audio/MiniCPM-o-4_5-audio-F16.gguf</c>, written by their llama.cpp-omni fork:
/// <c>general.architecture</c> <c>whisper</c>, unprefixed keys <c>encoder_layers</c> / <c>d_model</c> / <c>encoder_attention_heads</c> /
/// <c>audio_pool_step</c> / <c>n_mel</c>, the mel filter bank in the key <c>filters</c>, openai-whisper tensor names <c>encoder.*</c> plus
/// <c>audio_projector.linear{1,2}</c>) → the canonical <see cref="Architectures.AudioTowerParameters.PooledWhisper"/> tower under <c>decoder.audio.*</c>
/// and <c>audio.*</c>. Reached through <see cref="WhisperGgufMapping"/>'s <see cref="IGgufArchitectureMapping.ForLayout"/> (whisper.cpp files share the
/// architecture name). A projector file: it belongs next to the MiniCPM-o language model and is run on its own by <c>PooledWhisperAudioEncoder</c>.
/// </summary>
internal sealed class MiniCpmoAudioGgufMapping : IGgufArchitectureMapping
{
    private const string Prefix = "decoder.audio.";

    /// <summary>The attention chunk of openbmb's <c>get_audio_embedding</c>: <c>config.audio_chunk_length</c> 1 s = 50 rows after the stride-2 convolution.</summary>
    private const int ChunkRows = 50;

    /// <summary>The whole mapping, shared.</summary>
    public static readonly MiniCpmoAudioGgufMapping Instance = new();

    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["whisper"];

    /// <inheritdoc/>
    public string Architecture => "decoder";

    /// <inheritdoc/>
    public bool IsProjector => true;

    /// <summary>Whether a <c>whisper</c> file has this layout (the projector tensors next to openai-whisper encoder names).</summary>
    /// <param name="g">The metadata view.</param>
    public static bool Matches(GgufMetadataView g) => g.Tensor("audio_projector.linear1.weight") is not null && g.Tensor("encoder.conv1.weight") is not null;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView g)
    {
        foreach (string key in new[] { "encoder_layers", "d_model", "encoder_attention_heads", "n_mel" })
        {
            if (!g.All.ContainsKey(key))
            {
                yield return $"The MiniCPM-o audio GGUF lacks '{key}'.";
            }
        }

        if (Filters(g) is not { } filters || filters.Length != Int(g, "n_mel", 80) * Int(g, "n_fft", 201))
        {
            yield return "The MiniCPM-o audio GGUF has no mel filter bank 'filters' of n_mel x n_fft values.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g) => new Dictionary<string, object>(StringComparer.Ordinal)
    {
        [Prefix + "tower"] = Architectures.AudioTowerParameters.PooledWhisper,
        [Prefix + "layer_count"] = Int(g, "encoder_layers", 0),
        [Prefix + "hidden_size"] = Int(g, "d_model", 0),
        [Prefix + "head_count"] = Int(g, "encoder_attention_heads", 0),
        [Prefix + "activation"] = "relu",
        [Prefix + "mel_bins"] = Int(g, "n_mel", 80),
        [Prefix + "window_frames"] = 3000,
        [Prefix + "pool_step"] = Int(g, "audio_pool_step", 5),
        [Prefix + "attention_chunk_rows"] = ChunkRows,
        [Prefix + "sample_rate"] = 16000,
        [Prefix + "fft_size"] = 2 * (Int(g, "n_fft", 201) - 1),
        [Prefix + "hop_length"] = 160,
        [Prefix + "chunk_samples"] = 480000,
    };

    /// <inheritdoc/>
    public string? MapWeightName(string ggufName, GgufMetadataView g)
    {
        const string Projector = "audio_projector.linear";
        if (ggufName.StartsWith(Projector, StringComparison.Ordinal))
        {
            return "audio.projector." + ggufName[Projector.Length..];
        }

        if (ggufName == "encoder.positional_embedding")
        {
            return "audio.position_embedding.weight";
        }

        string[] parts = ggufName.Split('.');
        if (parts.Length < 3 || parts[0] != "encoder")
        {
            return null;
        }

        string kind = parts[^1];
        string? module = parts[1] switch
        {
            "conv1" when parts.Length == 3 => "conv.0",
            "conv2" when parts.Length == 3 => "conv.1",
            "ln_post" when parts.Length == 3 => "output_norm",
            "blocks" when parts.Length >= 5 => string.Join('.', parts[3..^1]) switch
            {
                "attn_ln" => $"layers.{parts[2]}.input_norm",
                "attn.query" => $"layers.{parts[2]}.attention.q",
                "attn.key" => $"layers.{parts[2]}.attention.k",
                "attn.value" => $"layers.{parts[2]}.attention.v",
                "attn.out" => $"layers.{parts[2]}.attention.o",
                "mlp_ln" => $"layers.{parts[2]}.post_attention_norm",
                "mlp.0" => $"layers.{parts[2]}.mlp.up",
                "mlp.2" => $"layers.{parts[2]}.mlp.down",
                _ => null,
            },
            _ => null,
        };
        return module is null ? null : $"audio.{module}.{kind}";
    }

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g)
    {
        // The convolution biases are stored [O, 1].
        if (weight.Name.EndsWith(".bias", StringComparison.Ordinal) && weight.Shape.Rank == 2 && weight.Shape[1].Fixed == 1)
        {
            return weight.As(weight.Name, new Shape(weight.Shape[0].Fixed));
        }

        return weight;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, IWeightSource> SyntheticAttachments(GgufMetadataView g)
    {
        var filters = Filters(g);
        return filters is null
            ? new Dictionary<string, IWeightSource>()
            : new Dictionary<string, IWeightSource>(StringComparer.Ordinal)
            {
                [Architectures.SpeechRecognitionDescription.MelFiltersAttachment] = new MemoryWeightSource(() => MemoryMarshal.AsBytes(filters.AsSpan()).ToArray()),
            };
    }

    private static float[]? Filters(GgufMetadataView g) => g.All.GetValueOrDefault("filters") switch
    {
        float[] f => f,
        double[] d => [.. d.Select(v => (float)v)],
        _ => null,
    };

    private static int Int(GgufMetadataView g, string key, int fallback)
        => g.All.TryGetValue(key, out var v) ? Convert.ToInt32(v, CultureInfo.InvariantCulture) : fallback;
}
