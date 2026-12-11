using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// Silero VAD as GGUF (#2873) in the schema of transcribe.cpp (<c>handy-computer/silero-vad-v6.2-gguf</c> and the files derived from it;
/// <c>tools/audio-reference/silero_vad_gguf.py</c> writes it too): general.architecture <c>silero_vad</c>, the geometry under <c>stt.*</c> keys
/// (<c>stt.frontend.sample_rate</c> / <c>n_fft</c> / <c>hop_length</c>, <c>stt.vad.frame_samples</c>, <c>stt.silero_vad.context_samples</c> / <c>reflect_pad</c> /
/// <c>encoder_strides</c> / <c>lstm_hidden</c>), the 16 kHz weights as <c>frontend.stft_basis</c> [2·bins, n_fft], <c>enc.{i}.conv.weight</c> / <c>.bias</c>,
/// <c>lstm.{weight_ih,weight_hh,bias_ih,bias_hh}</c>, <c>head.weight</c> [hidden] and <c>head.bias</c> → canonical <c>silero_vad</c> (<c>SileroVadAdapter</c>),
/// whose basis and head keep the ONNX export's convolution shapes.
/// </summary>
internal sealed partial class SileroVadGgufMapping : IGgufArchitectureMapping
{
    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["silero_vad"];

    /// <inheritdoc/>
    public string Architecture => "silero_vad";

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        string a = Architecture + ".";
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "sample_rate"] = Int(g, "stt.frontend.sample_rate"),
            [a + "frame_samples"] = Int(g, "stt.vad.frame_samples"),
            [a + "context_samples"] = Int(g, "stt.silero_vad.context_samples"),
            [a + "hop"] = Int(g, "stt.frontend.hop_length"),
            [a + "pad"] = Int(g, "stt.silero_vad.reflect_pad"),
            [a + "hidden_size"] = Int(g, "stt.silero_vad.lstm_hidden"),
            [a + "strides"] = ((Array)Raw(g, "stt.silero_vad.encoder_strides")).Cast<object>().Select(Convert.ToInt64).ToArray(),
        };
    }

    /// <inheritdoc/>
    public string? MapWeightName(string name, GgufMetadataView g)
    {
        if (name == "frontend.stft_basis")
        {
            return "stft.basis";
        }

        if (name is "head.weight" or "head.bias")
        {
            return name;
        }

        if (name.StartsWith("lstm.", StringComparison.Ordinal))
        {
            return "rnn." + name[5..];
        }

        var encoder = EncoderName().Match(name);
        return encoder.Success ? $"encoder.{encoder.Groups[1].Value}.{encoder.Groups[2].Value}" : null;
    }

    /// <inheritdoc/>
    /// <remarks>The basis [2·bins, n_fft] and the head [hidden] get the convolution shapes [2·bins, 1, n_fft] and [1, hidden, 1] of the adapter.</remarks>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView gguf)
    {
        var shape = weight.Shape;
        return weight.Name switch
        {
            "stft.basis" when shape.Rank == 2 => weight.As(weight.Name, new Shape(shape[0], 1, shape[1])),
            "head.weight" when shape.Rank == 1 => weight.As(weight.Name, new Shape(1, shape[0], 1)),
            _ => weight,
        };
    }

    private static object Raw(GgufMetadataView g, string key)
        => g.All.TryGetValue(key, out var value) ? value : throw new InvalidDataException($"silero_vad GGUF: {key} is missing.");

    private static int Int(GgufMetadataView g, string key) => Convert.ToInt32(Raw(g, key));

    [GeneratedRegex(@"^enc\.(\d+)\.conv\.(weight|bias)$")]
    private static partial Regex EncoderName();
}
