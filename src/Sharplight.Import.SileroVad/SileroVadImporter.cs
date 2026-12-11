using Sharplight.Import.Onnx;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.SileroVad;

/// <summary>
/// Silero VAD importer: maps the 16 kHz weights of Silero VAD 5.x and 6.x onto the canonical <see cref="ModelSource"/> of architecture <c>silero_vad</c>
/// (the learned STFT basis, four convolution blocks, one LSTM cell and the decoder convolution). It reads every ONNX form of the silero-vad package
/// (#2873): the 16 kHz export <c>silero_vad_16k_op15.onnx</c> (weights as initializers), the 8 / 16 kHz export <c>silero_vad.onnx</c> (weights as
/// initializers or <c>Constant</c> nodes inside the branches of its sample-rate <c>If</c>; 5.1.2 and 6.x) and <c>silero_vad_op18_ifless.onnx</c>, and
/// whisper.cpp's converted <c>ggml-silero-v*.bin</c> (<see cref="SileroVadGgmlFile"/>, f16 convolutions widened to f32). GGUF files of Silero go through the
/// GGUF importer.
/// </summary>
/// <remarks>Register with <c>services.AddSileroVadImporter()</c> so that the <see cref="ModelLoader"/> opens Silero VAD files, or call <see cref="Open"/>.</remarks>
internal sealed class SileroVadImporter : IModelImporter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "silero_vad";

    private const string Basis = "stft.forward_basis_buffer";
    private const string FirstEncoder = "encoder.0.reparam_conv.weight";
    private const int SampleRate = 16000;
    private const int FftSize = 256;

    private static readonly (string From, string To)[] s_names =
    [
        (Basis, "stft.basis"),
        ("decoder.rnn.weight_ih", "rnn.weight_ih"),
        ("decoder.rnn.weight_hh", "rnn.weight_hh"),
        ("decoder.rnn.bias_ih", "rnn.bias_ih"),
        ("decoder.rnn.bias_hh", "rnn.bias_hh"),
        ("decoder.decoder.2.weight", "head.weight"),
        ("decoder.decoder.2.bias", "head.bias"),
    ];

    /// <inheritdoc/>
    public string Format => "silero-vad";

    /// <inheritdoc/>
    /// <remarks>Ranks above the generic ONNX and whisper.cpp importers, which also open the files.</remarks>
    public int Priority => 100;

    /// <inheritdoc/>
    public bool CanOpen(string path)
        => SileroVadGgmlFile.HasHeader(path) || OnnxProbe.TryProbe(path, 64 * 1024 * 1024, static source => Weights16k(source) is not null);

    /// <summary>Opens a Silero VAD ONNX file or whisper.cpp Silero VAD file.</summary>
    /// <param name="path">The file.</param>
    /// <exception cref="InvalidDataException">The file is not a Silero VAD export.</exception>
    public ModelSource Open(string path)
    {
        if (SileroVadGgmlFile.HasHeader(path))
        {
            var ggml = SileroVadGgmlFile.Open(path);
            var stored = ggml.Tensors.ToDictionary(t => t.Key.StartsWith("_model.", StringComparison.Ordinal) ? t.Key[7..] : t.Key, t => t.Value, StringComparer.Ordinal);
            return Source(path, Canonical(path, stored), ggml.FrameSamples, ggml.ContextSamples, ggml.Version, []);
        }

        var onnx = OnnxImporter.Open(path);
        try
        {
            var weights = Weights16k(onnx) ?? throw new InvalidDataException($"{path}: not a Silero VAD export (no 16 kHz {Basis} and {FirstEncoder}).");
            return Source(path, Canonical(path, weights), 512, 64, null, onnx.OwnedResources);
        }
        catch
        {
            onnx.DisposeResources();
            throw;
        }
    }

    private static ModelSource Source(string path, Dictionary<string, WeightInfo> weights, int frame, int context, string? version, IReadOnlyList<IDisposable> resources)
    {
        int encoders = weights.Keys.Count(k => k.StartsWith("encoder.", StringComparison.Ordinal) && k.EndsWith(".weight", StringComparison.Ordinal));
        string a = Architecture + ".";
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [CanonicalKeys.Architecture] = Architecture,
            [CanonicalKeys.Name] = Path.GetFileNameWithoutExtension(path),
            [a + "sample_rate"] = SampleRate,
            [a + "frame_samples"] = frame,
            [a + "context_samples"] = context,
            [a + "hop"] = (int)(weights["stft.basis"].Shape[2].Fixed / 2),
            [a + "pad"] = 64,
            [a + "hidden_size"] = (int)weights["rnn.weight_hh"].Shape[1].Fixed,
            [a + "strides"] = new long[] { 1, 2, 2, 1 }[..encoders],
        };
        if (version is not null)
        {
            metadata[a + "version"] = version;
        }

        return new ModelSource
        {
            Format = "silero-vad",
            Architecture = Architecture,
            Metadata = metadata,
            Weights = weights,
            OwnedResources = resources,
            Path = path,
        };
    }

    // Silero names (without the export's prefix) → canonical weights in f32, with the ONNX shapes the whisper.cpp converter squeezes away.
    private static Dictionary<string, WeightInfo> Canonical(string path, IReadOnlyDictionary<string, WeightInfo> stored)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        foreach (var (from, to) in s_names)
        {
            weights[to] = F32(stored.TryGetValue(from, out var w) ? w : throw new InvalidDataException($"{path}: not a Silero VAD export (no {from})."), to, null);
        }

        long hidden = weights["rnn.weight_hh"].Shape[1].Fixed;
        weights["head.weight"] = F32(weights["head.weight"], "head.weight", new Shape(1, hidden, 1));
        weights["head.bias"] = F32(weights["head.bias"], "head.bias", new Shape(1));
        for (int i = 0; stored.ContainsKey($"encoder.{i}.reparam_conv.weight"); i++)
        {
            weights[$"encoder.{i}.weight"] = F32(stored[$"encoder.{i}.reparam_conv.weight"], $"encoder.{i}.weight", null);
            weights[$"encoder.{i}.bias"] = F32(stored[$"encoder.{i}.reparam_conv.bias"], $"encoder.{i}.bias", null);
        }

        return weights;
    }

    private static WeightInfo F32(WeightInfo weight, string name, Shape? shape)
        => weight.Type == DataType.F32 ? weight.As(name, shape) : WeightValues.ToF32(weight, name, shape);

    /// <summary>
    /// The 16 kHz weights of an opened ONNX file by their Silero names, or <see langword="null"/> when it is no Silero export: the initializers and
    /// <c>Constant</c> node values of the graph and its subgraphs, grouped by the prefix before <c>stft.forward_basis_buffer</c> (<c>model.</c>,
    /// <c>16k/</c>, <c>If_0_then_branch__Inline_0__</c>, ...); the group whose basis has 256 points is the 16 kHz model.
    /// </summary>
    private static Dictionary<string, WeightInfo>? Weights16k(ModelSource source)
    {
        if (source.FormatData is not OnnxModel model)
        {
            return null;
        }

        var all = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        Collect(model.Graph, all);
        foreach (var (name, basis) in all)
        {
            if (name.EndsWith(Basis, StringComparison.Ordinal) && basis.Shape.Rank == 3 && basis.Shape[2].Fixed == FftSize)
            {
                string prefix = name[..^Basis.Length];
                if (all.ContainsKey(prefix + FirstEncoder))
                {
                    return all.Where(w => w.Key.StartsWith(prefix, StringComparison.Ordinal))
                        .ToDictionary(w => w.Key[prefix.Length..], w => w.Value, StringComparer.Ordinal);
                }
            }
        }

        return null;
    }

    private static void Collect(OnnxGraph graph, Dictionary<string, WeightInfo> weights)
    {
        foreach (var tensor in graph.Initializers)
        {
            if (OnnxImporter.ToWeight(tensor) is { } weight)
            {
                weights[tensor.Name] = weight;
            }
        }

        foreach (var node in graph.Nodes)
        {
            if (node.OpType == "Constant" && node.Outputs.Count == 1 && node.Tensor("value") is { } value
                && OnnxImporter.ToWeight(new OnnxTensor { Name = node.Outputs[0], ElemType = value.ElemType, Dims = value.Dims, Source = value.Source }) is { } constant)
            {
                weights[node.Outputs[0]] = constant;
            }

            foreach (var attribute in node.Attributes.Values)
            {
                if (attribute.G is { } subgraph)
                {
                    Collect(subgraph, weights);
                }
            }
        }
    }
}
