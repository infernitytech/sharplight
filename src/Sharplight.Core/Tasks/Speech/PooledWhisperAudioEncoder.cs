using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Speech;

/// <summary>
/// MiniCPM-o's audio input (<see cref="AudioTowerParameters.PooledWhisper"/>): 16 kHz samples → Whisper log-mel features of every 30-s window (each window
/// zero-padded to 30 s, as <c>process_audio_batch</c> pads it, then cut to its real frames) → <see cref="PooledWhisperAudioTowerGraph"/> per window →
/// the embedding rows that replace the prompt's audio placeholders. Built straight from a model source that holds the tower (openbmb's audio GGUF,
/// <c>MiniCpmoAudioGgufMapping</c>).
/// </summary>
internal sealed class PooledWhisperAudioEncoder : IChatAudioEncoder
{
    private readonly CompiledModel _compiled;
    private readonly LogMelSpectrogram _features;
    private readonly PooledWhisperAudioLayout _layout;
    private readonly int _windowSamples;
    private readonly int _width;

    private PooledWhisperAudioEncoder(CompiledModel compiled, LogMelSpectrogram features, PooledWhisperAudioLayout layout, int windowSamples, int width)
    {
        _compiled = compiled;
        _features = features;
        _layout = layout;
        _windowSamples = windowSamples;
        _width = width;
    }

    /// <summary>The sample rate the encoder takes.</summary>
    public int SampleRate => _features.SampleRate;

    /// <summary>The layout of the tower's inputs.</summary>
    public PooledWhisperAudioLayout Layout => _layout;

    /// <inheritdoc/>
    public int[] PlaceholderGroups(int rows) => _layout.PlaceholderGroups(rows);

    /// <summary>Compiles the tower of <paramref name="src"/>.</summary>
    /// <param name="src">A model source with a <see cref="AudioTowerParameters.PooledWhisper"/> tower and its feature-extractor keys and filter bank.</param>
    /// <param name="devices">The devices.</param>
    /// <param name="cancellationToken">Cancels the compilation.</param>
    /// <exception cref="NotSupportedException">The source has no such tower.</exception>
    public static PooledWhisperAudioEncoder Create(ModelSource src, IReadOnlyList<DeviceSlot> devices, CancellationToken cancellationToken = default)
        => Create(src, null, new PlacementOptions { Devices = devices, Compile = new CompileOptions { CancellationToken = cancellationToken } });

    /// <summary>Compiles the tower of a language model with chat audio input (the definition's <see cref="ChunkedAudioTowerGraph.AudioEncodeGraph"/>).</summary>
    /// <param name="def">The model definition (<c>DecoderAdapter</c> merged the tower's keys, filter bank and weights into it).</param>
    /// <param name="placement">
    /// Devices, fallback and compile settings (cache, disabled features, matrix precision, cancellation); the row bounds are the tower's own.
    /// </param>
    /// <exception cref="NotSupportedException">The definition has no such tower.</exception>
    public static PooledWhisperAudioEncoder Create(ModelDefinition def, PlacementOptions placement)
    {
        ArgumentNullException.ThrowIfNull(def);
        var src = new ModelSource
        {
            Format = "definition",
            Architecture = def.Architecture,
            Metadata = def.SourceMetadata,
            Weights = def.Weights,
            Attachments = def.Attachments,
        };
        return Create(src, def.Graphs.GetValueOrDefault(ChunkedAudioTowerGraph.AudioEncodeGraph), placement);
    }

    private static PooledWhisperAudioEncoder Create(ModelSource src, ComputeGraph? graph, PlacementOptions placement)
    {
        ArgumentNullException.ThrowIfNull(src);
        var p = AudioTowerParameters.From(src);
        if (p?.Tower != AudioTowerParameters.PooledWhisper)
        {
            throw new NotSupportedException($"{src.Architecture}: the source has no '{AudioTowerParameters.PooledWhisper}' audio tower.");
        }

        if (graph is null)
        {
            var weights = new Dictionary<string, WeightInfo>(src.Weights, StringComparer.Ordinal);
            foreach (var w in PooledWhisperAudioTowerGraph.DerivedWeights(p, weights.GetValueOrDefault).ToList())
            {
                weights[w.Name] = w;
            }

            graph = PooledWhisperAudioTowerGraph.Build(p, weights.GetValueOrDefault);
        }

        var compiled = CompiledModel.Compile(graph, placement with
        {
            Compile = placement.Compile with
            {
                MaxTokens = p.WindowFrames,
                ContextLength = 1,
                SymbolBounds = SymbolBounds(p),
            },
        });
        var component = SpeechRecognitionDescription.FeatureExtractor(src, p.WindowFrames);
        var filterSource = src.Attachments[SpeechRecognitionDescription.MelFiltersAttachment];
        var filters = new byte[filterSource.ByteLength];
        filterSource.Read(0, filters);
        var features = new LogMelSpectrogram(component, filters);
        int width = (int)graph.Outputs[ChunkedAudioTowerGraph.EmbeddingsOutput].Shape[1].Fixed;
        return new PooledWhisperAudioEncoder(compiled, features, new PooledWhisperAudioLayout(p.WindowFrames, p.PoolStep, p.AttentionChunkRows, p.MelBins),
            p.WindowFrames * features.HopLength, width);
    }

    /// <summary>The bounds of the tower's symbols: a whole window of frames and its rows.</summary>
    internal static Dictionary<string, long> SymbolBounds(AudioTowerParameters p) => new()
    {
        [WellKnown.AudioFrameSymbol] = p.WindowFrames,
        [WellKnown.EncoderSymbol] = p.WindowFrames / 2 / p.PoolStep,
    };

    /// <summary>The width of an embedding row.</summary>
    public int Width => _width;

    /// <summary>Device memory of the compiled tower (weights and activations).</summary>
    public long DeviceMemoryBytes => _compiled.ResidentMemoryBytes;

    /// <summary>The embedding rows of a recording of <paramref name="samples"/> samples, without encoding it (the processor's count).</summary>
    /// <param name="samples">Samples at <see cref="SampleRate"/>.</param>
    public int RowsFor(int samples)
    {
        int rows = 0;
        for (int start = 0; start < Math.Max(samples, 1); start += _windowSamples)
        {
            int piece = Math.Min(_windowSamples, samples - start);
            int frames = Math.Min((piece + _features.HopLength - 1) / _features.HopLength, _layout.WindowFrames);
            rows += _layout.OutputRows(frames);
        }

        return rows;
    }

    /// <summary>Encodes a recording.</summary>
    /// <param name="samples">Mono samples at <see cref="SampleRate"/>.</param>
    public AudioEmbeddingRows Encode(ReadOnlySpan<float> samples)
    {
        int windows = Math.Max(1, (samples.Length + _windowSamples - 1) / _windowSamples);
        bool batched = windows > 1;
        var rows = new List<float[]>(windows);
        int total = 0;
        var padded = new float[_windowSamples];
        for (int w = 0; w < windows; w++)
        {
            var piece = samples.Slice(w * _windowSamples, Math.Min(_windowSamples, samples.Length - (w * _windowSamples)));
            piece.CopyTo(padded);
            padded.AsSpan(piece.Length).Clear();
            using var features = _features.Extract(padded);
            int frames = Math.Min((piece.Length + _features.HopLength - 1) / _features.HopLength, features.Frames);
            var window = EncodeWindow(features, frames, batched);
            rows.Add(window);
            total += window.Length / _width;
        }

        var values = new float[(long)total * _width];
        long at = 0;
        foreach (var window in rows)
        {
            window.CopyTo(values, at);
            at += window.Length;
        }

        return new AudioEmbeddingRows(values, total, _width, _layout.PlaceholderGroups(total));
    }

    /// <summary>The log-mel features of a recording's real frames, [frames, mel bins] time-major over all windows (for checks against references).</summary>
    /// <param name="samples">Mono samples at <see cref="SampleRate"/>.</param>
    public float[] FeatureRows(ReadOnlySpan<float> samples)
    {
        var result = new List<float>();
        var padded = new float[_windowSamples];
        for (int start = 0; start < Math.Max(samples.Length, 1); start += _windowSamples)
        {
            var piece = samples.Slice(start, Math.Min(_windowSamples, samples.Length - start));
            piece.CopyTo(padded);
            padded.AsSpan(piece.Length).Clear();
            using var features = _features.Extract(padded);
            int frames = Math.Min((piece.Length + _features.HopLength - 1) / _features.HopLength, features.Frames);
            result.AddRange(_layout.FeatureMap(features.Values, features.Frames, frames, frames));
        }

        return [.. result];
    }

    private float[] EncodeWindow(AudioFeatures features, int frames, bool batched)
    {
        int outputRows = _layout.OutputRows(frames);
        if (outputRows == 0)
        {
            return [];
        }

        int padded = _layout.PaddedFrames(frames, batched);
        var graph = _compiled.Graph;
        Value Input(string name) => graph.Inputs.First(v => v.Input!.Name == name);
        _compiled.SetInput<float>(Input(ChunkedAudioTowerGraph.FeaturesInput), _layout.FeatureMap(features.Values, features.Frames, frames, padded));
        _compiled.SetInput<float>(Input(PooledWhisperAudioTowerGraph.ConvMaskInput), PooledWhisperAudioLayout.ConvMask(frames, padded, batched));
        _compiled.SetInput<int>(Input(ChunkedAudioTowerGraph.PositionsInput), PooledWhisperAudioLayout.Positions(padded));
        _compiled.SetInput<int>(Input(ChunkedAudioTowerGraph.SpansInput), _layout.Spans(frames, padded, batched));
        var run = new RunParameters();
        run.Symbols[WellKnown.AudioFrameSymbol] = padded;
        int computed = PooledWhisperAudioLayout.ConvRows(padded) / _layout.PoolStep;
        run.Symbols[WellKnown.EncoderSymbol] = computed;
        _compiled.Run(run);
        var all = new float[(long)computed * _width];
        _compiled.GetOutput<float>(ChunkedAudioTowerGraph.EmbeddingsOutput, all);
        return all.AsSpan(0, outputRows * _width).ToArray();
    }

    /// <inheritdoc/>
    public void Dispose() => _compiled.Dispose();
}
