using Sharplight.Architectures;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Speech;

/// <summary>
/// Gemma 4 E2B / E4B's audio input (<see cref="AudioTowerParameters.Gemma4Conformer"/>, llama.cpp's <c>gemma4a</c>): the recording cut into segments of
/// <see cref="AudioTowerParameters.WindowFrames"/> log-mel frames (30 s), each encoded on its own (a cold start, as libmtmd does): the
/// <see cref="Gemma4AudioFeatures"/> of the segment, zero-padded to whole attention blocks, through <see cref="Gemma4AudioTowerGraph"/>; one embedding row
/// per 40 ms. The rows of all segments form one placeholder group (libmtmd frames them with one <c>&lt;|audio&gt;</c> … <c>&lt;audio|&gt;</c>).
/// </summary>
internal sealed class Gemma4AudioEncoder : IChatAudioEncoder
{
    private readonly CompiledModel _compiled;
    private readonly Gemma4AudioFeatures _features;
    private readonly int _segmentSamples;
    private readonly int _maxBlocks;
    private readonly int _heads;

    private Gemma4AudioEncoder(CompiledModel compiled, Gemma4AudioFeatures features, int sampleRate, int segmentSamples, int maxBlocks, int heads, int width)
    {
        _compiled = compiled;
        _features = features;
        SampleRate = sampleRate;
        _segmentSamples = segmentSamples;
        _maxBlocks = maxBlocks;
        _heads = heads;
        Width = width;
    }

    /// <summary>Compiles the tower of a language model with chat audio input (the definition's <see cref="ChunkedAudioTowerGraph.AudioEncodeGraph"/>).</summary>
    /// <param name="def">The model definition (<c>DecoderAdapter</c> merged the tower's keys and weights into it).</param>
    /// <param name="placement">Devices, fallback and compile settings; the row bounds are the tower's own.</param>
    /// <exception cref="NotSupportedException">The definition has no such tower.</exception>
    public static Gemma4AudioEncoder Create(ModelDefinition def, PlacementOptions placement)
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
        var p = AudioTowerParameters.From(src);
        if (p?.Tower != AudioTowerParameters.Gemma4Conformer)
        {
            throw new NotSupportedException($"{src.Architecture}: the model has no '{AudioTowerParameters.Gemma4Conformer}' audio tower.");
        }

        var graph = def.Graphs.GetValueOrDefault(ChunkedAudioTowerGraph.AudioEncodeGraph) ?? Gemma4AudioTowerGraph.Build(p, src.Weight);
        var bounds = SymbolBounds(p);
        var compiled = CompiledModel.Compile(graph, placement with
        {
            Compile = placement.Compile with { MaxTokens = (int)bounds[WellKnown.AudioFrameSymbol], ContextLength = 1, SymbolBounds = bounds },
        });
        int width = (int)graph.Outputs[ChunkedAudioTowerGraph.EmbeddingsOutput].Shape[1].Fixed;
        return new Gemma4AudioEncoder(compiled, new Gemma4AudioFeatures(p.MelBins, p.SampleRate), p.SampleRate,
            p.WindowFrames * Gemma4AudioFeatures.HopLength, MaxBlocks(p), p.Heads, width);
    }

    /// <summary>The attention blocks of the longest segment.</summary>
    private static int MaxBlocks(AudioTowerParameters p) => (OutputRows(p.WindowFrames) + Gemma4AudioTowerGraph.BlockRows - 1) / Gemma4AudioTowerGraph.BlockRows;

    /// <summary>The bounds of the tower's symbols: the frames and attention blocks of one segment.</summary>
    /// <param name="p">The tower parameters.</param>
    internal static Dictionary<string, long> SymbolBounds(AudioTowerParameters p)
    {
        int blocks = MaxBlocks(p);
        return new()
        {
            [WellKnown.AudioFrameSymbol] = (long)blocks * Gemma4AudioTowerGraph.BlockFrames,
            [WellKnown.EncoderSymbol] = blocks,
        };
    }

    /// <summary>The rows of a segment of <paramref name="frames"/> log-mel frames (two stride-2 convolutions).</summary>
    internal static int OutputRows(int frames) => frames <= 0 ? 0 : ((((frames - 1) / 2) + 1 - 1) / 2) + 1;

    /// <inheritdoc/>
    public int SampleRate { get; }

    /// <inheritdoc/>
    public int Width { get; }

    /// <inheritdoc/>
    public long DeviceMemoryBytes => _compiled.ResidentMemoryBytes;

    /// <inheritdoc/>
    public int RowsFor(int samples)
    {
        int rows = 0;
        foreach (var (_, length) in Segments(samples))
        {
            rows += OutputRows(Gemma4AudioFeatures.FrameCount(length));
        }

        return rows;
    }

    /// <inheritdoc/>
    public int[] PlaceholderGroups(int rows) => [rows];

    /// <inheritdoc/>
    public AudioEmbeddingRows Encode(ReadOnlySpan<float> samples)
    {
        int rows = RowsFor(samples.Length);
        var values = new float[(long)rows * Width];
        int at = 0;
        foreach (var (start, length) in Segments(samples.Length))
        {
            var features = _features.Extract(samples.Slice(start, length));
            int frames = features.Length / _features.MelBins;
            int n = OutputRows(frames);
            if (n == 0)
            {
                continue;
            }

            EncodeSegment(features, frames, n, values.AsSpan(at * Width, n * Width));
            at += n;
        }

        return new AudioEmbeddingRows(values, rows, Width, [rows]);
    }

    /// <summary>The segments of a recording: (first sample, samples), each of window frames · hop samples (30 s, libmtmd's <c>segment_seconds</c>) except the last.</summary>
    private List<(int Start, int Length)> Segments(int samples)
    {
        var segments = new List<(int, int)>();
        for (int start = 0; start < samples; start += _segmentSamples)
        {
            segments.Add((start, Math.Min(_segmentSamples, samples - start)));
        }

        return segments;
    }

    private void EncodeSegment(float[] features, int frames, int rows, Span<float> output)
    {
        const int B = Gemma4AudioTowerGraph.BlockRows;
        const int S = Gemma4AudioTowerGraph.ContextRows;
        int blocks = (rows + B - 1) / B;
        if (blocks > _maxBlocks)
        {
            throw new InvalidOperationException($"A segment of {frames} log-mel frames exceeds the tower's {_maxBlocks} attention blocks.");
        }

        var graph = _compiled.Graph;
        Value Input(string name) => graph.Inputs.First(v => v.Input!.Name == name);
        int paddedFrames = blocks * Gemma4AudioTowerGraph.BlockFrames;
        var padded = new float[(long)paddedFrames * _features.MelBins];
        features.AsSpan(0, frames * _features.MelBins).CopyTo(padded);

        // The first convolution's real rows; its rows past them read as zeros in the second convolution, as libmtmd's padding.
        int convRows = paddedFrames / 2;
        int realConvRows = ((frames - 1) / 2) + 1;
        var convMask = new float[convRows];
        convMask.AsSpan(0, Math.Min(realConvRows, convRows)).Fill(1f);

        var previous = new int[blocks];
        for (int e = 0; e < blocks; e++)
        {
            previous[e] = e;
        }

        // libmtmd's blocked mask: query q of block e (row e·12 + q) sees key k (row e·12 − 12 + k) when it is real, not ahead and less than 12 rows back.
        var mask = new float[(long)blocks * _heads * B * S];
        for (int e = 0; e < blocks; e++)
        {
            for (int h = 0; h < _heads; h++)
            {
                for (int q = 0; q < B; q++)
                {
                    int gq = (e * B) + q;
                    for (int k = 0; k < S; k++)
                    {
                        int gk = (e * B) - B + k;
                        bool visible = gq < rows && gk >= 0 && gk <= gq && gq - gk < B;
                        mask[((((long)e * _heads) + h) * B * S) + (q * S) + k] = visible ? 0f : -1e9f;
                    }
                }
            }
        }

        _compiled.SetInput<float>(Input(ChunkedAudioTowerGraph.FeaturesInput), padded);
        _compiled.SetInput<float>(Input(Gemma4AudioTowerGraph.ConvMaskInput), convMask);
        _compiled.SetInput<int>(Input(Gemma4AudioTowerGraph.PreviousBlocksInput), previous);
        _compiled.SetInput<float>(Input(Gemma4AudioTowerGraph.AttentionMaskInput), mask);
        var run = new RunParameters();
        run.Symbols[WellKnown.AudioFrameSymbol] = paddedFrames;
        run.Symbols[WellKnown.EncoderSymbol] = blocks;
        _compiled.Run(run);
        var all = new float[(long)blocks * B * Width];
        _compiled.GetOutput<float>(ChunkedAudioTowerGraph.EmbeddingsOutput, all);
        all.AsSpan(0, rows * Width).CopyTo(output);
    }

    /// <inheritdoc/>
    public void Dispose() => _compiled.Dispose();
}
