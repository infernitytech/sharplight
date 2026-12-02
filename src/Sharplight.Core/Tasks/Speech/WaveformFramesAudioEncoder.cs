using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Speech;

/// <summary>
/// Gemma 4 unified's audio input (<see cref="AudioTowerParameters.WaveformFrames"/>, llama.cpp's <c>mtmd_audio_preprocessor_gemma4ua</c>): the 16 kHz
/// waveform cut into frames of <see cref="AudioTowerParameters.Hidden"/> samples (640 = 40 ms; the last frame zero-padded), no FFT and no mel, then
/// <see cref="WaveformFramesAudioTowerGraph"/> in passes of at most <see cref="AudioTowerParameters.WindowFrames"/> frames: one embedding row per frame.
/// </summary>
internal sealed class WaveformFramesAudioEncoder : IChatAudioEncoder
{
    private readonly CompiledModel _compiled;
    private readonly int _frame;
    private readonly int _window;

    private WaveformFramesAudioEncoder(CompiledModel compiled, int sampleRate, int frame, int window, int width)
    {
        _compiled = compiled;
        SampleRate = sampleRate;
        _frame = frame;
        _window = window;
        Width = width;
    }

    /// <summary>Compiles the tower of a language model with chat audio input (the definition's <see cref="ChunkedAudioTowerGraph.AudioEncodeGraph"/>).</summary>
    /// <param name="def">The model definition (<c>DecoderAdapter</c> merged the tower's keys and weights into it).</param>
    /// <param name="placement">Devices, fallback and compile settings; the row bounds are the tower's own.</param>
    /// <exception cref="NotSupportedException">The definition has no such tower.</exception>
    public static WaveformFramesAudioEncoder Create(ModelDefinition def, PlacementOptions placement)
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
        if (p?.Tower != AudioTowerParameters.WaveformFrames)
        {
            throw new NotSupportedException($"{src.Architecture}: the model has no '{AudioTowerParameters.WaveformFrames}' audio tower.");
        }

        var graph = def.Graphs.GetValueOrDefault(ChunkedAudioTowerGraph.AudioEncodeGraph) ?? WaveformFramesAudioTowerGraph.Build(p, src.Weight);
        var compiled = CompiledModel.Compile(graph, placement with
        {
            Compile = placement.Compile with { MaxTokens = p.WindowFrames, ContextLength = 1, SymbolBounds = SymbolBounds(p) },
        });
        int width = (int)graph.Outputs[ChunkedAudioTowerGraph.EmbeddingsOutput].Shape[1].Fixed;
        return new WaveformFramesAudioEncoder(compiled, p.SampleRate, p.Hidden, p.WindowFrames, width);
    }

    /// <summary>The bounds of the tower's symbols: one pass of frames.</summary>
    internal static Dictionary<string, long> SymbolBounds(AudioTowerParameters p) => new() { [WellKnown.AudioFrameSymbol] = p.WindowFrames };

    /// <inheritdoc/>
    public int SampleRate { get; }

    /// <inheritdoc/>
    public int Width { get; }

    /// <inheritdoc/>
    public long DeviceMemoryBytes => _compiled.ResidentMemoryBytes;

    /// <inheritdoc/>
    public int RowsFor(int samples) => (int)(((long)Math.Max(samples, 0) + _frame - 1) / _frame);

    /// <inheritdoc/>
    public int[] PlaceholderGroups(int rows)
    {
        int perSecond = Math.Max(1, SampleRate / _frame);
        var groups = new List<int>();
        for (int at = 0; at < rows; at += perSecond)
        {
            groups.Add(Math.Min(perSecond, rows - at));
        }

        return [.. groups];
    }

    /// <summary>The frames of a recording, [rows, samples per frame] row-major, the last frame zero-padded (llama.cpp's preprocessor).</summary>
    /// <param name="samples">Mono samples at <see cref="SampleRate"/>.</param>
    public float[] Frames(ReadOnlySpan<float> samples)
    {
        var frames = new float[(long)RowsFor(samples.Length) * _frame];
        samples.CopyTo(frames);
        return frames;
    }

    /// <inheritdoc/>
    public AudioEmbeddingRows Encode(ReadOnlySpan<float> samples)
    {
        int rows = RowsFor(samples.Length);
        var frames = Frames(samples);
        var values = new float[(long)rows * Width];
        var input = _compiled.Graph.Inputs.First(v => v.Input!.Name == ChunkedAudioTowerGraph.FeaturesInput);
        for (int first = 0; first < rows; first += _window)
        {
            int n = Math.Min(_window, rows - first);
            _compiled.SetInput<float>(input, frames.AsSpan(first * _frame, n * _frame));
            var run = new RunParameters();
            run.Symbols[WellKnown.AudioFrameSymbol] = n;
            _compiled.Run(run);
            _compiled.GetOutput<float>(ChunkedAudioTowerGraph.EmbeddingsOutput, values.AsSpan(first * Width, n * Width));
        }

        return new AudioEmbeddingRows(values, rows, Width, [rows]);
    }

    /// <inheritdoc/>
    public void Dispose() => _compiled.Dispose();
}
