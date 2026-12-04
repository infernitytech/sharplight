using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Speech;

/// <summary>
/// Qwen2.5-Omni's audio input (<see cref="AudioTowerParameters.ChunkedWhisper"/>): 16 kHz samples → Whisper log-mel features of the whole recording (normalized
/// over it, as <c>WhisperFeatureExtractor</c> does over the processor's zero-padded input of up to <see cref="AudioTowerParameters.WindowFrames"/> frames) →
/// chunks of <see cref="AudioTowerParameters.ChunkFrames"/> frames through <see cref="ChunkedWhisperAudioTowerGraph"/>, up to <see cref="PassChunks"/> chunks per
/// pass → the embedding rows that replace the prompt's audio placeholders. A recording longer than a window (300 s for Qwen2.5-Omni, which the reference
/// processor truncates) is encoded window by window, each normalized on its own, and the rows concatenated.
/// </summary>
internal sealed class ChunkedWhisperAudioEncoder : IChatAudioEncoder
{
    /// <summary>Chunks per tower pass (30 s of 2-s chunks).</summary>
    public const int PassChunks = 15;

    private readonly CompiledModel _compiled;
    private readonly LogMelSpectrogram _features;
    private readonly ChunkedWhisperAudioLayout _layout;
    private readonly int _windowFrames;
    private readonly int _fftSize;
    private readonly int _width;

    private ChunkedWhisperAudioEncoder(CompiledModel compiled, LogMelSpectrogram features, ChunkedWhisperAudioLayout layout, int windowFrames, int fftSize, int width)
    {
        _compiled = compiled;
        _features = features;
        _layout = layout;
        _windowFrames = windowFrames;
        _fftSize = fftSize;
        _width = width;
    }

    /// <summary>The sample rate the encoder takes.</summary>
    public int SampleRate => _features.SampleRate;

    /// <inheritdoc/>
    public int Width => _width;

    /// <inheritdoc/>
    public long DeviceMemoryBytes => _compiled.ResidentMemoryBytes;

    /// <summary>Compiles the tower of a language model with chat audio input (the definition's <see cref="ChunkedAudioTowerGraph.AudioEncodeGraph"/>).</summary>
    /// <param name="def">The model definition.</param>
    /// <param name="placement">Devices, fallback and compile settings; the row bounds are the tower's own.</param>
    /// <exception cref="NotSupportedException">The definition has no such tower.</exception>
    public static ChunkedWhisperAudioEncoder Create(ModelDefinition def, PlacementOptions placement)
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
        if (p?.Tower != AudioTowerParameters.ChunkedWhisper)
        {
            throw new NotSupportedException($"{src.Architecture}: the source has no '{AudioTowerParameters.ChunkedWhisper}' audio tower.");
        }

        var graph = def.Graphs.GetValueOrDefault(ChunkedAudioTowerGraph.AudioEncodeGraph)
            ?? throw new NotSupportedException($"{src.Architecture}: the definition has no '{ChunkedAudioTowerGraph.AudioEncodeGraph}' graph.");
        var bounds = SymbolBounds(p);
        var compiled = CompiledModel.Compile(graph, placement with
        {
            Compile = placement.Compile with
            {
                MaxTokens = (int)bounds[WellKnown.AudioFrameSymbol],
                ContextLength = 1,
                SymbolBounds = bounds,
            },
        });
        var component = SpeechRecognitionDescription.FeatureExtractor(src, p.WindowFrames);
        var filterSource = src.Attachments[SpeechRecognitionDescription.MelFiltersAttachment];
        var filters = new byte[filterSource.ByteLength];
        filterSource.Read(0, filters);
        var features = new LogMelSpectrogram(component, filters);
        int width = (int)graph.Outputs[ChunkedAudioTowerGraph.EmbeddingsOutput].Shape[1].Fixed;
        var layout = new ChunkedWhisperAudioLayout(p.ChunkFrames, ChunkedWhisperAudioTowerGraph.SlotFrames(p), p.MelBins);
        return new ChunkedWhisperAudioEncoder(compiled, features, layout, p.WindowFrames, src.Arch<int>("audio.fft_size"), width);
    }

    /// <summary>The bounds of the tower's symbols: <see cref="PassChunks"/> slots of frames and their rows.</summary>
    /// <param name="p">The tower parameters.</param>
    internal static Dictionary<string, long> SymbolBounds(AudioTowerParameters p)
    {
        int frames = PassChunks * ChunkedWhisperAudioTowerGraph.SlotFrames(p);
        return new()
        {
            [WellKnown.AudioFrameSymbol] = frames,
            [WellKnown.EncoderSymbol] = frames / 4,
        };
    }

    /// <inheritdoc/>
    public int[] PlaceholderGroups(int rows) => [rows];

    /// <inheritdoc/>
    public int RowsFor(int samples)
    {
        int rows = 0;
        foreach (var (_, frames) in Windows(samples))
        {
            rows += ChunkedWhisperAudioLayout.OutputRows(frames);
        }

        return rows;
    }

    /// <inheritdoc/>
    public AudioEmbeddingRows Encode(ReadOnlySpan<float> samples)
    {
        var values = new List<float>();
        foreach (var (start, frames) in Windows(samples.Length))
        {
            using var features = Extract(samples, start, frames);
            var chunks = _layout.Chunks(frames);
            int first = 0;
            for (int c = 0; c < chunks.Length; c += PassChunks)
            {
                var pass = chunks.AsSpan(c, Math.Min(PassChunks, chunks.Length - c));
                values.AddRange(EncodePass(features, first, pass));
                foreach (int f in pass)
                {
                    first += f;
                }
            }
        }

        int rows = values.Count / _width;
        return new AudioEmbeddingRows([.. values], rows, _width, [rows]);
    }

    /// <summary>The log-mel features of a recording's real frames, [frames, mel bins] time-major over all windows (for checks against references).</summary>
    /// <param name="samples">Mono samples at <see cref="SampleRate"/>.</param>
    public float[] FeatureRows(ReadOnlySpan<float> samples)
    {
        var result = new List<float>();
        int mels = _layout.MelBins;
        foreach (var (start, frames) in Windows(samples.Length))
        {
            using var features = Extract(samples, start, frames);
            for (int t = 0; t < frames; t++)
            {
                for (int m = 0; m < mels; m++)
                {
                    result.Add(features.Values[(m * features.Frames) + t]);
                }
            }
        }

        return [.. result];
    }

    /// <summary>The windows of a recording: (first sample, real frames), each at most <see cref="AudioTowerParameters.WindowFrames"/> frames.</summary>
    private List<(int Start, int Frames)> Windows(int samples)
    {
        int hop = _features.HopLength;
        long windowSamples = (long)_windowFrames * hop;
        var windows = new List<(int, int)>();
        for (long start = 0; start < Math.Max(samples, 1); start += windowSamples)
        {
            long piece = Math.Min(windowSamples, samples - start);
            int frames = (int)Math.Min((piece + hop - 1) / hop, _windowFrames);
            windows.Add(((int)start, frames));
        }

        return windows;
    }

    /// <summary>
    /// The features of one window: its samples zero-padded far enough that every frame touching them is computed as over the processor's full padding (the
    /// silence after it only adds floor values to the normalization's maximum).
    /// </summary>
    private AudioFeatures Extract(ReadOnlySpan<float> samples, int start, int frames)
    {
        int hop = _features.HopLength;
        int piece = Math.Min(samples.Length - start, frames * hop);
        long full = (long)_windowFrames * hop;
        int length = (int)Math.Min(full, ((long)(piece + (3 * _fftSize) + hop - 1) / hop) * hop);
        var padded = new float[length];
        samples.Slice(start, piece).CopyTo(padded);
        return _features.Extract(padded);
    }

    private float[] EncodePass(AudioFeatures features, int firstFrame, ReadOnlySpan<int> chunks)
    {
        var graph = _compiled.Graph;
        Value Input(string name) => graph.Inputs.First(v => v.Input!.Name == name);
        int frames = chunks.Length * _layout.SlotFrames;
        _compiled.SetInput<float>(Input(ChunkedAudioTowerGraph.FeaturesInput), _layout.FeatureMap(features.Values, features.Frames, firstFrame, chunks));
        _compiled.SetInput<float>(Input(PooledWhisperAudioTowerGraph.ConvMaskInput), _layout.ConvMask(chunks));
        _compiled.SetInput<int>(Input(ChunkedAudioTowerGraph.PositionsInput), _layout.Positions(chunks.Length));
        _compiled.SetInput<int>(Input(ChunkedAudioTowerGraph.SpansInput), _layout.Spans(chunks));
        var run = new RunParameters();
        run.Symbols[WellKnown.AudioFrameSymbol] = frames;
        int computed = frames / 4;
        run.Symbols[WellKnown.EncoderSymbol] = computed;
        _compiled.Run(run);
        var all = new float[(long)computed * _width];
        _compiled.GetOutput<float>(ChunkedAudioTowerGraph.EmbeddingsOutput, all);
        var kept = new List<float>();
        for (int c = 0; c < chunks.Length; c++)
        {
            int rows = ChunkedWhisperAudioLayout.OutputRows(chunks[c]);
            kept.AddRange(all.AsSpan(c * _layout.SlotOutputRows * _width, rows * _width).ToArray());
        }

        return [.. kept];
    }

    /// <inheritdoc/>
    public void Dispose() => _compiled.Dispose();
}
