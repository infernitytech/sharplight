using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;

namespace Sharplight.Speech;

/// <summary>
/// NeMo's cache-aware streaming of a chunked FastConformer encoder (Nemotron ASR streaming) over the encoder component's
/// <see cref="WellKnown.EncodeStreamGraph"/>: each run encodes the next rows of the stream from a stretch of feature frames, while every
/// layer's attention context (its normed inputs of the last left-context rows) and depthwise convolution context (its last kernel − 1 inputs)
/// are kept here between runs. The rows equal the offline encoder's rows over the whole recording (<see cref="WellKnown.EncodeGraph"/>):
/// the encoder is causal and its attention sees only the chunks of the left context, so nothing a row depends on comes after its chunk.
/// Runs end at chunk boundaries except the last one of the stream. Models trained with several lookaheads (the component's <c>chunkChoices</c>) stream
/// with the chunk <see cref="Reset"/> chooses (<see cref="ChooseChunkRows"/>); the left context and the caches are the same for all of them. Not thread-safe.
/// </summary>
internal sealed class ConformerStreamEncoder : IDisposable
{
    // The longest run (in rows) one graph execution takes (at least one chunk); longer stretches are cut into runs at chunk boundaries.
    private const int MaxRunRows = 64;

    private readonly CompiledModel _graph;
    private readonly Dim _offlineRows;
    private readonly Value _features;
    private readonly Value _pickedInput;
    private readonly Value _queriesInput;
    private readonly Value _positions;
    private readonly Value _spansInput;
    private readonly Value _attentionInput;
    private readonly Value _convInput;
    private readonly Value? _prompt;
    private readonly int _leftContext;
    private readonly int _runRows;
    private int _leftChunks;
    private readonly int _layers;
    private readonly int _convRows;
    private readonly int _hidden;
    private readonly float[] _attentionCache;
    private readonly float[] _convCache;
    private readonly RunParameters _run = new();
    private float[] _rowsOut = [];
    private float[] _layerRows = [];

    // Per-run input scratch, grown to the largest run and reused (#1563): the time-major features, the picked and query rows, the distance and span tables.
    private float[] _timeMajor = [];
    private int[] _picked = [];
    private int[] _queries = [];
    private int[] _distances = [];
    private int[] _spans = [];

    /// <summary>Whether <paramref name="model"/> has the streaming encoder graph.</summary>
    /// <param name="model">A speech-recognition model.</param>
    public static bool Supports(TaskModel model)
        => model.Description.Components.Any(c => c.Role == ModelComponentRoles.Encoder && c.Graphs.Contains(WellKnown.EncodeStreamGraph));

    /// <summary>Compiles the streaming graph of <paramref name="model"/>'s encoder component.</summary>
    /// <param name="model">The loaded model (see <see cref="Supports"/>).</param>
    /// <param name="cancellationToken">Cancels the compilation.</param>
    public ConformerStreamEncoder(TaskModel model, CancellationToken cancellationToken)
    {
        var component = model.Description.Component(ModelComponentRoles.Encoder);
        ChunkChoices = SpeechEncoder.ChunkChoicesOf(component);
        _leftContext = component.ConfigValue("leftContext", 0);
        CacheRows = _leftContext;
        DefaultChunkRows = Math.Max(component.ConfigValue("chunkRows", 1), 1);
        SetChunkRows(DefaultChunkRows);
        _runRows = Math.Max(MaxRunRows, ChunkChoices[^1]);
        _layers = component.ConfigValue("streamLayers", 0);
        _convRows = component.ConfigValue("streamConvRows", 0);
        _offlineRows = model.Definition.Graphs[WellKnown.EncodeGraph].Outputs[WellKnown.EncoderOutput].Shape[0];
        MaxFrames = (int)component.SymbolBounds[WellKnown.AudioFrameSymbol];
        Factor = (int)Math.Round((double)MaxFrames / RowsOf(MaxFrames));
        MarginRows = MarginOf(Factor);
        int maxRows = _runRows;
        var bounds = new Dictionary<string, long>(StringComparer.Ordinal)
        {
            [WellKnown.AudioFrameSymbol] = FramesFor(maxRows + MarginRows) + Factor,
            [Architectures.ConformerEncoder.StreamRowSymbol] = maxRows,
        };
        _graph = model.CompileComponent(ModelComponentRoles.Encoder, WellKnown.EncodeStreamGraph, bounds, dimensions: null, cancellationToken);
        try
        {
            var g = _graph.Graph;
            _features = g.Input(InputRole.AudioFeatures);
            _pickedInput = g.Inputs.Single(v => v.Input!.Name == Architectures.ConformerEncoder.StreamRowsInput);
            _queriesInput = g.Inputs.Single(v => v.Input!.Name == Architectures.ConformerEncoder.StreamQueryRowsInput);
            _positions = g.Input(InputRole.Positions);
            _spansInput = g.Input(InputRole.RowSpans);
            _attentionInput = g.Inputs.Single(v => v.Input!.Name == Architectures.ConformerEncoder.AttentionCacheInput);
            _convInput = g.Inputs.Single(v => v.Input!.Name == Architectures.ConformerEncoder.ConvolutionCacheInput);
            _prompt = g.Inputs.FirstOrDefault(v => v.Input!.Name == "prompt");
            Channels = (int)_features.Shape[1].Fixed;
            _hidden = (int)_attentionInput.Shape[2].Fixed;
            Width = (int)g.Outputs[WellKnown.EncoderOutput].Shape[1].Fixed;
            _attentionCache = new float[_layers * CacheRows * _hidden];
            _convCache = new float[_layers * _convRows * _hidden];
        }
        catch
        {
            _graph.Dispose();
            throw;
        }
    }

    /// <summary>Rows per attention chunk (lookahead + 1) of the current stream (<see cref="Reset"/>).</summary>
    public int ChunkRows { get; private set; }

    /// <summary>The chunk size of the model's own streaming lookahead (its <c>chunkRows</c>).</summary>
    public int DefaultChunkRows { get; }

    /// <summary>The chunk sizes (rows) the model was trained with, ascending (one unless it has several lookaheads).</summary>
    public IReadOnlyList<int> ChunkChoices { get; }

    /// <summary>Rows of attention context cached per layer.</summary>
    public int CacheRows { get; }

    /// <summary>Feature frames per encoder row (the subsampling factor).</summary>
    public int Factor { get; }

    /// <summary>Rows before a run's first new row whose frames the run's subsampling also takes (covers its receptive field).</summary>
    public int MarginRows { get; }

    /// <summary>The offline encoder's frame bound (the stream itself has none).</summary>
    public int MaxFrames { get; }

    /// <summary>Feature channels per frame.</summary>
    public int Channels { get; }

    /// <summary>Values per output row (the joint space).</summary>
    public int Width { get; }

    /// <summary>The rows encoded so far.</summary>
    public int Rows { get; private set; }

    /// <summary>The rows the offline encoder makes of <paramref name="frames"/> frames; with causal subsampling they depend on those frames only.</summary>
    /// <param name="frames">Feature frames from the start of the stream.</param>
    public int RowsOf(long frames)
        => frames <= 0 ? 0 : (int)(_offlineRows.IsSymbolic ? _offlineRows.Resolve(new Dictionary<string, long> { [WellKnown.AudioFrameSymbol] = frames }) : _offlineRows.Fixed);

    /// <summary>
    /// The rows of <paramref name="frames"/> frames that read no padding after them: the offline count also has a last row that the subsampling's right
    /// padding completes until the next <see cref="Factor"/> frames arrive.
    /// </summary>
    /// <param name="frames">Feature frames from the start of the stream.</param>
    public int CompleteRowsOf(long frames) => RowsOf(frames - Factor + 1);

    /// <summary>The fewest frames that complete <paramref name="rows"/> rows (<see cref="CompleteRowsOf"/>).</summary>
    /// <param name="rows">Rows from the start of the stream.</param>
    public long FramesFor(int rows)
    {
        if (rows <= 0)
        {
            return 0;
        }

        long low = 1;
        long high = Math.Max(1, (long)(rows + 2) * Math.Max(Factor, 1));
        while (CompleteRowsOf(high) < rows)
        {
            high *= 2;
        }

        while (low < high)
        {
            long middle = low + ((high - low) / 2);
            if (CompleteRowsOf(middle) >= rows)
            {
                high = middle;
            }
            else
            {
                low = middle + 1;
            }
        }

        return low;
    }

    /// <summary>The first frame a run starting at row <paramref name="row"/> takes (a multiple of <see cref="Factor"/>, so its rows align with the stream's).</summary>
    /// <param name="row">The run's first new row.</param>
    public long WindowStart(int row) => (long)Math.Max(0, row - MarginRows) * Factor;

    /// <summary>The rows <see cref="Encode"/> may add now: whole chunks of the rows that <paramref name="frames"/> exact frames complete, all rows at the end.</summary>
    /// <param name="frames">The exact frames from the start of the stream.</param>
    /// <param name="end">Whether the stream ended (<paramref name="frames"/> are all its frames).</param>
    public int ReadyRows(long frames, bool end)
    {
        return end ? RowsOf(frames) : CompleteRowsOf(frames) / ChunkRows * ChunkRows;
    }

    /// <summary>The last row of the next run from <see cref="Rows"/> towards <paramref name="ready"/> (exclusive): the whole chunks of up to 64 rows (one at least).</summary>
    /// <param name="ready">The rows ready (<see cref="ReadyRows"/>).</param>
    public int RunEnd(int ready) => Math.Min(ready, Rows + RunLimit);

    /// <summary>
    /// The chunk of <paramref name="choices"/> (rows, ascending) whose duration is nearest to <paramref name="interval"/> (the smaller one on a tie): live
    /// transcription updates once per interval, so a chunk up to about that long adds no waiting, and the longer lookahead is the more accurate one — with
    /// 0.32 s chunks Nemotron 3.5 ASR misses the last word or period of recordings that end right after the speech, as NeMo and transcribe.cpp do (#2252).
    /// </summary>
    /// <param name="choices">The chunk sizes (<see cref="ChunkChoices"/>).</param>
    /// <param name="interval">The update interval (<see cref="LiveTranscriptionOptions.UpdateInterval"/>).</param>
    /// <param name="rowSeconds">Seconds per encoder row.</param>
    public static int ChooseChunkRows(IReadOnlyList<int> choices, TimeSpan interval, double rowSeconds)
        => choices.OrderBy(c => Math.Abs((c * rowSeconds) - interval.TotalSeconds)).ThenBy(c => c).First();

    /// <summary>Clears the caches for a new stream with chunks of <paramref name="chunkRows"/> rows (one of <see cref="ChunkChoices"/>).</summary>
    /// <param name="chunkRows">The stream's chunk size; <see langword="null"/>: <see cref="DefaultChunkRows"/>.</param>
    public void Reset(int? chunkRows = null)
    {
        SetChunkRows(chunkRows ?? DefaultChunkRows);
        Array.Clear(_attentionCache);
        Array.Clear(_convCache);
        Rows = 0;
    }

    // Rows one run takes at most: whole chunks.
    private int RunLimit => Math.Max(1, _runRows / ChunkRows) * ChunkRows;

    private void SetChunkRows(int chunkRows)
    {
        if (!ChunkChoices.Contains(chunkRows))
        {
            throw new ArgumentOutOfRangeException(nameof(chunkRows), chunkRows, $"The encoder streams in chunks of {string.Join(", ", ChunkChoices)} rows.");
        }

        ChunkRows = chunkRows;
        _leftChunks = _leftContext / chunkRows;
    }

    /// <summary>
    /// Encodes rows <see cref="Rows"/> … <paramref name="end"/> − 1 and returns them in the joint space ([rows, <see cref="Width"/>], valid until the next call).
    /// </summary>
    /// <param name="window">Channel-major features [<see cref="Channels"/>, <paramref name="frames"/>] of the frames from <see cref="WindowStart"/>(<see cref="Rows"/>).</param>
    /// <param name="frames">The window's frames: up to <see cref="FramesFor"/>(<paramref name="end"/>), or to the stream's last frame in its last run.</param>
    /// <param name="end">The run's end row: a chunk boundary unless it is the stream's last run.</param>
    /// <param name="prompt">The language prompt vector of the encoder (<see cref="SpeechEncoder.PromptVector"/>), or <see langword="null"/> without one.</param>
    public ReadOnlySpan<float> Encode(ReadOnlySpan<float> window, int frames, int end, float[]? prompt)
    {
        int first = Rows;
        int count = end - first;
        if (count <= 0 || count > RunLimit)
        {
            throw new ArgumentOutOfRangeException(nameof(end), end, $"A run takes 1 to {RunLimit} rows after row {first}.");
        }

        int windowRow = (int)(WindowStart(first) / Factor);
        if (RowsOf(frames) < end - windowRow)
        {
            throw new ArgumentOutOfRangeException(nameof(frames), frames, $"The window's {frames} frames do not reach row {end - 1}.");
        }

        int keys = CacheRows + count;
        _run.Symbols.Clear();
        _run.Symbols[WellKnown.AudioFrameSymbol] = frames;
        _run.Symbols[Architectures.ConformerEncoder.StreamRowSymbol] = count;
        _run.SkipOutputs.Clear();
        _run.SkipOutputs.Add(WellKnown.HiddenOutput);
        _graph.SetInput<float>(_features, TimeMajor(window, frames));
        var picked = Grow(ref _picked, count);
        var queries = Grow(ref _queries, count);
        for (int i = 0; i < count; i++)
        {
            picked[i] = first - windowRow + i;
            queries[i] = CacheRows + i;
        }

        _graph.SetInput<int>(_pickedInput, picked);
        _graph.SetInput<int>(_queriesInput, queries);
        var distances = Grow(ref _distances, (2 * keys) - 1);
        for (int i = 0; i < distances.Length; i++)
        {
            distances[i] = keys - 1 - i;
        }

        _graph.SetInput<int>(_positions, distances);
        _graph.SetInput<int>(_spansInput, Spans(first, end));
        _graph.SetInput<float>(_attentionInput, _attentionCache);
        _graph.SetInput<float>(_convInput, _convCache);
        if (_prompt is not null)
        {
            _graph.SetInput<float>(_prompt, prompt ?? throw new ArgumentNullException(nameof(prompt), "The encoder takes a language prompt."));
        }

        _graph.Run(_run);
        if (_rowsOut.Length < count * Width)
        {
            _rowsOut = new float[count * Width];
        }

        _graph.GetOutput<float>(WellKnown.EncoderOutput, _rowsOut.AsSpan(0, count * Width));
        if (_layerRows.Length < _layers * count * _hidden)
        {
            _layerRows = new float[_layers * count * _hidden];
        }

        var layerRows = _layerRows.AsSpan(0, _layers * count * _hidden);
        _graph.GetOutput<float>(Architectures.ConformerEncoder.AttentionRowsOutput, layerRows);
        Shift(_attentionCache, CacheRows, layerRows, count);
        _graph.GetOutput<float>(Architectures.ConformerEncoder.ConvolutionRowsOutput, layerRows);
        Shift(_convCache, _convRows, layerRows, count);
        Rows = end;
        return _rowsOut.AsSpan(0, count * Width);
    }

    /// <inheritdoc/>
    public void Dispose() => _graph.Dispose();

    // The receptive field of a stride-`factor` causal subsampling stack of 3-wide convolutions, in rows, plus one row for the left padding of its inner layers.
    private static int MarginOf(int factor)
    {
        int field = 1;
        for (int stride = factor; stride > 1; stride /= 2)
        {
            field = ((field - 1) * 2) + 3;
        }

        return ((field + factor - 1) / Math.Max(factor, 1)) + 1;
    }

    // Each layer's cache [layers, rows, H] moves up by the new rows [count, layers, H] (all of it when they are more than the cache holds).
    private void Shift(float[] cache, int rows, ReadOnlySpan<float> added, int count)
    {
        if (rows == 0)
        {
            return;
        }

        int keep = Math.Max(0, rows - count);
        int take = rows - keep;
        for (int l = 0; l < _layers; l++)
        {
            var layer = cache.AsSpan(l * rows * _hidden, rows * _hidden);
            layer[(take * _hidden)..].CopyTo(layer);
            for (int r = 0; r < take; r++)
            {
                added.Slice(((((count - take) + r) * _layers) + l) * _hidden, _hidden).CopyTo(layer[((keep + r) * _hidden)..]);
            }
        }
    }

    // The attention spans over [cache, new rows]: a new row sees the chunks of its left context (cached rows before the stream's start lie before them)
    // up to the end of its own chunk or of the run; a cached row only itself (its output is not used).
    private Span<int> Spans(int first, int end)
    {
        int keys = CacheRows + (end - first);
        int origin = first - CacheRows;
        var spans = Grow(ref _spans, 2 * keys);
        for (int i = 0; i < CacheRows; i++)
        {
            spans[2 * i] = i;
            spans[(2 * i) + 1] = 1;
        }

        for (int row = first; row < end; row++)
        {
            int chunk = row / ChunkRows;
            int from = Math.Max(0, chunk - _leftChunks) * ChunkRows;
            int to = Math.Min(end, (chunk + 1) * ChunkRows);
            int at = CacheRows + (row - first);
            spans[2 * at] = from - origin;
            spans[(2 * at) + 1] = to - from;
        }

        return spans;
    }

    // The first `length` elements of `buffer`, reallocated when it is shorter (every element is written by the caller).
    private static Span<T> Grow<T>(ref T[] buffer, int length)
    {
        if (buffer.Length < length)
        {
            buffer = new T[length];
        }

        return buffer.AsSpan(0, length);
    }

    private Span<float> TimeMajor(ReadOnlySpan<float> window, int frames)
    {
        var result = Grow(ref _timeMajor, Channels * frames);
        for (int c = 0; c < Channels; c++)
        {
            var row = window.Slice(c * frames, frames);
            for (int t = 0; t < frames; t++)
            {
                result[(t * Channels) + c] = row[t];
            }
        }

        return result;
    }
}
