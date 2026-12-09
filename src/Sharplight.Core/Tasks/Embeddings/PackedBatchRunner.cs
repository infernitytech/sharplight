using System.Buffers;
using System.Diagnostics;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Embeddings;

/// <summary>
/// Runs a packed-sequence graph (<see cref="WellKnown.EmbedGraph"/> / <see cref="WellKnown.ClassifyGraph"/>): sequences are
/// concatenated into batches of at most <see cref="MaxBatchTokens"/> rows and <see cref="MaxBatchSequences"/> sequences, each
/// batch is one forward pass, and the per-sequence output rows are returned in input order. A runner whose graph is compiled for more rows than
/// a batch of several sequences fills (<see cref="PackTokens"/> below <see cref="MaxBatchTokens"/>, #2707) runs a sequence longer than
/// <see cref="PackTokens"/> in a pass of its own. Not thread-safe; callers serialize.
/// A graph with an <see cref="InputRole.SequenceRuns"/> input [B, 4] (recurrent ops in their multi-sequence form, e.g. Caduceus' Mamba mixers)
/// gets one run per sequence: (index in the batch as the state slot, first row, rows, first position 0), so each sequence starts from a zero
/// state; its recurrent states need a slot for every sequence of a batch (<see cref="MaxBatchSequences"/>).
/// A graph whose <see cref="InputRole.RowSpans"/> input is [T, 4] (<see cref="PrefixSpans"/>, <see cref="SharesPrefix"/>) takes a shared
/// prefix per call (#2074): its rows lead every pass once, and the sequences marked <see cref="PackedSequence.AfterPrefix"/> continue it
/// (positions after the prefix, attention to the prefix rows), so a prefix common to many sequences is computed once per pass. Only for
/// graphs with one output row per sequence.
/// </summary>
internal sealed class PackedBatchRunner : IDisposable
{
    private readonly CompiledModel _compiled;
    private readonly Value _tokens, _positions, _rowSpans, _seqSpans;
    private readonly Value? _types, _media, _mediaMask, _runs;
    private readonly int _axes;
    private readonly string _output;
    private readonly bool _perToken;
    private readonly int _spanColumns;
    private readonly RunParameters _run = new();
    private int[] _tokBuf, _posBuf, _typeBuf, _rowBuf, _seqBuf, _runBuf;

    /// <summary>Most tokens per forward pass (the rows the graph is compiled for, and so the longest sequence).</summary>
    public int MaxBatchTokens { get; }
    /// <summary>
    /// Most tokens a batch of several sequences fills (at most <see cref="MaxBatchTokens"/>): a sequence longer than this runs in a pass of its
    /// own (#2707).
    /// </summary>
    public int PackTokens { get; }
    /// <summary>Most sequences per forward pass.</summary>
    public int MaxBatchSequences { get; }
    /// <summary>Width of an output row (hidden size or label count).</summary>
    public int OutputWidth { get; }
    /// <summary>Token ids the graph accepts: 0 to <c>EmbeddingRows - 1</c> (the rows of its token embedding table, #611).</summary>
    public int EmbeddingRows { get; }
    /// <summary>The compiled graph.</summary>
    public CompiledModel Compiled => _compiled;
    /// <summary>Whether the graph emits one row per token (pooling "none") instead of one per sequence.</summary>
    public bool PerToken => _perToken;
    /// <summary>Whether a call may pass a shared prefix (the graph's row spans are prefix spans [T, 4], one output row per sequence).</summary>
    public bool SharesPrefix => _spanColumns == PrefixSpans.Columns && !_perToken && _runs is null;

    /// <summary>Compiles graph <paramref name="graph"/> of <paramref name="def"/> for batches of up to <paramref name="maxBatchTokens"/> tokens and <paramref name="maxBatchSequences"/> sequences, reading output <paramref name="output"/>.</summary>
    public static PackedBatchRunner Compile(ModelDefinition def, string graph, string output, IReadOnlyList<DeviceSlot> devices, DeviceSlot? fallback,
        int maxBatchTokens, int maxBatchSequences, IReadOnlySet<string>? disabledFeatures, Func<IComputeDevice, ICompilationCache?>? cacheFor, Action<string>? log,
        MatrixPrecision? matrixPrecision = null, CancellationToken cancellationToken = default)
    {
        var sw = Stopwatch.StartNew();
        var compiled = CompiledModel.Compile(def.Graph(graph), new PlacementOptions
        {
            Devices = devices,
            Fallback = fallback,
            Compile = new CompileOptions
            {
                MaxTokens = maxBatchTokens,
                ContextLength = 1,
                SymbolBounds = new Dictionary<string, long> { [WellKnown.SequenceSymbol] = maxBatchSequences },
                DisabledFeatures = disabledFeatures ?? new HashSet<string>(),
                MatrixPrecision = matrixPrecision ?? MatrixPrecision.Strict,
                CacheFor = cacheFor,
                CancellationToken = cancellationToken,
            },
        });
        log?.Invoke($"Compiled '{graph}' for {maxBatchSequences} sequences / {maxBatchTokens} tokens per batch in {sw.ElapsedMilliseconds} ms\n{compiled.Plan.Describe()}");
        return new PackedBatchRunner(compiled, output, maxBatchTokens, maxBatchSequences);
    }

    /// <summary>
    /// A runner over an already compiled packed-sequence graph (compiled for <paramref name="maxBatchTokens"/> rows and <paramref name="maxBatchSequences"/>
    /// sequences); it owns <paramref name="compiled"/>. Batches of several sequences fill up to <paramref name="packTokens"/> rows when positive and
    /// below <paramref name="maxBatchTokens"/> (<see cref="PackTokens"/>), else up to <paramref name="maxBatchTokens"/>.
    /// </summary>
    public static PackedBatchRunner Create(CompiledModel compiled, string output, int maxBatchTokens, int maxBatchSequences, int packTokens = 0)
        => new(compiled, output, maxBatchTokens, maxBatchSequences, packTokens);

    private PackedBatchRunner(CompiledModel compiled, string output, int maxTokens, int maxSequences, int packTokens = 0)
    {
        _compiled = compiled;
        var g = compiled.Graph;
        _tokens = g.Input(InputRole.TokenIds);
        _positions = g.Input(InputRole.Positions);
        _rowSpans = g.Input(InputRole.RowSpans);
        _seqSpans = g.Input(InputRole.SequenceSpans);
        _types = g.TryInput(InputRole.TokenTypes);
        _media = g.TryInput(InputRole.Embeddings);
        _mediaMask = g.TryInput(InputRole.EmbeddingMask);
        _runs = g.TryInput(InputRole.SequenceRuns);
        _axes = (int)_positions.Shape[-1].Fixed;
        _output = output;
        var o = g.Outputs[output];
        _perToken = o.Shape[0].Symbol == WellKnown.TokenSymbol;
        OutputWidth = (int)o.Shape[-1].Fixed;
        EmbeddingRows = TokenEmbeddingRows.Of(g);
        MaxBatchTokens = maxTokens;
        PackTokens = packTokens > 0 ? Math.Min(packTokens, maxTokens) : maxTokens;
        MaxBatchSequences = maxSequences;
        _tokBuf = new int[maxTokens];
        _posBuf = new int[maxTokens * _axes];
        _typeBuf = new int[maxTokens];
        _spanColumns = (int)_rowSpans.Shape[-1].Fixed;
        _rowBuf = new int[maxTokens * _spanColumns];
        _seqBuf = new int[maxSequences * 2];
        _runBuf = _runs is null ? [] : new int[maxSequences * 4];
    }

    /// <summary>Floats of <paramref name="sequence"/>'s output: <see cref="OutputWidth"/>, or tokens × width for per-token graphs.</summary>
    public int OutputLength(PackedSequence sequence) => (_perToken ? sequence.Tokens.Length : 1) * OutputWidth;

    /// <summary>Floats of all outputs of <paramref name="sequences"/>, back to back (the length <see cref="Run(IReadOnlyList{PackedSequence}, Span{float}, int[])"/> writes).</summary>
    /// <exception cref="ArgumentException">The outputs do not fit one array.</exception>
    public int OutputLength(IReadOnlyList<PackedSequence> sequences)
    {
        long n = 0;
        foreach (var s in sequences)
        {
            n += OutputLength(s);
        }

        return n <= Array.MaxLength ? (int)n : throw new ArgumentException($"The batch's outputs ({n} floats) do not fit one buffer; embed fewer inputs per call.", nameof(sequences));
    }

    /// <summary>
    /// Runs all sequences and returns one output per sequence (<see cref="OutputWidth"/> floats, or tokens × width for per-token
    /// graphs). Every sequence must be non-empty and fit <see cref="MaxBatchTokens"/>. Allocates one array per sequence; the hot paths
    /// write into a pooled block instead (<see cref="Run(IReadOnlyList{PackedSequence}, Span{float}, int[])"/>).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A token id is negative or not below <see cref="EmbeddingRows"/> (checked before any pass runs).</exception>
    public float[][] Run(IReadOnlyList<PackedSequence> sequences)
    {
        Check(sequences, null);
        var results = new float[sequences.Count][];
        int i = 0;
        while (i < sequences.Count)
        {
            int start = i;
            int rows = NextBatch(sequences, ref i, 0);
            int count = i - start;
            int n = (_perToken ? rows : count) * OutputWidth;
            var scratch = ArrayPool<float>.Shared.Rent(n);
            try
            {
                RunBatch(sequences, start, count, rows, null, scratch.AsSpan(0, n));
                int offset = 0;
                for (int s = start; s < i; s++)
                {
                    int len = OutputLength(sequences[s]);
                    results[s] = scratch.AsSpan(offset, len).ToArray();
                    offset += len;
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(scratch);
            }
        }

        return results;
    }

    /// <summary>
    /// Runs all sequences and writes their outputs back to back into <paramref name="destination"/> (sequence i's
    /// <see cref="OutputLength(PackedSequence)"/> floats follow those of sequence i - 1): each forward pass reads its output rows straight into
    /// the destination, so nothing is allocated per sequence. Every sequence must be non-empty and fit <see cref="MaxBatchTokens"/>.
    /// </summary>
    /// <param name="sequences">The inputs.</param>
    /// <param name="destination">Exactly <see cref="OutputLength(IReadOnlyList{PackedSequence})"/> floats.</param>
    /// <param name="prefix">The shared prefix the <see cref="PackedSequence.AfterPrefix"/> sequences continue (<see cref="SharesPrefix"/> graphs), or null.</param>
    /// <exception cref="ArgumentOutOfRangeException">A token id is negative or not below <see cref="EmbeddingRows"/> (checked before any pass runs).</exception>
    /// <exception cref="ArgumentException"><paramref name="destination"/> has the wrong length, or the prefix does not fit the graph or the passes.</exception>
    public void Run(IReadOnlyList<PackedSequence> sequences, Span<float> destination, int[]? prefix = null)
    {
        Check(sequences, prefix);
        int total = OutputLength(sequences);
        if (destination.Length != total)
        {
            throw new ArgumentException($"The destination holds {destination.Length} floats; the outputs take {total}.", nameof(destination));
        }

        int i = 0;
        int offset = 0;
        while (i < sequences.Count)
        {
            int start = i;
            int rows = NextBatch(sequences, ref i, prefix?.Length ?? 0);
            int count = i - start;
            int n = (_perToken ? rows : count) * OutputWidth;
            RunBatch(sequences, start, count, rows, prefix, destination.Slice(offset, n));
            offset += n;
        }
    }

    /// <summary>Runs all sequences into a block rented from <paramref name="pool"/> (<see cref="Run(IReadOnlyList{PackedSequence}, Span{float}, int[])"/>); the caller owns it.</summary>
    public PooledBuffer<float> Run(IReadOnlyList<PackedSequence> sequences, BufferPool pool, int[]? prefix = null)
    {
        var block = pool.Rent<float>(OutputLength(sequences));
        try
        {
            Run(sequences, block.Span, prefix);
            return block;
        }
        catch
        {
            block.Dispose();
            throw;
        }
    }

    private void Check(IReadOnlyList<PackedSequence> sequences, int[]? prefix)
    {
        if (prefix is not null)
        {
            if (!SharesPrefix)
            {
                throw new ArgumentException("The graph takes no shared prefix (its row spans are not prefix spans [T, 4], or it emits rows per token).", nameof(prefix));
            }

            if (prefix.Length == 0 || prefix.Length >= MaxBatchTokens)
            {
                throw new ArgumentException($"The shared prefix has {prefix.Length} tokens; a pass holds {MaxBatchTokens}.", nameof(prefix));
            }

            TokenEmbeddingRows.Check(prefix, EmbeddingRows, nameof(prefix));
        }

        foreach (var sequence in sequences)
        {
            TokenEmbeddingRows.Check(sequence.Tokens, EmbeddingRows, nameof(sequences));
            if (sequence.AfterPrefix && prefix is null)
            {
                throw new ArgumentException("A sequence continues a shared prefix, but the call passes none.", nameof(sequences));
            }
        }
    }

    // Advances i past the sequences of the next batch and returns its rows (without the reserved prefix rows each pass leads with): sequences up
    // to PackTokens rows together, a longer one (up to MaxBatchTokens) alone.
    private int NextBatch(IReadOnlyList<PackedSequence> sequences, ref int i, int reserved)
    {
        int start = i;
        int rows = 0;
        int budget = MaxBatchTokens - reserved;
        int pack = PackTokens - reserved;
        while (i < sequences.Count && i - start < MaxBatchSequences)
        {
            int len = sequences[i].Tokens.Length;
            if (len == 0)
            {
                throw new ArgumentException($"Sequence {i} is empty.");
            }

            if (len > budget)
            {
                throw new ArgumentException(reserved > 0
                    ? $"Sequence {i} has {len} tokens; at most {budget} fit one batch beside the {reserved}-token shared prefix."
                    : $"Sequence {i} has {len} tokens; at most {MaxBatchTokens} fit one batch.");
            }

            if (rows > 0 && rows + len > pack)
            {
                break;
            }

            rows += len;
            i++;
            if (rows >= pack)
            {
                break;
            }
        }

        return rows;
    }

    // Runs one batch (led by the shared prefix's rows, if any) and reads its output rows (sequence order, back to back) into output.
    private void RunBatch(IReadOnlyList<PackedSequence> seqs, int first, int count, int rows, int[]? prefix, Span<float> output)
    {
        int r = 0;
        int shared = prefix?.Length ?? 0;
        rows += shared;
        int w = _spanColumns;
        float[]? media = null;
        float[]? mask = null;
        int width = 0;
        int mediaLength = 0;
        try
        {
            if (_media is not null)
            {
                // Text rows keep mask 0 and zero media rows.
                width = (int)_media.Shape[-1].Fixed;
                mediaLength = checked(rows * width);
                media = ArrayPool<float>.Shared.Rent(mediaLength);
                mask = ArrayPool<float>.Shared.Rent(rows);
                media.AsSpan(0, mediaLength).Clear();
                mask.AsSpan(0, rows).Clear();
            }

            // The shared prefix: rows [0, shared), consecutive positions, its own causal span.
            _rowBuf.AsSpan(0, shared * w).Clear();
            for (int t = 0; t < shared; t++)
            {
                _tokBuf[t] = prefix![t];
                _posBuf.AsSpan(t * _axes, _axes).Clear();
                _posBuf.AsSpan(t * _axes, Math.Min(_axes, 3)).Fill(t);
                _typeBuf[t] = 0;
                _rowBuf[t * w + w - 1] = shared;
            }

            r = shared;
            for (int s = 0; s < count; s++)
            {
                var seq = seqs[first + s];
                int len = seq.Tokens.Length;
                _seqBuf[s * 2] = r;
                _seqBuf[s * 2 + 1] = len;
                if (_runs is not null)
                {
                    // Recurrent ops (Mamba): sequence s runs in state slot s from a zero state (first position 0).
                    _runBuf[s * 4] = s;
                    _runBuf[s * 4 + 1] = r;
                    _runBuf[s * 4 + 2] = len;
                    _runBuf[s * 4 + 3] = 0;
                }

                int attend = seq.AttendRows > 0 ? Math.Min(seq.AttendRows, len) : len;
                int after = seq.AfterPrefix ? shared : 0;   // first position; prefix rows seen
                for (int t = 0; t < len; t++)
                {
                    _tokBuf[r + t] = seq.Tokens[t];
                    if (seq.Positions is { } positions)
                    {
                        positions.AsSpan(t * _axes, _axes).CopyTo(_posBuf.AsSpan((r + t) * _axes, _axes));
                    }
                    else
                    {
                        // Text: the same position on every M-RoPE text axis, zero on the fourth.
                        _posBuf.AsSpan((r + t) * _axes, _axes).Clear();
                        _posBuf.AsSpan((r + t) * _axes, Math.Min(_axes, 3)).Fill(after + t);
                    }

                    _typeBuf[r + t] = seq.TokenTypes is { } tt ? tt[t] : 0;
                    _rowBuf[(r + t) * w + w - 2] = r;
                    _rowBuf[(r + t) * w + w - 1] = attend;
                    if (w == PrefixSpans.Columns)
                    {
                        _rowBuf[(r + t) * w] = 0;
                        _rowBuf[(r + t) * w + 1] = after;
                    }
                }

                if (seq.Media is { } image)
                {
                    if (media is null)
                    {
                        throw new NotSupportedException("The graph takes no media rows.");
                    }

                    for (int t = 0; t < len; t++)
                    {
                        if (image.Rows[t] is >= 0 and var row)
                        {
                            mask![r + t] = 1;
                            image.Embeddings.AsSpan(row * width, width).CopyTo(media.AsSpan((r + t) * width, width));
                        }
                    }
                }

                r += len;
            }
            _compiled.SetInput<int>(_tokens, _tokBuf.AsSpan(0, rows));
            _compiled.SetInput<int>(_positions, _posBuf.AsSpan(0, rows * _axes));
            if (_types is not null)
            {
                _compiled.SetInput<int>(_types, _typeBuf.AsSpan(0, rows));
            }

            if (_media is not null)
            {
                _compiled.SetInput<float>(_media, media.AsSpan(0, mediaLength));
                _compiled.SetInput<float>(_mediaMask!, mask.AsSpan(0, rows));
            }

            _compiled.SetInput<int>(_rowSpans, _rowBuf.AsSpan(0, rows * w));
            _compiled.SetInput<int>(_seqSpans, _seqBuf.AsSpan(0, count * 2));
            if (_runs is not null)
            {
                _compiled.SetInput<int>(_runs, _runBuf.AsSpan(0, count * 4));
            }

            _run.Symbols[WellKnown.TokenSymbol] = rows;
            _run.Symbols[WellKnown.SequenceSymbol] = count;
            _compiled.Run(_run);
            _compiled.GetOutput<float>(_output, output);
        }
        finally
        {
            if (media is not null)
            {
                ArrayPool<float>.Shared.Return(media);
                ArrayPool<float>.Shared.Return(mask!);
            }
        }
    }

    /// <summary>Releases the compiled graph.</summary>
    public void Dispose() => _compiled.Dispose();
}
