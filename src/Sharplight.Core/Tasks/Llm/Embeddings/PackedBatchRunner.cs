using System.Diagnostics;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Llm.Embeddings;

/// <summary>
/// Runs a packed-sequence graph (<see cref="WellKnown.EmbedGraph"/> / <see cref="WellKnown.ClassifyGraph"/>): sequences are
/// concatenated into batches of at most <see cref="MaxBatchTokens"/> rows and <see cref="MaxBatchSequences"/> sequences, each
/// batch is one forward pass, and the per-sequence output rows are returned in input order. Not thread-safe; callers serialize.
/// </summary>
internal sealed class PackedBatchRunner : IDisposable
{
    private readonly CompiledModel _compiled;
    private readonly Value _tokens, _positions, _rowSpans, _seqSpans;
    private readonly Value? _types, _media, _mediaMask;
    private readonly int _axes;
    private readonly string _output;
    private readonly bool _perToken;
    private readonly RunParameters _run = new();
    private int[] _tokBuf, _posBuf, _typeBuf, _rowBuf, _seqBuf;

    /// <summary>Most tokens per forward pass.</summary>
    public int MaxBatchTokens { get; }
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
                MatrixPrecision = matrixPrecision ?? CompileOptions.MatrixPrecisionFromEnvironment(),
                CacheFor = cacheFor,
                CancellationToken = cancellationToken,
            },
        });
        log?.Invoke($"Compiled '{graph}' for {maxBatchSequences} sequences / {maxBatchTokens} tokens per batch in {sw.ElapsedMilliseconds} ms\n{compiled.Plan.Describe()}");
        return new PackedBatchRunner(compiled, output, maxBatchTokens, maxBatchSequences);
    }

    /// <summary>A runner over an already compiled packed-sequence graph (compiled for <paramref name="maxBatchTokens"/> rows and <paramref name="maxBatchSequences"/> sequences); it owns <paramref name="compiled"/>.</summary>
    public static PackedBatchRunner Create(CompiledModel compiled, string output, int maxBatchTokens, int maxBatchSequences)
        => new(compiled, output, maxBatchTokens, maxBatchSequences);

    private PackedBatchRunner(CompiledModel compiled, string output, int maxTokens, int maxSequences)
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
        _axes = (int)_positions.Shape[-1].Fixed;
        _output = output;
        var o = g.Outputs[output];
        _perToken = o.Shape[0].Symbol == WellKnown.TokenSymbol;
        OutputWidth = (int)o.Shape[-1].Fixed;
        EmbeddingRows = TokenEmbeddingRows.Of(g);
        MaxBatchTokens = maxTokens;
        MaxBatchSequences = maxSequences;
        _tokBuf = new int[maxTokens];
        _posBuf = new int[maxTokens * _axes];
        _typeBuf = new int[maxTokens];
        _rowBuf = new int[maxTokens * 2];
        _seqBuf = new int[maxSequences * 2];
    }

    /// <summary>
    /// Runs all sequences and returns one output per sequence (<see cref="OutputWidth"/> floats, or tokens × width for per-token
    /// graphs). Every sequence must be non-empty and fit <see cref="MaxBatchTokens"/>.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A token id is negative or not below <see cref="EmbeddingRows"/> (checked before any pass runs).</exception>
    public float[][] Run(IReadOnlyList<PackedSequence> sequences)
    {
        foreach (var sequence in sequences)
        {
            TokenEmbeddingRows.Check(sequence.Tokens, EmbeddingRows, nameof(sequences));
        }

        var results = new float[sequences.Count][];
        int i = 0;
        while (i < sequences.Count)
        {
            int start = i;
            int rows = 0;
            while (i < sequences.Count && i - start < MaxBatchSequences)
            {
                int len = sequences[i].Tokens.Length;
                if (len == 0)
                {
                    throw new ArgumentException($"Sequence {i} is empty.");
                }

                if (len > MaxBatchTokens)
                {
                    throw new ArgumentException($"Sequence {i} has {len} tokens; at most {MaxBatchTokens} fit one batch.");
                }

                if (rows + len > MaxBatchTokens)
                {
                    break;
                }

                rows += len;
                i++;
            }
            RunBatch(sequences, start, i - start, rows, results);
        }
        return results;
    }

    private void RunBatch(IReadOnlyList<PackedSequence> seqs, int first, int count, int rows, float[][] results)
    {
        int r = 0;
        float[]? media = null;
        float[]? mask = null;
        int width = 0;
        if (_media is not null)
        {
            // Text rows keep mask 0 and zero media rows.
            width = (int)_media.Shape[-1].Fixed;
            media = new float[(long)rows * width];
            mask = new float[rows];
        }

        for (int s = 0; s < count; s++)
        {
            var seq = seqs[first + s];
            int len = seq.Tokens.Length;
            _seqBuf[s * 2] = r;
            _seqBuf[s * 2 + 1] = len;
            int attend = seq.AttendRows > 0 ? Math.Min(seq.AttendRows, len) : len;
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
                    _posBuf.AsSpan((r + t) * _axes, Math.Min(_axes, 3)).Fill(t);
                }

                _typeBuf[r + t] = seq.TokenTypes is { } tt ? tt[t] : 0;
                _rowBuf[(r + t) * 2] = r;
                _rowBuf[(r + t) * 2 + 1] = attend;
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
            _compiled.SetInput<float>(_media, media);
            _compiled.SetInput<float>(_mediaMask!, mask);
        }

        _compiled.SetInput<int>(_rowSpans, _rowBuf.AsSpan(0, rows * 2));
        _compiled.SetInput<int>(_seqSpans, _seqBuf.AsSpan(0, count * 2));
        _run.Symbols[WellKnown.TokenSymbol] = rows;
        _run.Symbols[WellKnown.SequenceSymbol] = count;
        _compiled.Run(_run);
        var outRows = new float[(long)(_perToken ? rows : count) * OutputWidth];
        _compiled.GetOutput<float>(_output, outRows);
        for (int s = 0; s < count; s++)
        {
            int row0 = _perToken ? _seqBuf[s * 2] : s;
            int n = _perToken ? _seqBuf[s * 2 + 1] : 1;
            results[first + s] = outRows.AsSpan(row0 * OutputWidth, n * OutputWidth).ToArray();
        }
    }

    /// <summary>Releases the compiled graph.</summary>
    public void Dispose() => _compiled.Dispose();
}
