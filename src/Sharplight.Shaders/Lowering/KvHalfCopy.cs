using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The f16 copy of a fused Q / K / V projection's K / V columns that its split-f16 GEMM's store (or split-K reduction) writes
/// (<c>Y_HALF</c>, #1705), and which bidirectional attention reads as an f16 cache; also of its query columns when attention's
/// <c>fe</c> may read the queries from it (<c>Q_F16</c>, #1720).
/// </summary>
internal sealed class KvHalfCopy
{
    /// <summary>The projection's f32 output rows (dense rows of <see cref="Columns"/> values in the arena).</summary>
    public required TensorRef Y { get; init; }

    /// <summary>The f16 rows of columns <see cref="Column0"/> to <see cref="Columns"/> - 1 (dense rows of <see cref="Columns"/> - <see cref="Column0"/> halves).</summary>
    public required TensorRef Copy { get; init; }

    /// <summary>Values per row of <see cref="Y"/>.</summary>
    public required long Columns { get; init; }

    /// <summary>
    /// The first column the copy holds: <see cref="KvColumn0"/>, or the first query column when the copy holds the query rows too
    /// (<see cref="HasQueries"/>).
    /// </summary>
    public required long Column0 { get; init; }

    /// <summary>The first K / V column: every K / V row the attention readers read lies at or after it, every query row before it.</summary>
    public required long KvColumn0 { get; init; }

    /// <summary>True when the copy holds the query columns too (<see cref="Column0"/> below <see cref="KvColumn0"/>).</summary>
    public bool HasQueries => Column0 < KvColumn0;

    /// <summary>The attention nodes predicted to read their queries from the copy (empty unless <see cref="HasQueries"/>).</summary>
    public required HashSet<Node> ExpectedQueries { get; init; }

    /// <summary>The attentions of <see cref="ExpectedQueries"/> whose <c>fe</c> reads its queries from the copy, by the steps where it does.</summary>
    public Dictionary<Node, Func<Bindings, bool>> TakenQueries { get; } = [];

    /// <summary>The (attention node, input index) pairs predicted to read K / V rows through the copy.</summary>
    public required HashSet<(Node Node, int Input)> Expected { get; init; }

    /// <summary>The pairs of <see cref="Expected"/> whose attention took its rows from the copy.</summary>
    public HashSet<(Node Node, int Input)> Taken { get; } = [];

    /// <summary>
    /// The runtime scalar holding the cache row of the launch's first row when <see cref="Copy"/> is a single sequence's contiguous f16
    /// KV cache that the store writes in place of the cache write (<c>Y_HALF_RT</c>, #2426, <c>GraphLowerer.SmallMatrixCacheStore</c>);
    /// null for a copy in the arena.
    /// </summary>
    public int? RowSlot { get; init; }

    /// <summary>True once a reader turned out to need the f32 rows of the copy's columns (they are then stored too).</summary>
    public bool Failed { get; set; }

    /// <summary>
    /// True when every reader of the copy's columns took the copy, so that the store skips their f32 rows (<c>Y_HALF</c> 2); set by
    /// <see cref="Settle"/> once the segment is lowered (false until then).
    /// </summary>
    public bool HalfOnly { get; private set; }

    /// <summary>
    /// With <see cref="HalfOnly"/>: the steps at which every reader of the query columns reads them from the copy, so that the store skips
    /// their f32 rows too; null (no step) unless every attention of <see cref="ExpectedQueries"/> took the copy. Set by <see cref="Settle"/>.
    /// </summary>
    public Func<Bindings, bool>? QueryHalfOnly { get; private set; }

    /// <summary>Sets <see cref="HalfOnly"/> and <see cref="QueryHalfOnly"/> from the readers seen while lowering.</summary>
    public void Settle()
    {
        HalfOnly = !Failed && Taken.SetEquals(Expected);
        if (HalfOnly && HasQueries && ExpectedQueries.Count > 0 && ExpectedQueries.SetEquals(TakenQueries.Keys))
        {
            Func<Bindings, bool>[] steps = [.. TakenQueries.Values];
            QueryHalfOnly = b => steps.All(s => s(b));
        }
    }

    /// <summary>True at the steps where the store skips every f32 column of the copy (<c>Y_HALF</c> 2 with <c>Y_HALF_F32</c> = <see cref="Column0"/>).</summary>
    public bool QueriesHalfAt(Bindings b) => QueryHalfOnly?.Invoke(b) ?? false;

    /// <summary>
    /// Macros <paramref name="m"/> with <c>Y_HALF</c> <paramref name="mode"/> (1: every f32 column too, 2: those below <c>Y_HALF_F32</c> only),
    /// <c>Y_HALF_C0</c> and, when the copy holds the query columns, <c>Y_HALF_F32</c>: <see cref="Column0"/> with <paramref name="queries"/>
    /// (no f32 column of the copy), else <see cref="KvColumn0"/> (the query columns' f32 rows too).
    /// </summary>
    public Dictionary<string, string> With(Dictionary<string, string> m, int mode, bool queries = false)
    {
        var macros = new Dictionary<string, string>(m)
        {
            ["Y_HALF"] = mode.ToString(System.Globalization.CultureInfo.InvariantCulture),
            ["Y_HALF_C0"] = Column0.ToString(System.Globalization.CultureInfo.InvariantCulture),
        };
        if (RowSlot is { } slot)
        {
            macros["Y_HALF_RT"] = slot.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }

        if (HasQueries)
        {
            macros["Y_HALF_F32"] = (queries ? Column0 : KvColumn0).ToString(System.Globalization.CultureInfo.InvariantCulture);
        }

        return macros;
    }
}
