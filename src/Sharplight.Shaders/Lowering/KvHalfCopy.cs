using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The f16 copy of a fused Q / K / V projection's K / V columns that its split-f16 GEMM's store (or split-K reduction) writes
/// (<c>Y_HALF</c>, #1705), and which bidirectional attention reads as an f16 cache.
/// </summary>
internal sealed class KvHalfCopy
{
    /// <summary>The projection's f32 output rows (dense rows of <see cref="Columns"/> values in the arena).</summary>
    public required TensorRef Y { get; init; }

    /// <summary>The f16 rows of columns <see cref="Column0"/> to <see cref="Columns"/> - 1 (dense rows of <see cref="Columns"/> - <see cref="Column0"/> halves).</summary>
    public required TensorRef Copy { get; init; }

    /// <summary>Values per row of <see cref="Y"/>.</summary>
    public required long Columns { get; init; }

    /// <summary>The first column the copy holds: every K / V row the attention readers read lies at or after it, every query row before it.</summary>
    public required long Column0 { get; init; }

    /// <summary>The (attention node, input index) pairs predicted to read K / V rows through the copy.</summary>
    public required HashSet<(Node Node, int Input)> Expected { get; init; }

    /// <summary>The pairs of <see cref="Expected"/> whose attention took its rows from the copy.</summary>
    public HashSet<(Node Node, int Input)> Taken { get; } = [];

    /// <summary>True once a reader turned out to need the f32 rows of the copy's columns (they are then stored too).</summary>
    public bool Failed { get; set; }

    /// <summary>
    /// True when every reader of the copy's columns took the copy, so that the store skips their f32 rows (<c>Y_HALF</c> 2); set by
    /// <see cref="Settle"/> once the segment is lowered (false until then).
    /// </summary>
    public bool HalfOnly { get; private set; }

    /// <summary>Sets <see cref="HalfOnly"/> from the readers seen while lowering.</summary>
    public void Settle() => HalfOnly = !Failed && Taken.SetEquals(Expected);

    /// <summary>Macros <paramref name="m"/> with <c>Y_HALF</c> <paramref name="mode"/> (1: every f32 column too, 2: those below <see cref="Column0"/> only) and <c>Y_HALF_C0</c>.</summary>
    public Dictionary<string, string> With(Dictionary<string, string> m, int mode)
        => new(m)
        {
            ["Y_HALF"] = mode.ToString(System.Globalization.CultureInfo.InvariantCulture),
            ["Y_HALF_C0"] = Column0.ToString(System.Globalization.CultureInfo.InvariantCulture),
        };
}
