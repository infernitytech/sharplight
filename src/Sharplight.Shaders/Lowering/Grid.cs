namespace Sharplight.Shaders.Lowering;

/// <summary>Number of workgroups of a dispatch.</summary>
/// <param name="X">Workgroups along x.</param>
/// <param name="Y">Workgroups along y.</param>
/// <param name="Z">Workgroups along z.</param>
internal readonly record struct Grid(uint X, uint Y = 1, uint Z = 1)
{
    /// <summary>Ceiling division <paramref name="n"/> / <paramref name="d"/>, at least 1 (a dispatch always has a workgroup).</summary>
    public static uint Div(long n, long d) => (uint)Math.Max(1, (n + d - 1) / d);

    /// <summary>Workgroups along y and z of a folded row grid (#2467): the 65,535 CUDA and many Vulkan devices allow.</summary>
    public const uint RowFold = 65535;

    /// <summary>
    /// The grid of a per-(x, row) kernel over <paramref name="rows"/> rows: rows on y, and past <see cref="RowFold"/> folded into z
    /// (row = y + z · RowFold; the kernel's <c>FOLDED_ROW</c>, attention.slang), whose workgroups past the rows leave at once.
    /// </summary>
    /// <param name="x">Workgroups along x (heads).</param>
    /// <param name="rows">Rows.</param>
    public static Grid Rows(long x, long rows) => rows <= RowFold ? new((uint)x, (uint)Math.Max(0, rows)) : new((uint)x, RowFold, Div(rows, RowFold));

    /// <summary>
    /// The grid of <c>fa_mqa</c> (#2472): <paramref name="groups"/> workgroups per row on x, rows on y and the key ranges on z; past
    /// <see cref="RowFold"/> rows the row planes go to x (x = group + plane · groups, row = y + plane · RowFold), whose rows past the
    /// launch leave at once, so z stays free for the key ranges.
    /// </summary>
    /// <param name="groups">Workgroups per row and key range (<c>DEC_GROUPS</c>).</param>
    /// <param name="rows">Rows.</param>
    /// <param name="splits">Key ranges per row.</param>
    public static Grid DecodeRows(long groups, long rows, long splits)
        => rows <= RowFold ? new((uint)groups, (uint)Math.Max(0, rows), (uint)splits) : new((uint)(groups * Div(rows, RowFold)), RowFold, (uint)splits);

    /// <summary>
    /// The grid of a batched flash form (#2472; <c>SEQ_ROWS</c>: <c>fa</c> / <c>fe</c> / <c>fes</c>): <paramref name="x"/> heads,
    /// <paramref name="blocks"/> query blocks of a sequence on y and <paramref name="units"/> sequences x key ranges on z; past
    /// <see cref="RowFold"/> units the z planes go to y (y = block + plane · blocks; the kernel's <c>SEQ_UNFOLD</c>), whose units past
    /// the launch leave at once.
    /// </summary>
    /// <param name="x">Workgroups along x (heads).</param>
    /// <param name="blocks">Query blocks of one sequence.</param>
    /// <param name="units">Sequences x key ranges.</param>
    public static Grid Sequences(long x, long blocks, long units)
    {
        if (units <= RowFold)
        {
            return new((uint)x, (uint)blocks, (uint)Math.Max(0, units));
        }

        long y = blocks * Div(units, RowFold);
        if (y > RowFold)
        {
            throw new NotSupportedException($"A batched attention launch of {units} sequences x key ranges with {blocks} query blocks each exceeds the grid limits.");
        }

        return new((uint)x, (uint)y, RowFold);
    }
}
