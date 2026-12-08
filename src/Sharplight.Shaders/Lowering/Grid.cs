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
}
