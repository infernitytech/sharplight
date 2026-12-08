using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>Splits the rows of a tensor's last axis into contiguous chunks for a row-parallel op.</summary>
internal static class RowChunks
{
    private const long MinChunkElements = 16384;

    /// <summary>
    /// Reads the row count and width of <paramref name="x"/> and splits the rows evenly over the chunks. The op's body processes rows
    /// <c>[c * per, min(rows, (c + 1) * per))</c> for chunk <c>c</c>.
    /// </summary>
    /// <param name="x">The tensor whose rows are processed.</param>
    /// <param name="p">The run parameters resolving the symbolic dimensions.</param>
    /// <param name="rows">The number of rows.</param>
    /// <param name="cols">The elements per row.</param>
    /// <param name="per">The rows per chunk; 0 when there is nothing to do.</param>
    /// <returns>The number of chunks, 0 when <paramref name="x"/> has no elements.</returns>
    public static int Plan(TRef x, RunParameters p, out long rows, out long cols, out long per)
    {
        rows = x.Rows(p);
        cols = x.Cols(p);
        per = 0;
        if (rows == 0 || cols == 0)
        {
            return 0;
        }

        int chunks = (int)Math.Min(rows, CpuParallel.Chunks(rows * cols, MinChunkElements));
        per = (rows + chunks - 1) / chunks;
        return chunks;
    }
}
