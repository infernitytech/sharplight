namespace Sharplight.Architectures;

/// <summary>Index tables for partitioning a square grid of rows into padded windows.</summary>
internal static class WindowLayout
{
    /// <summary>
    /// For a g × g grid in windows of side s (padded): the source row of each window-major slot (g² = the zero row past the grid) and, per grid row, its slot.
    /// </summary>
    internal static (int[] Into, int[] Back) WindowIndices(int g, int s)
    {
        int perAxis = (g + s - 1) / s;
        var into = new int[perAxis * perAxis * s * s];
        var back = new int[g * g];
        int slot = 0;
        for (int wy = 0; wy < perAxis; wy++)
        {
            for (int wx = 0; wx < perAxis; wx++)
            {
                for (int y = 0; y < s; y++)
                {
                    for (int x = 0; x < s; x++, slot++)
                    {
                        int row = wy * s + y;
                        int col = wx * s + x;
                        bool inside = row < g && col < g;
                        into[slot] = inside ? row * g + col : g * g;
                        if (inside)
                        {
                            back[row * g + col] = slot;
                        }
                    }
                }
            }
        }

        return (into, back);
    }
}
