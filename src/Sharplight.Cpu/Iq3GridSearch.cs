using Sharplight.Tensors.Grids;
namespace Sharplight.Cpu;

/// <summary>
/// The search tables of ggml's iq3xs_init_impl for the IQ3_XXS (256-entry) and IQ3_S (512-entry) grids: the grid points as odd
/// levels 2l+1, the map from a packed 4 x 3-bit level index to its grid entry, and the nearest-neighbour lists of the off-grid
/// points. Built once on first use; the instances are immutable and safe to share between threads.
/// </summary>
internal sealed class Iq3GridSearch
{
    private const int MapSize = 4096;

    private static readonly Lazy<Iq3GridSearch> s_xxs = new(() => new Iq3GridSearch(DecodeXxsLevels(Iq3XxsGrid.Values), 2));
    private static readonly Lazy<Iq3GridSearch> s_s = new(() => new Iq3GridSearch(DecodeSLevels(Iq3SGrid.Values), 3));

    private Iq3GridSearch(int[] kgrid, int nwant)
    {
        int gridSize = kgrid.Length;
        Grid = new byte[4 * gridSize];
        for (int k = 0; k < gridSize; ++k)
        {
            for (int i = 0; i < 4; ++i)
            {
                int l = (kgrid[k] >> (3 * i)) & 0x7;
                Grid[4 * k + i] = (byte)(2 * l + 1);
            }
        }

        Map = new int[MapSize];
        Array.Fill(Map, -1);
        for (int k = 0; k < gridSize; ++k)
        {
            int index = 0;
            for (int i = 0; i < 4; ++i)
            {
                index |= ((Grid[4 * k + i] - 1) / 2) << (3 * i);
            }

            Map[index] = k;
        }

        // ggml qsorts (d2, j) pairs with a comparator that is a total order (j is unique), so any correct sort reproduces it.
        var keys = new long[gridSize];
        var neighbours = new List<ushort>();
        for (int i = 0; i < MapSize; ++i)
        {
            if (Map[i] >= 0)
            {
                continue;
            }

            for (int j = 0; j < gridSize; ++j)
            {
                int d2 = 0;
                for (int k = 0; k < 4; ++k)
                {
                    int pos = 2 * ((i >> (3 * k)) & 0x7) + 1;
                    int diff = Grid[4 * j + k] - pos;
                    d2 += diff * diff;
                }

                keys[j] = ((long)d2 << 16) | (uint)j;
            }

            Array.Sort(keys);
            int start = neighbours.Count;
            Map[i] = -(start + 1);
            neighbours.Add(0);
            long dist = keys[0] >> 16;
            int nhave = 1;
            for (int j = 0; j < gridSize; ++j)
            {
                if ((keys[j] >> 16) > dist)
                {
                    if (nhave == nwant)
                    {
                        break;
                    }

                    dist = keys[j] >> 16;
                    ++nhave;
                }

                neighbours.Add((ushort)(keys[j] & 0xffff));
            }

            neighbours[start] = (ushort)(neighbours.Count - start - 1);
        }

        Neighbours = neighbours.ToArray();
    }

    /// <summary>The IQ3_XXS tables (grid size 256, neighbours within the two nearest distances).</summary>
    public static Iq3GridSearch Xxs => s_xxs.Value;

    /// <summary>The IQ3_S tables (grid size 512, neighbours within the three nearest distances).</summary>
    public static Iq3GridSearch S => s_s.Value;

    /// <summary>Four bytes per grid entry, each the odd level 2l+1 (1..15) of ggml's kgrid_q3xs.</summary>
    public byte[] Grid { get; }

    /// <summary>ggml's kmap_q3xs: the grid index of a packed level index, or -(offset + 1) of its list in <see cref="Neighbours"/>.</summary>
    public int[] Map { get; }

    /// <summary>ggml's kneighbors_q3xs: per off-grid point a count followed by that many grid indices, nearest first.</summary>
    public ushort[] Neighbours { get; }

    /// <summary>ggml's kgrid_256 from the decoded iq3xxs_grid, whose byte levels are 4, 12, ..., 52, 62.</summary>
    private static int[] DecodeXxsLevels(ReadOnlySpan<uint> values)
    {
        var kgrid = new int[values.Length];
        for (int k = 0; k < values.Length; ++k)
        {
            for (int i = 0; i < 4; ++i)
            {
                int v = (int)((values[k] >> (8 * i)) & 0xff);
                int l = v == 62 ? 7 : (v - 4) / 8;
                kgrid[k] |= l << (3 * i);
            }
        }

        return kgrid;
    }

    /// <summary>ggml's kgrid_512 from the decoded iq3s_grid, whose byte levels are 2l+1.</summary>
    private static int[] DecodeSLevels(ReadOnlySpan<uint> values)
    {
        var kgrid = new int[values.Length];
        for (int k = 0; k < values.Length; ++k)
        {
            for (int i = 0; i < 4; ++i)
            {
                int v = (int)((values[k] >> (8 * i)) & 0xff);
                kgrid[k] |= ((v - 1) / 2) << (3 * i);
            }
        }

        return kgrid;
    }
}
