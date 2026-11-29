using System.Runtime.CompilerServices;
using Sharplight.Tensors.Grids;
namespace Sharplight.Cpu;

/// <summary>
/// The search tables of ggml's iq2xs_init_impl for the IQ2_XXS (256-entry), IQ2_XS (512-entry), IQ2_S (1024-entry) and IQ1_S / IQ1_M
/// (2048-entry) grids: the grid points as odd levels 2l+1, the map from a packed 8 x 2-bit level index to its grid entry, and the
/// nearest-neighbour lists of the off-grid points. Built once on first use; the instances are immutable and safe to share between threads.
/// </summary>
internal sealed class Iq2GridSearch
{
    /// <summary>ggml's kmap_size: one past the largest packed index of eight 2-bit levels below 3 (0xAAAA), rounded up as in ggml.</summary>
    private const int MapSize = 43692;

    private static readonly Lazy<Iq2GridSearch> s_xxs = new(() => new Iq2GridSearch(DecodeUnsignedLevels(Iq2XxsGrid.Values), 2));
    private static readonly Lazy<Iq2GridSearch> s_xs = new(() => new Iq2GridSearch(DecodeUnsignedLevels(Iq2XsGrid.Values), 2));
    private static readonly Lazy<Iq2GridSearch> s_s = new(() => new Iq2GridSearch(DecodeUnsignedLevels(Iq2SGrid.Values), 1));
    private static readonly Lazy<Iq2GridSearch> s_iq1 = new(() => new Iq2GridSearch(DecodeSignedLevels(Iq1SGrid.Values), 3));

    /// <summary>
    /// Builds the tables from ggml's compact kgrid (eight 2-bit levels per entry). ggml computes neighbour lists for every off-grid
    /// index below <see cref="MapSize"/>, including those with a level 3 that no quantizer looks up; only the 3^8 indices with levels
    /// 0..2 are built here, each with the same list as ggml (the lists do not depend on each other).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private Iq2GridSearch(int[] kgrid, int nwant)
    {
        int gridSize = kgrid.Length;
        Grid = new byte[8 * gridSize];
        for (int k = 0; k < gridSize; ++k)
        {
            for (int i = 0; i < 8; ++i)
            {
                int l = (kgrid[k] >> (2 * i)) & 0x3;
                Grid[8 * k + i] = (byte)(2 * l + 1);
            }
        }

        Map = new int[MapSize];
        Array.Fill(Map, -1);
        for (int k = 0; k < gridSize; ++k)
        {
            Map[kgrid[k]] = k;
        }

        // ggml qsorts (d2, j) pairs with a comparator that is a total order (j is unique) and keeps the entries of the nwant smallest
        // distances. The distances are small (at most 8 * 4^2), so a histogram finds those distances and a scan per distance emits the
        // indices in ascending j, which is the sorted order.
        const int maxDistance = 8 * 16;
        var dist = new int[gridSize];
        var histogram = new int[maxDistance + 1];
        var chosen = new int[nwant];
        var neighbours = new List<ushort>();
        var pos = new int[8];
        for (int i = 0; i < MapSize; ++i)
        {
            if (Map[i] >= 0 || !HasLevelsBelowThree(i))
            {
                continue;
            }

            for (int k = 0; k < 8; ++k)
            {
                pos[k] = 2 * ((i >> (2 * k)) & 0x3) + 1;
            }

            Array.Clear(histogram);
            for (int j = 0; j < gridSize; ++j)
            {
                int d2 = 0;
                for (int k = 0; k < 8; ++k)
                {
                    int diff = Grid[8 * j + k] - pos[k];
                    d2 += diff * diff;
                }

                dist[j] = d2;
                histogram[d2]++;
            }

            int nhave = 0;
            for (int d = 0; d <= maxDistance && nhave < nwant; ++d)
            {
                if (histogram[d] > 0)
                {
                    chosen[nhave++] = d;
                }
            }

            int start = neighbours.Count;
            Map[i] = -(start + 1);
            neighbours.Add(0);
            for (int c = 0; c < nhave; ++c)
            {
                for (int j = 0; j < gridSize; ++j)
                {
                    if (dist[j] == chosen[c])
                    {
                        neighbours.Add((ushort)j);
                    }
                }
            }

            neighbours[start] = (ushort)(neighbours.Count - start - 1);
        }

        Neighbours = neighbours.ToArray();
    }

    /// <summary>The IQ2_XXS tables (grid size 256, neighbours within the two nearest distances).</summary>
    public static Iq2GridSearch Xxs => s_xxs.Value;

    /// <summary>The IQ2_XS tables (grid size 512, neighbours within the two nearest distances).</summary>
    public static Iq2GridSearch Xs => s_xs.Value;

    /// <summary>The IQ2_S tables (grid size 1024, neighbours at the nearest distance).</summary>
    public static Iq2GridSearch S => s_s.Value;

    /// <summary>The IQ1_S / IQ1_M tables (grid size 2048, neighbours within the three nearest distances).</summary>
    public static Iq2GridSearch Iq1 => s_iq1.Value;

    /// <summary>Eight bytes per grid entry, each the odd level 2l+1 (1, 3 or 5) of ggml's kgrid_q2xs.</summary>
    public byte[] Grid { get; }

    /// <summary>
    /// ggml's kmap_q2xs: the grid index of a packed level index, or -(offset + 1) of its list in <see cref="Neighbours"/> (-1 for the
    /// indices with a level 3, which are never looked up).
    /// </summary>
    public int[] Map { get; }

    /// <summary>ggml's kneighbors_q2xs: per off-grid point a count followed by that many grid indices, nearest first.</summary>
    public ushort[] Neighbours { get; }

    /// <summary>Whether all eight 2-bit levels of a packed index are below 3.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool HasLevelsBelowThree(int index)
    {
        for (int k = 0; k < 8; ++k)
        {
            if (((index >> (2 * k)) & 0x3) == 3)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>ggml's kgrid_2bit_* from a decoded iq2 grid, whose byte levels 0x08, 0x19 and 0x2b are the levels 0, 1 and 2.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int[] DecodeUnsignedLevels(ReadOnlySpan<ulong> values)
    {
        var kgrid = new int[values.Length];
        for (int k = 0; k < values.Length; ++k)
        {
            for (int i = 0; i < 8; ++i)
            {
                int v = (int)((values[k] >> (8 * i)) & 0xff);
                int l = v == 0x08 ? 0 : v == 0x19 ? 1 : v == 0x2b ? 2 : throw new InvalidOperationException($"Unexpected iq2 grid level 0x{v:X2}.");
                kgrid[k] |= l << (2 * i);
            }
        }

        return kgrid;
    }

    /// <summary>ggml's kgrid_1bit_2048 from the decoded iq1s grid, whose signed byte levels -1, 0 and 1 are the levels 0, 1 and 2.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int[] DecodeSignedLevels(ReadOnlySpan<ulong> values)
    {
        var kgrid = new int[values.Length];
        for (int k = 0; k < values.Length; ++k)
        {
            for (int i = 0; i < 8; ++i)
            {
                int l = (sbyte)(byte)(values[k] >> (8 * i)) + 1;
                kgrid[k] |= l << (2 * i);
            }
        }

        return kgrid;
    }
}
