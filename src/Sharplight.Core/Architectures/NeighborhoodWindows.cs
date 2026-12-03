namespace Sharplight.Architectures;

/// <summary>
/// The constants of (dilated) 2-D neighborhood attention as NATTEN computes it (<c>natten2dqkrpb</c> / <c>natten2dav</c>, used by DiNAT and NAT): every query
/// attends to a kernel × kernel neighbourhood on a grid dilated by <c>dilation</c>, centred on the query where possible and shifted inwards at the borders
/// (NATTEN's <c>get_window_start</c>), with a relative position bias read from a [2k - 1, 2k - 1] table at NATTEN's <c>get_pb_start</c> offset.
/// </summary>
/// <remarks>
/// A dilated neighbourhood is the plain (dilation 1) neighbourhood on the sub-grid of positions congruent to the query modulo the dilation, so every window
/// holds kernel positions per axis as long as each sub-grid has at least kernel positions (the length is at least kernel × dilation, which DiNAT's layers
/// ensure by zero padding).
/// </remarks>
internal static class NeighborhoodWindows
{
    /// <summary>The first key position of the window of <paramref name="index"/> along an axis of <paramref name="length"/> positions (NATTEN's <c>get_window_start</c>).</summary>
    public static int Start(int index, int length, int kernel, int dilation)
    {
        int n = kernel / 2;
        if (dilation <= 1)
        {
            return Math.Max(index - n, 0) + (index + n >= length ? length - index - n - 1 : 0);
        }

        if (index - (n * dilation) < 0)
        {
            return index % dilation;
        }

        if (index + (n * dilation) >= length)
        {
            int imodd = index % dilation;
            int a = length / dilation * dilation;
            int b = length - a;
            return imodd < b ? length - b + imodd - (2 * n * dilation) : a + imodd - (kernel * dilation);
        }

        return index - (n * dilation);
    }

    /// <summary>The first relative-position-bias offset (of 2k - 1) of the window of <paramref name="index"/> (NATTEN's <c>get_pb_start</c>).</summary>
    public static int BiasStart(int index, int length, int kernel, int dilation)
    {
        int n = kernel / 2;
        if (dilation <= 1)
        {
            return n + (index < n ? n - index : 0) + (index + n >= length ? length - index - 1 - n : 0);
        }

        if (index - (n * dilation) < 0)
        {
            return kernel - 1 - (index / dilation);
        }

        if (index + (n * dilation) >= length)
        {
            return (length - index - 1) / dilation;
        }

        return n;
    }

    /// <summary>
    /// For the queries <paramref name="first"/> .. <paramref name="first"/> + <paramref name="count"/> - 1 (row-major) of a height × width grid: the row of each of
    /// their kernel² keys, query-major and then row-major within the window.
    /// </summary>
    public static int[] Keys(int height, int width, int kernel, int dilation, int first, int count)
    {
        int kk = kernel * kernel;
        var keys = new int[count * kk];
        for (int q = 0; q < count; q++)
        {
            int i = (first + q) / width;
            int j = (first + q) % width;
            int si = Start(i, height, kernel, dilation);
            int sj = Start(j, width, kernel, dilation);
            for (int ki = 0; ki < kernel; ki++)
            {
                for (int kj = 0; kj < kernel; kj++)
                {
                    keys[(q * kk) + (ki * kernel) + kj] = ((si + (ki * dilation)) * width) + sj + (kj * dilation);
                }
            }
        }

        return keys;
    }

    /// <summary>The entry of the flattened [2k - 1, 2k - 1] bias table of every key of <see cref="Keys"/> (same order).</summary>
    public static int[] Biases(int height, int width, int kernel, int dilation, int first, int count)
    {
        int kk = kernel * kernel;
        int side = (2 * kernel) - 1;
        var biases = new int[count * kk];
        for (int q = 0; q < count; q++)
        {
            int i = (first + q) / width;
            int j = (first + q) % width;
            int pi = BiasStart(i, height, kernel, dilation);
            int pj = BiasStart(j, width, kernel, dilation);
            for (int ki = 0; ki < kernel; ki++)
            {
                for (int kj = 0; kj < kernel; kj++)
                {
                    biases[(q * kk) + (ki * kernel) + kj] = ((pi + ki) * side) + pj + kj;
                }
            }
        }

        return biases;
    }
}
