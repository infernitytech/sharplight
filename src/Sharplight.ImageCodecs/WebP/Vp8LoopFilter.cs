namespace Sharplight.ImageCodecs.WebP;

/// <summary>
/// VP8 in-loop deblocking filters (RFC 6386 section 15) in libwebp's formulation. "Step" is the distance between the pixels
/// across the edge, "advance" the distance between successive edge positions.
/// </summary>
internal static class Vp8LoopFilter
{
    /// <summary>Simple filter across a 16-pixel macroblock or inner edge.</summary>
    public static void SimpleEdge(byte[] p, int position, int step, int advance, int threshold)
    {
        int threshold2 = 2 * threshold + 1;
        for (int i = 0; i < 16; i++)
        {
            int at = position + i * advance;
            if (NeedsFilter(p, at, step, threshold2))
            {
                FilterCommon2(p, at, step);
            }
        }
    }

    /// <summary>Normal filter across a macroblock edge (modifies up to three pixels on each side).</summary>
    public static void MacroblockEdge(byte[] p, int position, int step, int advance, int count, int threshold, int interior, int hevThreshold)
    {
        int threshold2 = 2 * threshold + 1;
        for (int i = 0; i < count; i++)
        {
            int at = position + i * advance;
            if (!NeedsFilterNormal(p, at, step, threshold2, interior))
            {
                continue;
            }

            if (HighEdgeVariance(p, at, step, hevThreshold))
            {
                FilterCommon2(p, at, step);
            }
            else
            {
                FilterMacroblock6(p, at, step);
            }
        }
    }

    /// <summary>Normal filter across an inner sub-block edge (modifies up to two pixels on each side).</summary>
    public static void InnerEdge(byte[] p, int position, int step, int advance, int count, int threshold, int interior, int hevThreshold)
    {
        int threshold2 = 2 * threshold + 1;
        for (int i = 0; i < count; i++)
        {
            int at = position + i * advance;
            if (!NeedsFilterNormal(p, at, step, threshold2, interior))
            {
                continue;
            }

            if (HighEdgeVariance(p, at, step, hevThreshold))
            {
                FilterCommon2(p, at, step);
            }
            else
            {
                FilterInner4(p, at, step);
            }
        }
    }

    private static void FilterCommon2(byte[] p, int at, int step)
    {
        int p1 = p[at - 2 * step];
        int p0 = p[at - step];
        int q0 = p[at];
        int q1 = p[at + step];
        int a = 3 * (q0 - p0) + ClampSigned8(p1 - q1);
        int a1 = ClampSigned5((a + 4) >> 3);
        int a2 = ClampSigned5((a + 3) >> 3);
        p[at - step] = ClampPixel(p0 + a2);
        p[at] = ClampPixel(q0 - a1);
    }

    private static void FilterInner4(byte[] p, int at, int step)
    {
        int p1 = p[at - 2 * step];
        int p0 = p[at - step];
        int q0 = p[at];
        int q1 = p[at + step];
        int a = 3 * (q0 - p0);
        int a1 = ClampSigned5((a + 4) >> 3);
        int a2 = ClampSigned5((a + 3) >> 3);
        int a3 = (a1 + 1) >> 1;
        p[at - 2 * step] = ClampPixel(p1 + a3);
        p[at - step] = ClampPixel(p0 + a2);
        p[at] = ClampPixel(q0 - a1);
        p[at + step] = ClampPixel(q1 - a3);
    }

    private static void FilterMacroblock6(byte[] p, int at, int step)
    {
        int p2 = p[at - 3 * step];
        int p1 = p[at - 2 * step];
        int p0 = p[at - step];
        int q0 = p[at];
        int q1 = p[at + step];
        int q2 = p[at + 2 * step];
        int a = ClampSigned8(3 * (q0 - p0) + ClampSigned8(p1 - q1));
        int a1 = (27 * a + 63) >> 7;
        int a2 = (18 * a + 63) >> 7;
        int a3 = (9 * a + 63) >> 7;
        p[at - 3 * step] = ClampPixel(p2 + a3);
        p[at - 2 * step] = ClampPixel(p1 + a2);
        p[at - step] = ClampPixel(p0 + a1);
        p[at] = ClampPixel(q0 - a1);
        p[at + step] = ClampPixel(q1 - a2);
        p[at + 2 * step] = ClampPixel(q2 - a3);
    }

    private static bool HighEdgeVariance(byte[] p, int at, int step, int threshold)
    {
        int p1 = p[at - 2 * step];
        int p0 = p[at - step];
        int q0 = p[at];
        int q1 = p[at + step];
        return Math.Abs(p1 - p0) > threshold || Math.Abs(q1 - q0) > threshold;
    }

    private static bool NeedsFilter(byte[] p, int at, int step, int threshold2)
    {
        int p1 = p[at - 2 * step];
        int p0 = p[at - step];
        int q0 = p[at];
        int q1 = p[at + step];
        return 4 * Math.Abs(p0 - q0) + Math.Abs(p1 - q1) <= threshold2;
    }

    private static bool NeedsFilterNormal(byte[] p, int at, int step, int threshold2, int interior)
    {
        int p3 = p[at - 4 * step];
        int p2 = p[at - 3 * step];
        int p1 = p[at - 2 * step];
        int p0 = p[at - step];
        int q0 = p[at];
        int q1 = p[at + step];
        int q2 = p[at + 2 * step];
        int q3 = p[at + 3 * step];
        if (4 * Math.Abs(p0 - q0) + Math.Abs(p1 - q1) > threshold2)
        {
            return false;
        }

        return Math.Abs(p3 - p2) <= interior && Math.Abs(p2 - p1) <= interior && Math.Abs(p1 - p0) <= interior
            && Math.Abs(q3 - q2) <= interior && Math.Abs(q2 - q1) <= interior && Math.Abs(q1 - q0) <= interior;
    }

    private static int ClampSigned8(int v) => v < -128 ? -128 : v > 127 ? 127 : v;

    private static int ClampSigned5(int v) => v < -16 ? -16 : v > 15 ? 15 : v;

    private static byte ClampPixel(int v) => (byte)(v < 0 ? 0 : v > 255 ? 255 : v);
}
