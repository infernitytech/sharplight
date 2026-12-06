namespace Sharplight.Vision;

/// <summary>
/// One-dimensional resampling weights with PyTorch's <c>interpolate</c> semantics (align_corners off), used to resize images and learned
/// position grids or tables. A 2-D resize is separable: rows, then columns.
/// </summary>
public static class ImageResampling
{
    /// <summary>
    /// Dense weights [<paramref name="outSize"/>, <paramref name="inSize"/>] of an antialiased bicubic resize (PIL, and PyTorch's
    /// <c>mode="bicubic", antialias=True</c>; Keys kernel a = −0.5, widened by the scale when shrinking). Equal sizes give the identity.
    /// </summary>
    /// <param name="inSize">Source length.</param>
    /// <param name="outSize">Target length.</param>
    public static float[] AntialiasedBicubic(int inSize, int outSize) => Dense(inSize, outSize, ImageResampleFilter.Bicubic);

    /// <summary>
    /// Dense weights [<paramref name="outSize"/>, <paramref name="inSize"/>] of an antialiased Lanczos resize (Pillow's <c>LANCZOS</c>: three
    /// lobes, widened by the scale when shrinking). Equal sizes give the identity.
    /// </summary>
    /// <param name="inSize">Source length.</param>
    /// <param name="outSize">Target length.</param>
    public static float[] AntialiasedLanczos(int inSize, int outSize) => Dense(inSize, outSize, ImageResampleFilter.Lanczos);

    private static float[] Dense(int inSize, int outSize, ImageResampleFilter filter)
    {
        var (start, count, w, max) = Coefficients(inSize, outSize, filter);
        var m = new float[(long)outSize * inSize];
        for (int o = 0; o < outSize; o++)
        {
            for (int i = 0; i < count[o]; i++)
            {
                m[(long)o * inSize + start[o] + i] = w[o * max + i];
            }
        }

        return m;
    }

    /// <summary>
    /// Dense weights [<paramref name="outSize"/>, <paramref name="inSize"/>] of PyTorch's <c>mode="linear"</c> resize (two taps, source
    /// coordinate (o + 0.5)·in/out − 0.5 clamped at 0, no antialiasing). Equal sizes give the identity.
    /// </summary>
    /// <param name="inSize">Source length.</param>
    /// <param name="outSize">Target length.</param>
    public static float[] Linear(int inSize, int outSize)
    {
        var m = new float[(long)outSize * inSize];
        double scale = (double)inSize / outSize;
        for (int o = 0; o < outSize; o++)
        {
            double src = Math.Max((o + 0.5) * scale - 0.5, 0);
            int i0 = Math.Min((int)Math.Floor(src), inSize - 1);
            int i1 = Math.Min(i0 + 1, inSize - 1);
            double l1 = src - i0;
            m[(long)o * inSize + i0] += (float)(1 - l1);
            m[(long)o * inSize + i1] += (float)l1;
        }

        return m;
    }

    // Pillow's filters (libImaging/Resample.c), expression for expression so the coefficients match it to the last bit.
    private static double Sinc(double x)
    {
        if (x == 0.0)
        {
            return 1.0;
        }

        x *= Math.PI;
        return Math.Sin(x) / x;
    }

    private static double Lanczos3(double x) => x >= -3.0 && x < 3.0 ? Sinc(x) * Sinc(x / 3) : 0.0;

    private static double Cubic(double x)
    {
        const double a = -0.5;
        if (x < 0.0)
        {
            x = -x;
        }

        if (x < 1.0)
        {
            return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
        }

        if (x < 2.0)
        {
            return (((x - 5) * x + 8) * x - 4) * a;
        }

        return 0.0;
    }

    // PyTorch's antialiased bicubic kernel (aten/src/ATen/native/UpSample.h: cubic_convolution1 / cubic_convolution2 with a = -0.5).
    private static double TorchCubic(double x)
    {
        const double a = -0.5;
        x = Math.Abs(x);
        if (x < 1.0)
        {
            return ((a + 2) * x - (a + 3)) * x * x + 1;
        }

        if (x < 2.0)
        {
            return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
        }

        return 0.0;
    }

    private static double Triangle(double x)
    {
        if (x < 0.0)
        {
            x = -x;
        }

        return x < 1.0 ? 1.0 - x : 0.0;
    }

    /// <summary>Sparse antialiased bicubic (or bilinear, also without antialiasing) taps: per output, the first source index, the tap count and the weights (Max per output).</summary>
    internal static (int[] Start, int[] Count, float[] Weights, int Max) Coefficients(int inSize, int outSize, ImageResampleFilter filter = ImageResampleFilter.Bicubic)
    {
        var (start, count, w, max) = Coefficients64(inSize, outSize, filter);
        var single = new float[w.Length];
        for (int i = 0; i < w.Length; i++)
        {
            single[i] = (float)w[i];
        }

        return (start, count, single, max);
    }

    /// <summary>
    /// <see cref="Coefficients"/> in double precision: Pillow's <c>precompute_coeffs</c> (libImaging/Resample.c) for the box (0, inSize) — the same
    /// support, rounding of the tap range, kernel arguments ((i + xmin − center + 0.5) · (1 / filterscale)) and normalization. Taps past Count are 0.
    /// </summary>
    /// <remarks>
    /// With <paramref name="torchvision"/> the bicubic kernel's outer piece is PyTorch's expression (<c>cubic_convolution2</c>:
    /// ((a·x − 5a)·x + 8a)·x − 4a) instead of Pillow's (((x − 5)·x + 8)·x − 4)·a, which rounds differently in the last bits.
    /// </remarks>
    internal static (int[] Start, int[] Count, double[] Weights, int Max) Coefficients64(int inSize, int outSize, ImageResampleFilter filter, bool torchvision = false)
    {
        double scale = (double)inSize / outSize;
        double filterScale = filter == ImageResampleFilter.BilinearNoAntialias ? 1.0 : Math.Max(scale, 1.0);
        bool bilinear = filter is ImageResampleFilter.Bilinear or ImageResampleFilter.BilinearNoAntialias;
        bool lanczos = filter == ImageResampleFilter.Lanczos;
        double support = (bilinear ? 1.0 : lanczos ? 3.0 : 2.0) * filterScale;
        int max = (int)Math.Ceiling(support) * 2 + 1;
        var start = new int[outSize];
        var count = new int[outSize];
        var w = new double[outSize * max];
        double ss = 1.0 / filterScale;
        for (int x = 0; x < outSize; x++)
        {
            double center = (x + 0.5) * scale;
            int xmin = Math.Max((int)(center - support + 0.5), 0);
            int xmax = Math.Min((int)(center + support + 0.5), inSize) - xmin;
            double sum = 0;
            var k = w.AsSpan(x * max, max);
            for (int i = 0; i < xmax; i++)
            {
                double distance = (i + xmin - center + 0.5) * ss;
                k[i] = bilinear ? Triangle(distance) : lanczos ? Lanczos3(distance) : torchvision ? TorchCubic(distance) : Cubic(distance);
                sum += k[i];
            }

            for (int i = 0; i < xmax && sum != 0.0; i++)
            {
                k[i] /= sum;
            }

            start[x] = xmin;
            count[x] = Math.Max(xmax, 0);
        }

        return (start, count, w, max);
    }

    /// <summary>Bits of the fixed-point coefficients of Pillow's 8-bit resampling (<c>PRECISION_BITS</c> = 32 − 8 − 2).</summary>
    internal const int PillowPrecisionBits = 32 - 8 - 2;

    /// <summary>
    /// <see cref="Coefficients64"/> as Pillow's 8-bit fixed-point coefficients (<c>normalize_coeffs_8bpc</c>: scaled by 2^22 and rounded half away
    /// from zero, each tap on its own, so a row's taps need not sum to exactly 2^22).
    /// </summary>
    internal static (int[] Start, int[] Count, int[] Weights, int Max) FixedCoefficients(int inSize, int outSize, ImageResampleFilter filter)
    {
        var (start, count, w, max) = Coefficients64(inSize, outSize, filter);
        var fixedPoint = new int[w.Length];
        for (int i = 0; i < w.Length; i++)
        {
            double v = w[i] * (1 << PillowPrecisionBits);
            fixedPoint[i] = (int)(v < 0 ? -0.5 + v : 0.5 + v);
        }

        return (start, count, fixedPoint, max);
    }

    /// <summary>The largest fraction-bit count of PyTorch's int16 resize coefficients (it searches below 22, Pillow's <see cref="PillowPrecisionBits"/>).</summary>
    private const int TorchvisionPrecisionLimit = 22;

    /// <summary>
    /// The coefficients of PyTorch's antialiased uint8 resize (torchvision's <c>resize(uint8 tensor, antialias=True)</c>,
    /// <c>_compute_index_ranges_int16_weights</c> in aten/src/ATen/native/cpu/UpSampleKernel.cpp, Pillow-SIMD style): the normalized double weights
    /// scaled by 2^Precision and rounded half away from zero into int16, where Precision is the largest count below 22 for which
    /// 0.5 + w_max · 2^(Precision + 1) stays below 2^15 (w_max the largest weight of the whole axis).
    /// </summary>
    internal static (int[] Start, int[] Count, int[] Weights, int Max, int Precision) Int16Coefficients(int inSize, int outSize, ImageResampleFilter filter)
    {
        var (start, count, w, max) = Coefficients64(inSize, outSize, filter, torchvision: true);
        double wMax = 0.0;
        foreach (double v in w)
        {
            wMax = Math.Max(wMax, v);
        }

        int precision = 0;
        for (; precision < TorchvisionPrecisionLimit; precision++)
        {
            int next = (int)(0.5 + wMax * (1 << (precision + 1)));
            if (next >= 1 << 15)
            {
                break;
            }
        }

        var fixedPoint = new int[w.Length];
        for (int i = 0; i < w.Length; i++)
        {
            double v = w[i] * (1 << precision);
            fixedPoint[i] = (short)(int)(v < 0 ? -0.5 + v : 0.5 + v);
        }

        return (start, count, fixedPoint, max, precision);
    }
}
