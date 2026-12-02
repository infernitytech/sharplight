using System.Numerics;
using Sharplight.Graph;

namespace Sharplight.Cpu.Tests;

/// <summary>The Dft op (FFT kernel: mixed-radix and Bluestein lengths) against a direct double-precision DFT.</summary>
public class SignalTests
{
    [Theory]
    [InlineData(8, 8, 2, false)]
    [InlineData(12, 12, 1, false)]
    [InlineData(1000, 1000, 2, true)]
    [InlineData(1024, 700, 1, false)]
    [InlineData(37, 50, 2, true)]
    [InlineData(1, 1, 2, false)]
    [InlineData(2, 2, 2, true)]
    [InlineData(3, 3, 2, false)]
    [InlineData(5, 5, 2, true)]
    [InlineData(400, 400, 1, false)]
    [InlineData(400, 201, 2, true)]
    [InlineData(320, 320, 2, false)]
    [InlineData(1920, 1920, 2, true)]
    [InlineData(1280, 1280, 2, false)]
    [InlineData(49, 49, 2, false)]
    [InlineData(143, 143, 2, true)]
    [InlineData(510, 510, 2, false)]
    [InlineData(34, 34, 2, true)]
    [InlineData(20, 20, 2, true)]
    [InlineData(16, 16, 2, false)]
    public void Dft_MatchesDirectTransform(int length, int inLength, int components, bool inverse)
    {
        const int rows = 3;
        var x = Kit.Rand(rows * inLength * components, 7);
        var y = Run(x, rows, inLength, components, length, length, inverse, realOutput: false);
        var expected = new float[rows * length * 2];
        for (int r = 0; r < rows; r++)
        {
            var signal = Signal(x, r, inLength, components, length);
            for (int k = 0; k < length; k++)
            {
                var sum = Complex.Zero;
                for (int n = 0; n < length; n++)
                {
                    sum += signal[n] * Complex.FromPolarCoordinates(1, (inverse ? 2 : -2) * Math.PI * ((long)k * n % length) / length);
                }

                sum /= inverse ? length : 1;
                expected[(((r * length) + k) * 2) + 0] = (float)sum.Real;
                expected[(((r * length) + k) * 2) + 1] = (float)sum.Imaginary;
            }
        }

        Kit.AssertClose(expected, y, 1e-3, 1e-4);
    }

    [Theory]
    [InlineData(400, true)]
    [InlineData(1920, true)]
    [InlineData(1024, true)]
    [InlineData(3 * 5 * 7 * 11 * 13, true)]
    [InlineData(1000, true)]
    [InlineData(17, false)]
    [InlineData(1018, false)]
    public void FftPlan_IsDoublePrecise(int length, bool mixedRadix)
    {
        var plan = new FftPlan(length);
        Assert.Equal(mixedRadix, plan.IsMixedRadix);
        var random = new Random(5);
        var signal = new Complex[length];
        for (int n = 0; n < length; n++)
        {
            signal[n] = new Complex(random.NextDouble() - 0.5, random.NextDouble() - 0.5);
        }

        foreach (bool inverse in new[] { false, true })
        {
            var data = (Complex[])signal.Clone();
            plan.Transform(data, inverse, new Complex[plan.ScratchLength]);
            double worst = 0;
            for (int k = 0; k < length; k++)
            {
                var sum = Complex.Zero;
                for (int n = 0; n < length; n++)
                {
                    sum += signal[n] * Complex.FromPolarCoordinates(1, (inverse ? 2 : -2) * Math.PI * ((long)k * n % length) / length);
                }

                worst = Math.Max(worst, (data[k] - sum).Magnitude);
            }

            Assert.True(worst < 1e-11 * Math.Sqrt(length), $"{length} inverse={inverse}: max error {worst:g3}");
        }
    }

    [Theory]
    [InlineData(10, 6)]
    [InlineData(9, 5)]
    [InlineData(2048, 1025)]
    [InlineData(400, 201)]
    [InlineData(1280, 641)]
    [InlineData(20, 11)]
    public void Dft_RealOutputIsTheInverseOfAOneSidedSpectrum(int length, int bins)
    {
        const int rows = 2;
        var x = Kit.Rand(rows * bins * 2, 11);
        var y = Run(x, rows, bins, 2, length, length, inverse: true, realOutput: true);
        var expected = new float[rows * length];
        for (int r = 0; r < rows; r++)
        {
            for (int n = 0; n < length; n++)
            {
                double sum = 0;
                for (int k = 0; k < bins; k++)
                {
                    bool selfMirrored = k == 0 || (length % 2 == 0 && k == length / 2);
                    double angle = 2 * Math.PI * ((long)k * n % length) / length;
                    double re = x[(((r * bins) + k) * 2) + 0];
                    double im = selfMirrored ? 0 : x[(((r * bins) + k) * 2) + 1];
                    sum += (selfMirrored ? 1 : 2) * ((re * Math.Cos(angle)) - (im * Math.Sin(angle)));
                }

                expected[(r * length) + n] = (float)(sum / length);
            }
        }

        Kit.AssertClose(expected, y, 1e-4, 1e-4);
    }

    private static Complex[] Signal(float[] x, int row, int inLength, int components, int length)
    {
        var s = new Complex[length];
        for (int n = 0; n < Math.Min(inLength, length); n++)
        {
            int at = ((row * inLength) + n) * components;
            s[n] = new Complex(x[at], components == 2 ? x[at + 1] : 0);
        }

        return s;
    }

    private static float[] Run(float[] x, int rows, int inLength, int components, int length, int outBins, bool inverse, bool realOutput)
    {
        var tg = new TestGraph();
        var input = tg.InF("x", rows, inLength, components);
        var attributes = Attributes.From(("length", (long)length), ("out_bins", (long)outBins), ("inverse", inverse), ("real_output", realOutput));
        tg.B.Output("y", tg.B.Emit1("Dft", [input], attributes));
        using var m = Kit.Compile(tg.B.Build());
        Kit.Set(m, input, x);
        var p = Kit.P(1);
        m.Run(p);
        return Kit.Out(m, "y", p);
    }
}
