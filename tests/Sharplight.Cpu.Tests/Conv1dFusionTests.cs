using Sharplight.Graph;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Conv1d fusions (#1439) against a reference in double precision: an output epilogue (Conv1d → Elu, Conv1d → residual Add → Elu) and an input activation (an Elu whose
/// input has other readers, folded into the im2col packing of the GEMM path), on the SEANet residual block (Mimi) as a whole graph and on a streaming window
/// (Concat of a state and the new rows, then Elu → Conv1d). Row counts with several GEMM row blocks included; each case runs twice with different inputs.
/// </summary>
public class Conv1dFusionTests
{
    // Elu(x) → Conv1d(k, dilation, causal padding) → Elu → Conv1d(k = 1) → Add(x) → Elu → Conv1d(k = 3, causal): the residual block, then the next layer's convolution.
    [Theory]
    [InlineData(37, 16, 3, 1)]
    [InlineData(200, 32, 3, 3)]
    [InlineData(2500, 128, 7, 1)]
    public void Residual_block_matches_reference(int time, int channels, int taps, int dilation)
    {
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, channels);
        var w1 = Kit.Rand(channels * channels * taps, 3, 0.2f);
        var b1 = Kit.Rand(channels, 4);
        var w2 = Kit.Rand(channels * channels, 5, 0.2f);
        var b2 = Kit.Rand(channels, 6);
        int outputs = 24;
        var w3 = Kit.Rand(outputs * channels * 3, 7, 0.2f);
        var b3 = Kit.Rand(outputs, 8);
        int pad1 = (taps - 1) * dilation;
        var y = Conv(tg, tg.B.Unary("Elu", x), "1", w1, b1, channels, channels, taps, dilation, pad1);
        y = Conv(tg, tg.B.Unary("Elu", y), "2", w2, b2, channels, channels, 1, 1, 0);
        var sum = tg.B.Add(x, y);
        y = Conv(tg, tg.B.Unary("Elu", sum), "3", w3, b3, outputs, channels, 3, 1, 2);
        tg.B.Output("y", y);
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 4096);
        for (int seed = 11; seed < 13; seed++)
        {
            var input = Kit.Rand(time * channels, seed, 2f);
            Kit.Set(m, x, input);
            var p = Kit.P(time);
            m.Run(p);
            var actual = Kit.Out(m, "y", p);

            var r = Reference(Elu(input), time, channels, w1, b1, channels, taps, dilation, pad1);
            r = Reference(Elu(r), time, channels, w2, b2, channels, 1, 1, 0);
            for (int i = 0; i < r.Length; i++)
            {
                r[i] += input[i];
            }

            var expected = Reference(Elu(r), time, channels, w3, b3, outputs, 3, 1, 2);
            Kit.AssertClose(expected, actual, 1e-4, 1e-4, $"seed {seed}");
        }
    }

    // Concat(state, x) (also a graph output, as the window a streaming state keeps) → Elu → Conv1d without padding.
    [Theory]
    [InlineData(5, 16, 3, 1)]
    [InlineData(300, 64, 3, 9)]
    public void Streaming_window_matches_reference(int time, int channels, int taps, int dilation)
    {
        var tg = new TestGraph();
        int rows = (taps - 1) * dilation;
        var state = tg.InF("state", rows, channels);
        var x = tg.InF("x", TestGraph.T, channels);
        var window = tg.B.Concat(0, state, x);
        int outputs = 32;
        var w = Kit.Rand(outputs * channels * taps, 3, 0.2f);
        var b = Kit.Rand(outputs, 4);
        tg.B.Output("y", Conv(tg, tg.B.Unary("Elu", window), "1", w, b, outputs, channels, taps, dilation, 0));
        tg.B.Output("window", window);
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 4096);
        for (int seed = 21; seed < 23; seed++)
        {
            var s = Kit.Rand(rows * channels, seed + 100, 2f);
            var input = Kit.Rand(time * channels, seed, 2f);
            Kit.Set(m, state, s);
            Kit.Set(m, x, input);
            var p = Kit.P(time);
            m.Run(p);
            float[] all = [.. s, .. input];
            Kit.AssertClose(Reference(Elu(all), time + rows, channels, w, b, outputs, taps, dilation, 0), Kit.Out(m, "y", p), 1e-4, 1e-4, $"seed {seed}");
            Kit.AssertClose(all, Kit.Out(m, "window", p), 0, 0, "window");
        }
    }

    private static Value Conv(TestGraph tg, Value x, string name, float[] w, float[] b, int outputs, int channels, int taps, int dilation, int padLeft)
        => tg.B.Emit1("Conv1d", [x, tg.WF("w" + name, w, outputs, channels, taps), tg.WF("b" + name, b, outputs)],
            Attributes.From(("stride", 1L), ("pad_left", (long)padLeft), ("pad_right", 0L), ("dilation", (long)dilation)));

    private static float[] Elu(float[] x) => [.. x.Select(v => v >= 0 ? v : (float)(Math.Exp(v) - 1))];

    // The causal convolution of [time, channels] by [outputs, channels, taps] with padLeft zeros before the signal (time + padLeft − (taps − 1) · dilation outputs).
    private static float[] Reference(float[] x, int time, int channels, float[] w, float[] b, int outputs, int taps, int dilation, int padLeft)
    {
        int outLength = time + padLeft - ((taps - 1) * dilation);
        var y = new float[outLength * outputs];
        Parallel.For(0, outLength, t =>
        {
            for (int o = 0; o < outputs; o++)
            {
                double sum = b[o];
                for (int k = 0; k < taps; k++)
                {
                    int ti = t - padLeft + (k * dilation);
                    if (ti < 0 || ti >= time)
                    {
                        continue;
                    }

                    for (int c = 0; c < channels; c++)
                    {
                        sum += x[(ti * channels) + c] * (double)w[(((o * channels) + c) * taps) + k];
                    }
                }

                y[(t * outputs) + o] = (float)sum;
            }
        });
        return y;
    }
}
