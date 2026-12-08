using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The BigVGAN pieces shared by vocoders and audio VAE decoders over time-major signals <c>[T, C]</c> (Qwen2.5-Omni's token2wav vocoder,
/// MiniMax H3's audio VAE decoder): the anti-aliased SnakeBeta activation (alias-free-torch's <c>Activation1d</c>: ×2 upsampling with a
/// Kaiser-windowed sinc filter, the activation, the filter's ×2 downsampling, all with replicated edges) and the AMP residual block.
/// </summary>
/// <remarks>
/// Replicated edges need the last row of a signal whose length is symbolic: the graph takes it from an i32 index input (the symbolic axis can only be
/// sliced from its start) — per upsampling stage the stage's last row and the last row of its ×2 upsampled form, as <see cref="Edges"/> computes them.
/// </remarks>
internal static class BigVganBlocks
{
    /// <summary>The taps of the ×2 resampling filter.</summary>
    public const int FilterTaps = 12;

    /// <summary>The edge indices of a decode: per upsampling stage the index of the stage's last row and of the last row of its ×2 upsampled form.</summary>
    /// <param name="frames">The input rows.</param>
    /// <param name="rates">The upsampling rates of the stages.</param>
    public static int[] Edges(long frames, IReadOnlyList<int> rates)
    {
        ArgumentNullException.ThrowIfNull(rates);
        var edges = new int[2 * rates.Count];
        long length = frames;
        for (int s = 0; s < rates.Count; s++)
        {
            length *= rates[s];
            edges[2 * s] = checked((int)(length - 1));
            edges[(2 * s) + 1] = checked((int)((2 * length) - 1));
        }

        return edges;
    }

    /// <summary>
    /// The <c>kaiser_sinc_filter1d(cutoff, half_width, kernel_size)</c> of alias-free-torch: a Kaiser-windowed sinc low-pass normalized to sum 1 (in double,
    /// then float32).
    /// </summary>
    /// <param name="cutoff">The normalized cutoff (0.25 for ×2).</param>
    /// <param name="halfWidth">The transition half-width (0.3 for ×2).</param>
    /// <param name="taps">The kernel size (12).</param>
    public static float[] KaiserSinc(double cutoff, double halfWidth, int taps)
    {
        int halfSize = taps / 2;
        double attenuation = (2.285 * (halfSize - 1) * Math.PI * 4 * halfWidth) + 7.95;
        double beta = attenuation > 50 ? 0.1102 * (attenuation - 8.7)
            : attenuation >= 21 ? (0.5842 * Math.Pow(attenuation - 21, 0.4)) + (0.07886 * (attenuation - 21))
            : 0;
        var filter = new double[taps];
        double total = 0;
        for (int i = 0; i < taps; i++)
        {
            // torch.kaiser_window(periodic=False): I0(β · sqrt(1 − (2i / (N − 1) − 1)²)) / I0(β).
            double r = (2.0 * i / (taps - 1)) - 1;
            double window = BesselI0(beta * Math.Sqrt(Math.Max(0, 1 - (r * r)))) / BesselI0(beta);
            double time = taps % 2 == 0 ? i - halfSize + 0.5 : i - halfSize;
            double argument = 2 * cutoff * time;
            double sinc = argument == 0 ? 1 : Math.Sin(Math.PI * argument) / (Math.PI * argument);
            filter[i] = 2 * cutoff * window * sinc;
            total += filter[i];
        }

        return [.. filter.Select(v => (float)(v / total))];
    }

    /// <summary>
    /// BigVGAN's <c>AMPBlock1</c> <c>{module}</c>: per dilation <c>d</c>, <c>x += convs2.j(act(convs1.j(act(x))))</c> with the anti-aliased SnakeBeta
    /// activations <c>activations.{2j}.act</c> / <c>activations.{2j + 1}.act</c> and "same" zero padding (<c>convs1.j</c> dilated by <c>d</c>).
    /// </summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The signal <c>[T, C]</c>.</param>
    /// <param name="channels">C.</param>
    /// <param name="kernel">The kernel size of both convolutions.</param>
    /// <param name="dilations">The dilation of each round's first convolution.</param>
    /// <param name="last">The index of the signal's last row [1].</param>
    /// <param name="doubledLast">The index of the last row of the ×2 upsampled signal [1].</param>
    /// <param name="module">The block's prefix with its trailing dot.</param>
    /// <param name="constants">The name prefix of the filter constants (one set per graph and channel count).</param>
    public static Value AmpBlock(GraphBuilder b, Value x, int channels, int kernel, ReadOnlySpan<int> dilations, Value last, Value doubledLast, string module, string constants)
    {
        for (int j = 0; j < dilations.Length; j++)
        {
            var h = AntiAliasedSnake(b, x, channels, $"{module}activations.{2 * j}.act", last, doubledLast, constants);
            h = b.Conv1dModule(h, $"{module}convs1.{j}", (long)dilations[j] * (kernel - 1) / 2, dilation: dilations[j]);
            h = AntiAliasedSnake(b, h, channels, $"{module}activations.{(2 * j) + 1}.act", last, doubledLast, constants);
            h = b.Conv1dModule(h, $"{module}convs2.{j}", (kernel - 1) / 2);
            x = b.Add(x, h);
        }

        return x;
    }

    /// <summary>
    /// alias-free-torch's <c>Activation1d</c> with SnakeBeta <c>{act}</c> (<see cref="SnakeActivation.ApplyBeta(GraphBuilder, Value, string)"/>):
    /// <c>UpSample1d(2, 12)</c>, the activation, <c>DownSample1d(2, 12)</c>, replicate padding throughout.
    /// </summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The signal <c>[T, C]</c>.</param>
    /// <param name="channels">C.</param>
    /// <param name="act">The SnakeBeta module.</param>
    /// <param name="last">The index of the signal's last row [1].</param>
    /// <param name="doubledLast">The index of the last row of the ×2 upsampled signal [1].</param>
    /// <param name="constants">The name prefix of the filter constants.</param>
    public static Value AntiAliasedSnake(GraphBuilder b, Value x, int channels, string act, Value last, Value doubledLast, string constants)
    {
        // UpSample1d: 5 replicated rows on each side, a depthwise transposed convolution (stride 2) with 2 · the filter, 15 output rows cropped at either end.
        var up = b.Constant($"{constants}.upsample_filter.{channels}", DataType.F32, new Shape(channels, 1, FilterTaps), Filter(channels, 2f));
        int pad = (FilterTaps / 2) - 1;
        long crop = (pad * 2) + ((FilterTaps - 2) / 2);
        var padded = Replicate(b, x, last, pad, pad, constants);
        var h = b.Emit1("ConvTranspose1d", [padded, up], Attributes.From(("stride", 2L), ("crop_left", crop), ("crop_right", crop), ("groups", (long)channels)));
        h = SnakeActivation.ApplyBeta(b, h, act);

        // DownSample1d: 5 replicated rows before, 6 after, a depthwise convolution with stride 2.
        var down = b.Constant($"{constants}.downsample_filter.{channels}", DataType.F32, new Shape(channels, 1, FilterTaps), Filter(channels, 1f));
        h = Replicate(b, h, doubledLast, (FilterTaps / 2) - 1, FilterTaps / 2, constants);
        return b.Emit1("Conv1d", [h, down], Attributes.From(("stride", 2L), ("groups", (long)channels)));
    }

    // The signal with its first row repeated `before` times in front and the row at `lastIndex` repeated `after` times behind.
    private static Value Replicate(GraphBuilder b, Value x, Value lastIndex, int before, int after, string constants)
    {
        // Gathers, not a prefix slice: a slice of the symbolic axis has the extent min(T, 1), which keeps the padded lengths from simplifying.
        var first = b.Gather(x, b.Constant($"{constants}.first_row", DataType.I32, new Shape(1), new byte[4]));
        var lastRow = b.Gather(x, lastIndex);
        return b.Concat(0, [.. Enumerable.Repeat(first, before), x, .. Enumerable.Repeat(lastRow, after)]);
    }

    // The ×2 Kaiser filter for every channel [C, 1, 12], times a gain.
    private static byte[] Filter(int channels, float gain)
    {
        var taps = KaiserSinc(0.25, 0.3, FilterTaps);
        var values = new float[channels * FilterTaps];
        for (int c = 0; c < channels; c++)
        {
            for (int i = 0; i < FilterTaps; i++)
            {
                values[(c * FilterTaps) + i] = gain * taps[i];
            }
        }

        return WeightValues.ToBytes(values);
    }

    // The modified Bessel function of the first kind, order 0 (power series).
    private static double BesselI0(double x)
    {
        double sum = 1;
        double term = 1;
        double quarter = x * x / 4;
        for (int k = 1; k < 64; k++)
        {
            term *= quarter / (k * (double)k);
            sum += term;
            if (term < sum * 1e-17)
            {
                break;
            }
        }

        return sum;
    }
}
