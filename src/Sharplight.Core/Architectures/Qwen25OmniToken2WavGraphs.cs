using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Qwen2.5-Omni's token2wav (transformers' <c>Qwen2_5OmniToken2WavModel</c>) as graphs of generic ops over time-major signals:
/// <list type="bullet">
/// <item><see cref="DitGraph"/>: one evaluation of <c>Qwen2_5OmniToken2WavDiTModel.forward</c> with classifier-free guidance, the conditional and
/// unconditional halves stacked as rows (R = 2F: rows [0, F) conditional, [F, 2F) unconditional). Input embedding: the current sample, the ECAPA-TDNN
/// condition of the reference mel and the x-vector (per half, zeros for the unconditional one) and the code embedding (every code repeated, code 0 for the
/// unconditional half) concatenated and projected; the sinusoidal time embedding (scale 1000) and its MLP; DiT blocks with adaLN-zero modulation, attention
/// whose first head alone is rotated (interleaved pairs, the checkpoint's layout) and which sees the frames of its own block of <c>block_size</c> frames plus one
/// block back / ahead in the layers named by <c>look_backward_layers</c> / <c>look_ahead_layers</c> (row spans per variant, never across halves), a tanh-GELU
/// MLP; the modulated final norm and <c>proj_out</c>: the velocity [R, 80].</item>
/// <item><see cref="VocoderGraph"/>: <c>Qwen2_5OmniToken2WavBigVGANModel.forward</c>: the mel's dB normalization, <c>conv_pre</c>, the transposed-convolution
/// upsampling stages each followed by the mean of its AMP blocks (anti-aliased SnakeBeta: ×2 upsampling with a Kaiser-windowed sinc filter, the activation,
/// the filter's ×2 downsampling, all with replicated edges), the final anti-aliased activation, <c>conv_post</c> and the clamp to ±1: the waveform [F · 240, 1].
/// The replicated last rows come from the <see cref="EdgesInput"/> indices (the symbolic axis can only be sliced from its start).</item>
/// </list>
/// The speaker encoder is <see cref="EcapaTdnnGraph"/> under <c>dit.input_embed.spk_encoder.</c>.
/// </summary>
internal static class Qwen25OmniToken2WavGraphs
{
    /// <summary>The DiT graph's name.</summary>
    public const string DitGraph = "t2w_dit";

    /// <summary>The vocoder graph's name.</summary>
    public const string VocoderGraph = "t2w_bigvgan";

    /// <summary>The current sample of both halves [R, mel].</summary>
    public const string SampleInput = "x";

    /// <summary>The code of every row [R] (repeated codes; 0 in the unconditional half).</summary>
    public const string CodesInput = "codes";

    /// <summary>The per-half conditions [2, speaker embedding + x-vector]: the ECAPA output of the reference mel then the x-vector; the second row for the unconditional half.</summary>
    public const string ConditionsInput = "conditions";

    /// <summary>The half of every row [R] (0 conditional, 1 unconditional).</summary>
    public const string HalvesInput = "halves";

    /// <summary>The frame position of every row within its half [R, 1].</summary>
    public const string PositionsInput = "positions";

    /// <summary>The flow time [1, 1].</summary>
    public const string TimeInput = "t";

    /// <summary>The velocity [R, mel].</summary>
    public const string VelocityOutput = "velocity";

    /// <summary>The mel frames [T, mel].</summary>
    public const string MelInput = "mel";

    /// <summary>The last row of every replicate-padded signal [2 · stages]: per stage the stage's last frame and the last frame of its ×2 upsampled form.</summary>
    public const string EdgesInput = "edges";

    /// <summary>The waveform [T · samples per frame, 1].</summary>
    public const string AudioOutput = "audio";

    private const string Dit = "dit.";
    private const string Big = "bigvgan.";
    private const int FilterTaps = 12;
    private const float SnakeEpsilon = 1e-9f;

    /// <summary>The span input of the attention variant that looks <paramref name="back"/> blocks back and <paramref name="ahead"/> blocks ahead [R, 2].</summary>
    /// <param name="back">Blocks seen before the row's block.</param>
    /// <param name="ahead">Blocks seen after the row's block.</param>
    public static string SpansInput(int back, int ahead) => $"spans_b{back}_a{ahead}";

    /// <summary>The attention variant (blocks back, blocks ahead) of a DiT layer.</summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="layer">The layer.</param>
    public static (int Back, int Ahead) Variant(Qwen25OmniToken2WavParameters p, int layer)
        => (p.LookBackwardLayers.Contains(layer) ? 1 : 0, p.LookAheadLayers.Contains(layer) ? 1 : 0);

    /// <summary>Builds the DiT graph.</summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Looks up the weights.</param>
    public static ComputeGraph BuildDit(Qwen25OmniToken2WavParameters p, Func<string, WeightInfo?> weights)
    {
        var b = new GraphBuilder(DitGraph, weights);
        var R = Dim.Sym(WellKnown.TokenSymbol);
        int hidden = p.Hidden;
        var sample = b.Input(SampleInput, InputRole.Other, DataType.F32, new Shape(R, p.MelBins));
        var codes = b.Input(CodesInput, InputRole.TokenIds, DataType.I32, new Shape(R));
        var conditions = b.Input(ConditionsInput, InputRole.Other, DataType.F32, new Shape(2, p.SpeakerEmbedding + p.ConditionWidth));
        var halves = b.Input(HalvesInput, InputRole.Other, DataType.I32, new Shape(R));
        var positions = b.Input(PositionsInput, InputRole.Positions, DataType.I32, new Shape(R, 1));
        var time = b.Input(TimeInput, InputRole.Other, DataType.F32, new Shape(1, 1));
        var spans = new Dictionary<(int, int), Value>();
        for (int i = 0; i < p.Layers; i++)
        {
            var variant = Variant(p, i);
            if (!spans.ContainsKey(variant))
            {
                spans[variant] = b.Input(SpansInput(variant.Back, variant.Ahead), InputRole.Other, DataType.I32, new Shape(R, 2));
            }
        }

        // DiTTimestepEmbedding: SinusPositionEmbedding(256) of t · 1000 (sines then cosines), Linear, SiLU, Linear.
        const int half = 128;
        var frequencies = new float[half];
        float step = MathF.Log(10000f) / (half - 1);
        for (int i = 0; i < half; i++)
        {
            frequencies[i] = MathF.Exp(i * -step);
        }

        var angles = b.Mul(b.Scale(time, 1000f), b.Constant("t2w.time_frequencies", DataType.F32, new Shape(1, half), KokoroBlocks.Bytes(frequencies)));
        var t = b.Concat(1, b.Unary("Sin", angles), b.Unary("Cos", angles));
        t = b.Linear(b.Silu(b.Linear(t, Dit + "time_embed.time_mlp.0.weight", Dit + "time_embed.time_mlp.0.bias")), Dit + "time_embed.time_mlp.2.weight", Dit + "time_embed.time_mlp.2.bias");
        var activated = b.Silu(t);

        // DiTInputEmbedding: proj(cat(x, ECAPA(reference mel), code embedding, x-vector)).
        var rowConditions = b.Gather(conditions, halves);
        var codeEmbedding = b.Gather(b.Weight(Dit + "text_embed.codec_embed.weight"), codes, "t2w.code_embedding");
        var x = b.Concat(1, sample, b.Slice(rowConditions, 1, 0, p.SpeakerEmbedding), codeEmbedding, b.Slice(rowConditions, 1, p.SpeakerEmbedding, p.ConditionWidth));
        x = b.Linear(x, Dit + "input_embed.proj.weight", Dit + "input_embed.proj.bias");

        // Rotary angles of the first head: position · θ^(−2i/d), the pairs (2i, 2i + 1) rotated together.
        int pairs = p.HeadDim / 2;
        var inverse = new float[pairs];
        for (int i = 0; i < pairs; i++)
        {
            inverse[i] = (float)(1.0 / Math.Pow(p.RopeTheta, (2.0 * i) / p.HeadDim));
        }

        var rotary = b.Mul(b.Emit1("Cast", [positions], Attributes.From(("type", "f32"))), b.Constant("t2w.rope_frequencies", DataType.F32, new Shape(1, pairs), KokoroBlocks.Bytes(inverse)));
        var cos = b.Reshape(b.Unary("Cos", rotary), 0, pairs, 1);
        var sin = b.Reshape(b.Unary("Sin", rotary), 0, pairs, 1);
        for (int i = 0; i < p.Layers; i++)
        {
            x = Block(b, p, x, activated, cos, sin, spans[Variant(p, i)], $"{Dit}transformer_blocks.{i}.");
        }

        var final = b.Linear(activated, Dit + "norm_out.linear.weight", Dit + "norm_out.linear.bias");
        x = Modulate(b, b.Emit1("LayerNorm", [x], Attributes.From(("eps", 1e-6f))), b.Slice(final, 1, hidden, hidden), b.Slice(final, 1, 0, hidden));
        b.Output(VelocityOutput, b.Linear(x, Dit + "proj_out.weight", Dit + "proj_out.bias", VelocityOutput));
        return b.Build();
    }

    /// <summary>Builds the vocoder graph.</summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Looks up the weights.</param>
    public static ComputeGraph BuildVocoder(Qwen25OmniToken2WavParameters p, Func<string, WeightInfo?> weights)
    {
        var b = new GraphBuilder(VocoderGraph, weights);
        var T = Dim.Sym(WellKnown.TokenSymbol);
        int stages = p.UpsampleRates.Length;
        var mel = b.Input(MelInput, InputRole.AudioFeatures, DataType.F32, new Shape(T, p.MelBins));
        var edges = b.Input(EdgesInput, InputRole.Other, DataType.I32, new Shape(2 * stages));

        // process_mel_spectrogram: 20 · log10(max(e^mel, 10^(−115/20))) − 20 dB, scaled to [−1, 1] over [−115, 0] dB and clamped.
        float minLevel = MathF.Exp(-115f / 20f * MathF.Log(10f));
        var amplitude = b.Emit1("Clip", [b.Unary("Exp", mel)], Attributes.From(("min", minLevel)));
        var decibels = b.Scale(b.Unary("Log", amplitude), 20f / MathF.Log(10f), -20f);
        var x = b.Emit1("Clip", [b.Scale(decibels, 2f / 115f, 1f)], Attributes.From(("min", -1f), ("max", 1f)));

        x = Conv(b, x, Big + "conv_pre", 7, 1, bias: true);
        int channels = p.UpsampleInitialChannel;
        int blocks = p.ResblockKernels.Length;
        for (int s = 0; s < stages; s++)
        {
            using var _ = b.Group($"bigvgan.stage{s}");
            long rate = p.UpsampleRates[s];
            long kernel = p.UpsampleKernels[s];
            long crop = (kernel - rate) / 2;
            x = b.Emit1("ConvTranspose1d", [x, b.Weight($"{Big}ups.{s}.0.weight"), b.Weight($"{Big}ups.{s}.0.bias")],
                Attributes.From(("stride", rate), ("crop_left", crop), ("crop_right", crop)));
            channels /= 2;
            var last = b.Slice(edges, 0, 2 * s, 1);
            var doubledLast = b.Slice(edges, 0, (2 * s) + 1, 1);
            Value? sum = null;
            for (int j = 0; j < blocks; j++)
            {
                var y = AmpBlock(b, x, channels, p.ResblockKernels[j], p.ResblockDilations.AsSpan(3 * j, 3), last, doubledLast, $"{Big}resblocks.{(s * blocks) + j}.");
                sum = sum is null ? y : b.Add(sum, y);
            }

            x = b.Scale(sum!, 1f / blocks);
        }

        x = AntiAliasedSnake(b, x, channels, Big + "activation_post.act", b.Slice(edges, 0, 2 * (stages - 1), 1), b.Slice(edges, 0, (2 * stages) - 1, 1));
        x = Conv(b, x, Big + "conv_post", 7, 1, bias: false);
        b.Output(AudioOutput, b.Emit1("Clip", [x], Attributes.From(("min", -1f), ("max", 1f)), AudioOutput));
        return b.Build();
    }

    /// <summary>The samples per mel frame (the product of the upsampling rates: 240).</summary>
    /// <param name="p">The hyper-parameters.</param>
    public static int SamplesPerFrame(Qwen25OmniToken2WavParameters p) => p.UpsampleRates.Aggregate(1, (a, r) => a * r);

    /// <summary>
    /// transformers' <c>kaiser_sinc_filter1d(cutoff, half_width, kernel_size)</c>: a Kaiser-windowed sinc low-pass normalized to sum 1 (in double, then float32).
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

    // DiTDecoderLayer: adaLN-zero modulated attention and MLP, each gated and added.
    private static Value Block(GraphBuilder b, Qwen25OmniToken2WavParameters p, Value x, Value activated, Value cos, Value sin, Value spans, string n)
    {
        using var _ = b.Group(n.TrimEnd('.'));
        int hidden = p.Hidden;
        var modulation = b.Linear(activated, n + "attn_norm.linear.weight", n + "attn_norm.linear.bias");
        Value Chunk(int i) => b.Slice(modulation, 1, (long)i * hidden, hidden);

        var h = Modulate(b, b.Emit1("LayerNorm", [x], Attributes.From(("eps", 1e-6f))), Chunk(0), Chunk(1));
        var q = b.Reshape(b.Linear(h, n + "attn.to_q.weight", n + "attn.to_q.bias"), 0, p.Heads, p.HeadDim);
        var k = b.Reshape(b.Linear(h, n + "attn.to_k.weight", n + "attn.to_k.bias"), 0, p.Heads, p.HeadDim);
        var v = b.Reshape(b.Linear(h, n + "attn.to_v.weight", n + "attn.to_v.bias"), 0, p.Heads, p.HeadDim);
        q = RotateFirstHead(b, p, q, cos, sin);
        k = RotateFirstHead(b, p, k, cos, sin);
        var attention = b.Emit1("Attention", [q, k, v, spans], Attributes.From(("scale", 1f / MathF.Sqrt(p.HeadDim)), ("causal", false)), n + "attn");
        attention = b.Linear(b.Reshape(attention, 0, p.Heads * p.HeadDim), n + "attn.to_out.0.weight", n + "attn.to_out.0.bias");
        x = b.Add(x, b.Mul(Chunk(2), attention));

        h = Modulate(b, b.Emit1("LayerNorm", [x], Attributes.From(("eps", 1e-6f))), Chunk(3), Chunk(4));
        h = b.Linear(b.Unary("GeluTanh", b.Linear(h, n + "ff.ff.0.weight", n + "ff.ff.0.bias")), n + "ff.ff.3.weight", n + "ff.ff.3.bias");
        return b.Add(x, b.Mul(Chunk(5), h), n + "out");
    }

    // The first head of [R, H, D] rotated pairwise ((x₂ᵢ, x₂ᵢ₊₁) by the angle of pair i): transformers deinterleaves q / k of head 0, applies the half-split rotation and
    // keeps them deinterleaved, which leaves every query · key product equal to this one (the same permutation on both sides).
    private static Value RotateFirstHead(GraphBuilder b, Qwen25OmniToken2WavParameters p, Value x, Value cos, Value sin)
    {
        int pairs = p.HeadDim / 2;
        var first = b.Reshape(b.Slice(x, 1, 0, 1), 0, pairs, 2);
        var even = b.Slice(first, 2, 0, 1);
        var odd = b.Slice(first, 2, 1, 1);
        var rotatedEven = b.Sub(b.Mul(even, cos), b.Mul(odd, sin));
        var rotatedOdd = b.Add(b.Mul(odd, cos), b.Mul(even, sin));
        var rotated = b.Reshape(b.Concat(2, rotatedEven, rotatedOdd), 0, 1, p.HeadDim);
        return p.Heads == 1 ? rotated : b.Concat(1, rotated, b.Slice(x, 1, 1, p.Heads - 1));
    }

    // x · (1 + scale) + shift.
    private static Value Modulate(GraphBuilder b, Value x, Value shift, Value scale) => b.Add(b.Mul(x, b.Scale(scale, 1f, 1f)), shift);

    // AMPBlock: three (anti-aliased SnakeBeta, dilated convolution, anti-aliased SnakeBeta, convolution) residual units.
    private static Value AmpBlock(GraphBuilder b, Value x, int channels, int kernel, ReadOnlySpan<int> dilations, Value last, Value doubledLast, string n)
    {
        for (int j = 0; j < 3; j++)
        {
            var h = AntiAliasedSnake(b, x, channels, $"{n}activations.{2 * j}.act", last, doubledLast);
            h = Conv(b, h, $"{n}convs1.{j}", kernel, dilations[j], bias: true);
            h = AntiAliasedSnake(b, h, channels, $"{n}activations.{(2 * j) + 1}.act", last, doubledLast);
            h = Conv(b, h, $"{n}convs2.{j}", kernel, 1, bias: true);
            x = b.Add(x, h);
        }

        return x;
    }

    // Qwen2_5OmniAntiAliasedActivation1d: UpSample1d(2, 12), SnakeBeta, DownSample1d(2, 12); replicate padding throughout.
    private static Value AntiAliasedSnake(GraphBuilder b, Value x, int channels, string act, Value last, Value doubledLast)
    {
        // UpSample1d: 5 replicated rows on each side, a depthwise transposed convolution (stride 2) with 2 · the filter, 15 output rows cropped at either end.
        var up = b.Constant($"t2w.upsample_filter.{channels}", DataType.F32, new Shape(channels, 1, FilterTaps), Filter(channels, 2f));
        int pad = (FilterTaps / 2) - 1;
        long crop = (pad * 2) + ((FilterTaps - 2) / 2);
        var padded = Replicate(b, x, last, pad, pad);
        var h = b.Emit1("ConvTranspose1d", [padded, up], Attributes.From(("stride", 2L), ("crop_left", crop), ("crop_right", crop), ("groups", (long)channels)));
        h = Snake(b, h, act);

        // DownSample1d: 5 replicated rows before, 6 after, a depthwise convolution with stride 2.
        var down = b.Constant($"t2w.downsample_filter.{channels}", DataType.F32, new Shape(channels, 1, FilterTaps), Filter(channels, 1f));
        h = Replicate(b, h, doubledLast, (FilterTaps / 2) - 1, FilterTaps / 2);
        return b.Emit1("Conv1d", [h, down], Attributes.From(("stride", 2L), ("groups", (long)channels)));
    }

    // The signal with its first row repeated `before` times in front and the row at `lastIndex` repeated `after` times behind.
    private static Value Replicate(GraphBuilder b, Value x, Value lastIndex, int before, int after)
    {
        // Gathers, not a prefix slice: a slice of the symbolic axis has the extent min(T, 1), which keeps the padded lengths from simplifying.
        var first = b.Gather(x, b.Constant("t2w.first_row", DataType.I32, new Shape(1), new byte[4]));
        var last = b.Gather(x, lastIndex);
        return b.Concat(0, [.. Enumerable.Repeat(first, before), x, .. Enumerable.Repeat(last, after)]);
    }

    // SnakeBeta: x + sin²(x · e^alpha) / (e^beta + 1e-9).
    private static Value Snake(GraphBuilder b, Value x, string name)
    {
        var alpha = b.Unary("Exp", b.Weight(name + ".alpha"));
        var inverse = b.Unary("Recip", b.Scale(b.Unary("Exp", b.Weight(name + ".beta")), 1f, SnakeEpsilon));
        return b.Add(x, b.Mul(inverse, b.Unary("Square", b.Unary("Sin", b.Mul(x, alpha)))));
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

        return KokoroBlocks.Bytes(values);
    }

    // A convolution with "same" zero padding (dilation · (kernel − 1) / 2 on each side).
    private static Value Conv(GraphBuilder b, Value x, string n, int kernel, int dilation, bool bias)
    {
        long pad = (long)dilation * (kernel - 1) / 2;
        Value[] inputs = bias ? [x, b.Weight(n + ".weight"), b.Weight(n + ".bias")] : [x, b.Weight(n + ".weight")];
        return b.Emit1("Conv1d", inputs, Attributes.From(("dilation", (long)dilation), ("pad_left", pad), ("pad_right", pad)));
    }
}
