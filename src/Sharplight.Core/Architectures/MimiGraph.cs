using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Emits Mimi as graphs of generic ops over time-major signals with a symbolic length <c>T</c>: the causal SEANet encoder (zero padding), the encoder transformer (layer norm,
/// rotary attention over a sliding causal window, layer scale), the replicate-padded downsampling convolution, and the split residual vector quantizer (a semantic stage and an acoustic
/// stage, each projecting the latent to the code space and searching the nearest codebook entry per residual stage); the decoder mirrors it (the depthwise transposed upsampling
/// convolution, the decoder transformer, the SEANet decoder). The graphs take the row positions of the rotary embedding and the attention spans (one sequence: every row sees rows 0 to the row count) as inputs.
/// </summary>
internal static class MimiGraph
{
    private const string PositionsInput = AudioCodecGraphs.PositionsInput;
    private const string SpansInput = AudioCodecGraphs.SpansInput;

    /// <summary>The latent input of <see cref="BuildLatentDecoder"/>.</summary>
    public const string LatentInput = "latent";

    /// <summary>The latent output of <see cref="BuildLatentEncoder"/>.</summary>
    public const string LatentOutput = "latent";

    /// <summary>Builds the encoder graph: <c>audio</c> [T, 1] to the per-codebook codes.</summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Finds a weight by name.</param>
    public static ComputeGraph BuildEncoder(MimiParameters p, Func<string, WeightInfo?> weights)
    {
        var b = new GraphBuilder(AudioCodecGraphs.EncodeGraph, weights);
        var latent = EncodeLatent(b, p);

        Quantize(b, p, latent);
        return b.Build();
    }

    /// <summary>
    /// Builds an encoder graph up to the continuous latent (Pocket TTS' Mimi, whose quantizer is only an output projection): <c>audio</c> [T, 1] (a whole number of frames) through
    /// the SEANet encoder, the encoder transformer and the downsampling convolution to <see cref="LatentOutput"/> [T / samples per frame, latent width], optionally followed by a
    /// projection <paramref name="projection"/> [width, latent width] (bias-free, <c>F.linear</c>).
    /// </summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Finds a weight by name (the codec's names; <paramref name="projection"/> as given).</param>
    /// <param name="projection">The name of a weight that projects each latent frame, or <see langword="null"/>.</param>
    public static ComputeGraph BuildLatentEncoder(MimiParameters p, Func<string, WeightInfo?> weights, string? projection = null)
    {
        var b = new GraphBuilder(AudioCodecGraphs.EncodeGraph, weights);
        var latent = EncodeLatent(b, p);
        b.Output(LatentOutput, projection is null ? latent : b.MatMul(latent, b.Weight(projection)));
        return b.Build();
    }

    // The encoder from the audio input to the latent at the frame rate (width = the downsampling convolution's outputs): SEANet encoder, encoder transformer, replicate-padded
    // strided convolution.
    // With a stream, the audio input is a fixed number of frames and every causal operation continues from its state (see MimiStream).
    private static Value EncodeLatent(GraphBuilder b, MimiParameters p, MimiStream? s = null, int frames = 0)
    {
        var length = s is null ? Dim.Sym(WellKnown.TokenSymbol) : Dim.Of(frames * p.SamplesPerFrame);
        var x = b.Input(AudioCodecGraphs.AudioInput, InputRole.Media, DataType.F32, new Shape(length, 1));
        int layer = 0;
        x = Conv(b, x, $"encoder.layers.{layer++}", p.KernelSize, s: s);
        for (int i = p.Ratios.Length - 1; i >= 0; i--)
        {
            for (int j = 0; j < p.ResidualLayers; j++)
            {
                x = Residual(b, p, x, $"encoder.layers.{layer++}", (long)Math.Pow(p.DilationGrowth, j), s);
            }

            long ratio = p.Ratios[i];
            x = Conv(b, x, $"encoder.layers.{layer + 1}", (int)(2 * ratio), stride: ratio, s: s, elu: true);
            layer += 2;
        }

        x = Conv(b, x, $"encoder.layers.{layer + 1}", p.LastKernelSize, s: s, elu: true);
        var positions = b.Input(PositionsInput, InputRole.Positions, DataType.I32, new Shape(x.Shape[0], 1));
        var spans = b.Input(SpansInput, InputRole.RowSpans, DataType.I32, new Shape(x.Shape[0], 2));
        x = Transformer(b, p, x, "encoder_transformer", positions, spans, s);

        // The downsampling convolution pads on the left by replicating the first frame.
        long total = (2 * p.LatentStride) - p.LatentStride;
        Value padded;
        if (s is null)
        {
            var first = b.Slice(x, 0, 0, 1);
            padded = b.Concat(0, Enumerable.Repeat(first, (int)total).Append(x).ToArray());
        }
        else
        {
            padded = s.ReplicateWindow(x, "downsample", total);
        }

        return b.Emit1("Conv1d", [padded, b.Weight("downsample.weight")], Attributes.From(("stride", p.LatentStride)));
    }

    // Split quantizer: both stages see the same latent; their codes (outputs AudioCodecGraphs.CodesName(q)) are the semantic codebooks followed by the acoustic ones.
    private static void Quantize(GraphBuilder b, MimiParameters p, Value latent)
    {
        int semantic = p.SemanticCodebooks;
        var semanticResidual = Conv1x1(b, latent, "quantizer.semantic.input_proj.weight");
        var acousticResidual = Conv1x1(b, latent, "quantizer.acoustic.input_proj.weight");
        for (int q = 0; q < p.Codebooks; q++)
        {
            using var _ = b.Group($"quantizer.{q}");
            bool isSemantic = q < semantic;
            string embedName = isSemantic ? $"quantizer.semantic.layers.{q}.embed" : $"quantizer.acoustic.layers.{q - semantic}.embed";
            var residual = isSemantic ? semanticResidual : acousticResidual;
            var embed = b.Weight(embedName);
            var score = b.MatMul(residual, embed);
            var norm = b.Reshape(b.Scale(b.Unary("ReduceSum", b.Unary("Square", embed)), 0.5f), 1, p.CodebookSize);
            var index = b.Unary("ArgMax", b.Sub(score, norm));
            b.Output(AudioCodecGraphs.CodesName(q), index);
            if (q + 1 < p.Codebooks)
            {
                var quantized = b.Gather(embed, b.Reshape(index, 0));
                if (isSemantic)
                {
                    semanticResidual = b.Sub(semanticResidual, quantized);
                }
                else
                {
                    acousticResidual = b.Sub(acousticResidual, quantized);
                }
            }
        }
    }

    /// <summary>Builds the decoder graph: the codes of the codebooks (each masked in or out) to <c>audio</c> [T · samples per frame, 1].</summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Finds a weight by name.</param>
    public static ComputeGraph BuildDecoder(MimiParameters p, Func<string, WeightInfo?> weights)
    {
        var b = new GraphBuilder(AudioCodecGraphs.DecodeGraph, weights);
        var latent = Dequantize(b, p, Dim.Sym(WellKnown.TokenSymbol));
        b.Output(AudioCodecGraphs.AudioOutput, DecodeLatent(b, p, latent));
        return b.Build();
    }

    /// <summary>The graph of <see cref="BuildEncoderStep"/>.</summary>
    public const string EncodeStepGraph = "audio_encode_step";

    /// <summary>The graph of <see cref="BuildDecoderStep"/>.</summary>
    public const string DecodeStepGraph = "audio_decode_step";

    /// <summary>
    /// Builds the streaming encoder (the moshi package's <c>mimi.streaming()</c> encode): <c>audio</c> [<paramref name="frames"/> · samples per frame, 1] of a stream to the
    /// per-codebook codes of those frames, every causal operation continuing from its state (<see cref="MimiStream"/>; the states are returned in
    /// <paramref name="states"/>, reset them for a new stream). Inputs besides the audio: the encoder transformer's row positions (continuing over the stream) and spans over its
    /// keys (the <see cref="StreamWindowRows"/> earlier rows followed by the new ones, see <see cref="StreamSpans"/>), <see cref="MimiStream.FreshInput"/>; runtime scalar
    /// <see cref="MimiStream.StateRowScalar"/> 0.
    /// </summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Finds a weight by name.</param>
    /// <param name="frames">The frames of one run.</param>
    /// <param name="states">The graph's states.</param>
    public static ComputeGraph BuildEncoderStep(MimiParameters p, Func<string, WeightInfo?> weights, int frames, out IReadOnlyList<StateDefinition> states)
    {
        var b = new GraphBuilder(EncodeStepGraph, weights);
        var s = new MimiStream(b, "codec.encode_step.");
        Quantize(b, p, EncodeLatent(b, p, s, frames));
        states = s.States;
        return b.Build();
    }

    /// <summary>
    /// Builds the streaming decoder (the moshi package's <c>mimi.streaming()</c> decode): the codes of <paramref name="frames"/> frames of a stream (each codebook masked in or out)
    /// to <c>audio</c> [<paramref name="frames"/> · samples per frame, 1], every causal operation continuing from its state (<see cref="MimiStream"/>; returned in
    /// <paramref name="states"/>). Inputs as <see cref="BuildEncoderStep"/> for the decoder transformer (no <see cref="MimiStream.FreshInput"/>). With more than one frame a
    /// run may also decode fewer (#1435): the valid frames come first, <see cref="MimiStream.FrameMaskInput"/> and the <see cref="MimiStream.KeepRowsInput"/> inputs say how many,
    /// and the audio after them is padding.
    /// </summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Finds a weight by name.</param>
    /// <param name="frames">The frames of one run.</param>
    /// <param name="states">The graph's states.</param>
    public static ComputeGraph BuildDecoderStep(MimiParameters p, Func<string, WeightInfo?> weights, int frames, out IReadOnlyList<StateDefinition> states)
    {
        var b = new GraphBuilder(DecodeStepGraph, weights);
        var s = new MimiStream(b, "codec.decode_step.", frames, partialRuns: frames > 1);
        b.Output(AudioCodecGraphs.AudioOutput, DecodeLatent(b, p, Dequantize(b, p, Dim.Of(frames)), s));
        states = s.States;
        return b.Build();
    }

    /// <summary>The earlier transformer rows a streaming graph keeps (the attention window less the row itself).</summary>
    /// <param name="p">The hyper-parameters.</param>
    public static int StreamWindowRows(MimiParameters p) => p.Window - 1;

    /// <summary>
    /// The spans of a streaming graph's <paramref name="rows"/> new transformer rows over its keys (<paramref name="windowRows"/> state rows, then the new rows) after
    /// <paramref name="past"/> rows of the stream: row j sees the keys of the last <paramref name="windowRows"/> + 1 positions up to its own, none from before the stream.
    /// </summary>
    /// <param name="windowRows">The state rows (<see cref="StreamWindowRows"/>).</param>
    /// <param name="past">The rows of the stream before the run.</param>
    /// <param name="rows">The new rows.</param>
    public static int[] StreamSpans(int windowRows, long past, int rows)
    {
        var spans = new int[2 * rows];
        for (int j = 0; j < rows; j++)
        {
            int first = (int)Math.Max(j, windowRows - Math.Min(past, windowRows));
            spans[2 * j] = first;
            spans[(2 * j) + 1] = windowRows + j + 1 - first;
        }

        return spans;
    }

    // The latent at the frame rate from the codes inputs (AudioCodecGraphs.CodesName(q) [frames]) and the codebook mask (AudioCodecGraphs.MaskInput).
    private static Value Dequantize(GraphBuilder b, MimiParameters p, Dim frames)
    {
        var mask = b.Input(AudioCodecGraphs.MaskInput, InputRole.Other, DataType.F32, new Shape(p.Codebooks));
        Value? semantic = null;
        Value? acoustic = null;
        for (int q = 0; q < p.Codebooks; q++)
        {
            bool isSemantic = q < p.SemanticCodebooks;
            string embedName = isSemantic ? $"quantizer.semantic.layers.{q}.embed" : $"quantizer.acoustic.layers.{q - p.SemanticCodebooks}.embed";
            var codes = b.Input(AudioCodecGraphs.CodesName(q), InputRole.TokenIds, DataType.I32, new Shape(frames));
            var vectors = b.Mul(b.Gather(b.Weight(embedName), codes), b.Slice(mask, 0, q, 1));
            if (isSemantic)
            {
                semantic = semantic is null ? vectors : b.Add(semantic, vectors);
            }
            else
            {
                acoustic = acoustic is null ? vectors : b.Add(acoustic, vectors);
            }
        }

        return b.Add(Conv1x1(b, semantic!, "quantizer.semantic.output_proj.weight"), Conv1x1(b, acoustic!, "quantizer.acoustic.output_proj.weight"));
    }

    /// <summary>
    /// Builds a decoder graph over continuous latents (Pocket TTS' Mimi, whose quantizer is only an output projection): <see cref="LatentInput"/> [T, latent width] through the
    /// pointwise <c>quantizer.output_proj.weight</c> and the decoder of <see cref="BuildDecoder"/> to <c>audio</c> [T · samples per frame, 1].
    /// </summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="latentWidth">The width of a latent frame.</param>
    /// <param name="weights">Finds a weight by name.</param>
    public static ComputeGraph BuildLatentDecoder(MimiParameters p, int latentWidth, Func<string, WeightInfo?> weights)
    {
        var b = new GraphBuilder(AudioCodecGraphs.DecodeGraph, weights);
        var latent = b.Input(LatentInput, InputRole.Other, DataType.F32, new Shape(Dim.Sym(WellKnown.TokenSymbol), latentWidth));
        b.Output(AudioCodecGraphs.AudioOutput, DecodeLatent(b, p, Conv1x1(b, latent, "quantizer.output_proj.weight")));
        return b.Build();
    }

    // The decoder from the latent at the frame rate (width = the transformers'): upsampling, decoder transformer, SEANet decoder.
    private static Value DecodeLatent(GraphBuilder b, MimiParameters p, Value latent, MimiStream? s = null)
    {
        long stride = p.LatentStride;
        var x = ConvTranspose(b, latent, "upsample.weight", null, stride, p.Hidden, s);
        var positions = b.Input(PositionsInput, InputRole.Positions, DataType.I32, new Shape(x.Shape[0], 1));
        var spans = b.Input(SpansInput, InputRole.RowSpans, DataType.I32, new Shape(x.Shape[0], 2));
        x = Transformer(b, p, x, "decoder_transformer", positions, spans, s);

        int layer = 0;
        x = Conv(b, x, $"decoder.layers.{layer++}", p.KernelSize, s: s);
        foreach (long ratio in p.Ratios)
        {
            x = b.Unary("Elu", x);
            x = ConvTranspose(b, x, $"decoder.layers.{layer + 1}.weight", $"decoder.layers.{layer + 1}.bias", ratio, 1, s);
            layer += 2;
            for (int j = 0; j < p.ResidualLayers; j++)
            {
                x = Residual(b, p, x, $"decoder.layers.{layer++}", (long)Math.Pow(p.DilationGrowth, j), s);
            }
        }

        return Conv(b, x, $"decoder.layers.{layer + 1}", p.LastKernelSize, s: s, elu: true);
    }

    // The causal transposed convolution (kernel 2 · stride): the whole form drops the last kernel − stride rows (crop_right = stride), the streaming form adds them to the next
    // run's first rows (MimiStream.OverlapAdd).
    private static Value ConvTranspose(GraphBuilder b, Value x, string weight, string? bias, long stride, long groups, MimiStream? s)
    {
        var w = b.Weight(weight);
        if (s is null)
        {
            Value[] inputs = bias is null ? [x, w] : [x, w, b.Weight(bias)];
            return b.Emit1("ConvTranspose1d", inputs, Attributes.From(("stride", stride), ("crop_left", 0L), ("crop_right", w.Shape[2].Fixed - stride), ("groups", groups)));
        }

        var y = b.Emit1("ConvTranspose1d", [s.MaskPadding(x), w], Attributes.From(("stride", stride), ("groups", groups)));
        y = s.OverlapAdd(y, weight, x.Shape[0].Fixed * stride);
        return bias is null ? y : b.Add(y, b.Weight(bias));
    }

    // Streaming (s not null): the keys and values of the window's last rows before the new rows are states, and the spans (set by the host) limit every query to its window.
    private static Value Transformer(GraphBuilder b, MimiParameters p, Value x, string prefix, Value positions, Value spans, MimiStream? s = null)
    {
        var rope = Attributes.From(("dims", (long)p.HeadDim), ("base", p.RopeBase), ("style", p.RopeStyle));
        var attention = s is null
            ? Attributes.From(("scale", 1f / MathF.Sqrt(p.HeadDim)), ("causal", true), ("window", (long)p.Window))
            : Attributes.From(("scale", 1f / MathF.Sqrt(p.HeadDim)), ("causal", false));
        for (int il = 0; il < p.Layers; il++)
        {
            using var _ = b.Group($"{prefix}.layers.{il}");
            string n = $"{prefix}.layers.{il}.";
            var h = TowerBlocks.LayerNorm(b, x, n + "input_layernorm", p.Eps);
            var q = b.Emit1("Rope", [b.Reshape(b.MatMul(h, b.Weight(n + "self_attn.q_proj.weight")), 0, p.Heads, p.HeadDim), positions], rope);
            var k = b.Emit1("Rope", [b.Reshape(b.MatMul(h, b.Weight(n + "self_attn.k_proj.weight")), 0, p.Heads, p.HeadDim), positions], rope);
            var v = b.Reshape(b.MatMul(h, b.Weight(n + "self_attn.v_proj.weight")), 0, p.Heads, p.HeadDim);
            if (s is not null)
            {
                k = s.Window(k, n + "k", p.Window - 1);
                v = s.Window(v, n + "v", p.Window - 1);
            }

            var attended = b.Emit1("Attention", [q, k, v, spans], attention);
            var o = b.MatMul(b.Reshape(attended, 0, p.Heads * p.HeadDim), b.Weight(n + "self_attn.o_proj.weight"));
            x = b.Add(x, b.Mul(o, b.Weight(n + "self_attn_layer_scale.scale")));
            h = TowerBlocks.LayerNorm(b, x, n + "post_attention_layernorm", p.Eps);
            var mlp = b.MatMul(TowerBlocks.Activation(b, b.MatMul(h, b.Weight(n + "mlp.fc1.weight")), p.Activation), b.Weight(n + "mlp.fc2.weight"));
            x = b.Add(x, b.Mul(mlp, b.Weight(n + "mlp_layer_scale.scale")));
        }

        return x;
    }

    private static Value Residual(GraphBuilder b, MimiParameters p, Value x, string name, long dilation, MimiStream? s)
    {
        var y = Conv(b, x, name + ".block.1", p.ResidualKernelSize, dilation: dilation, s: s, elu: true);
        y = Conv(b, y, name + ".block.3", 1, elu: true);
        return b.Add(x, y);
    }

    // A pointwise (kernel 1) convolution without bias.
    private static Value Conv1x1(GraphBuilder b, Value x, string weight) => b.Emit1("Conv1d", [x, b.Weight(weight)]);

    // The causal convolution with zero padding: padding_total = (kernel - 1) · dilation + 1 - stride on the left, none on the right; streaming, the padding is the state of the
    // last padding_total input rows (zeros at the start). With elu, of Elu(x): streaming, the state keeps x's rows and the Elu follows the window (the same values, Elu
    // being elementwise and Elu(0) = 0), so the Elu reads the window and only the convolution reads the Elu, which the CPU provider then fuses into the convolution's
    // input packing (#1439).
    private static Value Conv(GraphBuilder b, Value x, string name, int kernel, long stride = 1, long dilation = 1, MimiStream? s = null, bool elu = false)
    {
        long total = (((kernel - 1) * dilation) + 1) - stride;
        if (s is not null)
        {
            x = s.Window(x, name, total);
            total = 0;
        }

        if (elu)
        {
            x = b.Unary("Elu", x);
        }

        var attributes = Attributes.From(("stride", stride), ("dilation", dilation), ("pad_left", total), ("pad_right", 0L));
        return b.Emit1("Conv1d", [x, b.Weight(name + ".weight"), b.Weight(name + ".bias")], attributes);
    }
}
