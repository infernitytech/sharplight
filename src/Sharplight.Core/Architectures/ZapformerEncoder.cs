using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The Zapformer speech encoder of ai-sage's GigaAM-v4 and GigaAM-Multilingual-v2 (full-context inference) as generic ops: a convolution front end
/// over the time-major log-mel features (three 3×3 <c>SequenceConv2d</c> with an activation after each, the last two of stride 2, then a ConvNeXt
/// block: depthwise 3×3, pointwise expansion ×3, activation, pointwise projection, residual), a linear projection of the flattened channels, then
/// stacks of Zapformer layers that run at a downsampled rate. A stack projects its input (<c>ds</c> consecutive rows joined, an orthogonal
/// projection), runs its layers and adds the projection back (transposed) of a weighted sum of its input projection and every layer's output;
/// an RMS norm with a learned scale and epsilon ends the encoder.
/// </summary>
/// <remarks>
/// A layer: <c>h = x + ff1(x)</c>; gated attention with queries and keys from <c>rmsnorm(x)</c> (rotary positions, pairs (2i, 2i + 1), from the
/// checkpoint's own cos / sin tables), values and gates from <c>h</c>: <c>out(attention(q, k, v · σ(g_in)) · σ(g_out))</c>; a convolution module
/// <c>out(act((depthwise(a) + mean(a) · w) · σ(gate)))</c> over the two halves (a, gate) of its input projection (<c>mean</c> over all rows); a second
/// feed-forward; then <c>rmsnorm(x + 0.25 · (h' − x))</c>. Stacks without a convolution kernel have neither the convolution module nor the second
/// feed-forward. Rows of a downsampled stack are padded with zeros at the end (a strided <c>Conv1d</c> joins them; a <c>ConvTranspose1d</c> splits
/// them again and a gather keeps the original rows), as GigaAM pads to the largest downsampling and masks the padding.
/// <para>Hyper-parameters (<c>{arch}.</c>): <c>hidden_size</c> (the encoder width), <c>encoder.stacks.layers</c>, <c>encoder.stacks.dims</c>,
/// <c>encoder.stacks.downsampling</c>, <c>encoder.stacks.heads</c>, <c>encoder.stacks.query_head_dim</c>, <c>encoder.stacks.value_head_dim</c> and
/// <c>encoder.stacks.kernels</c> (one entry per stack; kernel 0: no convolution module), <c>encoder.frontend.causal</c> (default true: the first
/// convolution and the ConvNeXt pad two frames before and none after), <c>encoder.mlp.activation</c> ("silu" (default) or "swish": GigaAM's
/// shifted SwishR / SwishL), <c>encoder.norm_eps</c> (default 1e-6), <c>audio.mel_bins</c>.</para>
/// <para>Weights (<c>encoder.</c>): <c>frontend.conv{0,1,2}.{weight,bias}</c> [O, C, 3, 3], <c>frontend.convnext.depthwise.{weight,bias}</c>
/// [C, 1, K, K], <c>frontend.convnext.pointwise{1,2}.{weight,bias}</c> [O, C], <c>frontend.out.{weight,bias}</c> [H, C · W'];
/// <c>stacks.{s}.proj.weight</c> [E, ds · H] (unscaled), <c>stacks.{s}.input_scale</c> [1], <c>stacks.{s}.residual_scales</c> [layers + 1];
/// per layer (numbered across the stacks) <c>layers.{i}.</c>: <c>ff1.{up,down}</c>, <c>ff2.{up,down}</c>, <c>attention.norm.weight</c>,
/// <c>attention.qk</c> [2 · heads · dq, E], <c>attention.vg</c> [3 · heads · dv, E], <c>attention.o</c> [E, heads · dv], <c>conv.in</c> [2E, E],
/// <c>conv.depthwise.{weight,bias}</c> [E, 1, K], <c>conv.mean_weights</c> [E], <c>conv.out</c> [E, E], <c>norm.weight</c> (projections with
/// <c>.bias</c>); <c>rope.{dq}.cos</c> and <c>rope.{dq}.sin</c> [positions, dq / 2]; <c>out_norm.scale</c> and <c>out_norm.eps</c> (scalars).</para>
/// <para>Language conditioning (GigaAM-Multilingual-v2), with <c>encoder.language.embedding</c> [slots, D]: the graph takes a language prompt
/// <c>prompt</c> [1, slots] (the normalized slot vector of a language tag) and embeds it (<c>prompt · embedding</c>); the layers listed in
/// <c>encoder.language.film_layers</c> (indices across the stacks) are followed by <c>h · (1 + γ) + β</c> with
/// <c>[γ, β] = layers.{i}.film(embedding)</c> (<c>layers.{i}.film.{weight,bias}</c> [2E, D]) before they enter the stack's weighted sum; with
/// <c>encoder.language.fusion.up.{weight,bias}</c> [F, H + D] and <c>fusion.down.{weight,bias}</c> [H, F] the output norm is followed by
/// <c>x + down(relu(up([x, embedding])))</c>.</para>
/// <para>Inputs of the graph it builds: the features [<see cref="WellKnown.AudioFrameSymbol"/>, mel bins] (<see cref="InputRole.AudioFeatures"/>)
/// and the row positions [rows, 1] (<see cref="InputRole.Positions"/>), 0 … rows − 1.</para>
/// </remarks>
internal sealed class ZapformerEncoder : ISpeechEncoderGraph
{
    /// <summary>The <c>encoder.type</c> of this encoder.</summary>
    public const string Type = "zapformer";

    /// <summary>Weight of GigaAM's orthogonal projections: <c>weight · in^−½ / 0.3</c>.</summary>
    private const double ProjectionRms = 0.3;

    private readonly ModelSource _src;
    private readonly int _hidden;
    private readonly int _melBins;
    private readonly bool _causal;
    private readonly string _activation;
    private readonly float _eps;
    private readonly Stack[] _stacks;
    private readonly float _outScale;
    private readonly float _outEps;
    private readonly int _languageSlots;
    private readonly HashSet<int> _filmLayers = [];
    private readonly bool _lateFusion;

    /// <summary>Reads the hyper-parameters and adds the derived weights (f32 kernels, scaled projections) to <paramref name="weights"/>.</summary>
    /// <param name="src">The model source.</param>
    /// <param name="weights">Receives the derived weights.</param>
    public ZapformerEncoder(ModelSource src, IDictionary<string, WeightInfo> weights)
    {
        _src = src;
        _hidden = src.Arch<int>("hidden_size");
        _melBins = src.Arch<int>("audio.mel_bins");
        _causal = src.Arch("encoder.frontend.causal", true);
        _activation = src.Arch("encoder.mlp.activation", "silu");
        _eps = src.Arch("encoder.norm_eps", 1e-6f);
        long[] layers = src.Arch<long[]>("encoder.stacks.layers");
        long[] dims = src.Arch<long[]>("encoder.stacks.dims");
        long[] downsampling = src.Arch<long[]>("encoder.stacks.downsampling");
        long[] heads = src.Arch<long[]>("encoder.stacks.heads");
        long[] queryDims = src.Arch<long[]>("encoder.stacks.query_head_dim");
        long[] valueDims = src.Arch<long[]>("encoder.stacks.value_head_dim");
        long[] kernels = src.Arch<long[]>("encoder.stacks.kernels");
        int count = layers.Length;
        if (new[] { dims, downsampling, heads, queryDims, valueDims, kernels }.Any(a => a.Length != count))
        {
            throw new NotSupportedException($"{src.Architecture}: encoder.stacks.* need one entry per stack.");
        }

        foreach (string module in (string[])["frontend.conv0", "frontend.conv1", "frontend.conv2", "frontend.convnext.depthwise",
                     "frontend.convnext.pointwise1", "frontend.convnext.pointwise2"])
        {
            var w = Required($"encoder.{module}.weight");
            var shape = w.Shape.Rank == 2 ? new Shape(w.Shape[0], w.Shape[1], 1, 1) : w.Shape;
            weights[$"encoder.{module}.kernel"] = ToF32(w, $"encoder.{module}.kernel", shape);
        }

        _stacks = new Stack[count];
        int first = 0;
        for (int s = 0; s < count; s++)
        {
            string p = $"encoder.stacks.{s}.";
            var proj = Required(p + "proj.weight");
            int input = (int)proj.Shape[1].Fixed;
            int ds = (int)downsampling[s];
            if (input != ds * _hidden || proj.Shape[0].Fixed != dims[s])
            {
                throw new NotSupportedException($"{src.Architecture}: {p}proj.weight is {proj.Shape}, expected [{dims[s]}, {ds * _hidden}].");
            }

            AddProjections(weights, p, proj, (int)dims[s], ds);
            float[] residualScales = WeightConversions.ReadFloats(Required(p + "residual_scales"));
            if (residualScales.Length != layers[s] + 1)
            {
                throw new NotSupportedException($"{src.Architecture}: {p}residual_scales has {residualScales.Length} entries, expected {layers[s] + 1}.");
            }

            if (kernels[s] > 0)
            {
                for (int i = first; i < first + layers[s]; i++)
                {
                    string dw = $"encoder.layers.{i}.conv.depthwise.";
                    var w = Required(dw + "weight");
                    weights[dw + "kernel"] = ToF32(w, dw + "kernel", w.Shape);
                }
            }

            _stacks[s] = new Stack(s, first, (int)layers[s], (int)dims[s], ds, (int)heads[s], (int)queryDims[s], (int)valueDims[s], (int)kernels[s],
                WeightConversions.ReadFloats(Required(p + "input_scale"))[0], residualScales);
            first += (int)layers[s];
        }

        _outScale = WeightConversions.ReadFloats(Required("encoder.out_norm.scale"))[0];
        // GigaAM's BiasNorm-style output norm adds eps² (its parameter is the square root of the epsilon).
        float outEps = WeightConversions.ReadFloats(Required("encoder.out_norm.eps"))[0];
        _outEps = outEps * outEps;

        if (src.Weight("encoder.language.embedding") is { } embedding)
        {
            _languageSlots = (int)embedding.Shape[0].Fixed;
            int embeddingDim = (int)embedding.Shape[1].Fixed;
            weights["encoder.language.embedding.transposed"] = WeightInfo.Derived("encoder.language.embedding.transposed", DataType.F32,
                new Shape(embeddingDim, _languageSlots), () => Bytes(Transpose(WeightConversions.ReadFloats(embedding), _languageSlots, embeddingDim)));
            foreach (long layer in src.Arch("encoder.language.film_layers", Array.Empty<long>()))
            {
                var film = Required($"encoder.layers.{layer}.film.weight");
                int width = _stacks.First(st => layer >= st.First && layer < st.First + st.Layers).Width;
                if (film.Shape[0].Fixed != 2 * width || film.Shape[1].Fixed != embeddingDim)
                {
                    throw new NotSupportedException($"{src.Architecture}: encoder.layers.{layer}.film.weight is {film.Shape}, expected [{2 * width}, {embeddingDim}].");
                }

                _filmLayers.Add((int)layer);
            }

            if (src.Weight("encoder.language.fusion.up.weight") is { } up)
            {
                int inner = (int)up.Shape[0].Fixed;
                if (up.Shape[1].Fixed != _hidden + embeddingDim)
                {
                    throw new NotSupportedException($"{src.Architecture}: encoder.language.fusion.up.weight is {up.Shape}, expected [{inner}, {_hidden + embeddingDim}].");
                }

                // The fusion MLP's first layer over [row, embedding] as two products: the rows' columns and the language's.
                weights["encoder.language.fusion.up.hidden"] = WeightInfo.Derived("encoder.language.fusion.up.hidden", DataType.F32, new Shape(inner, _hidden),
                    () => Bytes(Columns(WeightConversions.ReadFloats(up), inner, _hidden + embeddingDim, 0, _hidden)));
                weights["encoder.language.fusion.up.language"] = WeightInfo.Derived("encoder.language.fusion.up.language", DataType.F32,
                    new Shape(inner, embeddingDim), () => Bytes(Columns(WeightConversions.ReadFloats(up), inner, _hidden + embeddingDim, _hidden, embeddingDim)));
                _lateFusion = true;
            }
        }
    }

    /// <inheritdoc/>
    public int Hidden => _hidden;

    /// <summary>The layers of all stacks.</summary>
    public int LayerCount => _stacks.Sum(s => s.Layers);

    /// <inheritdoc/>
    public Dim Rows(Dim frames)
    {
        // Two stride-2 3×3 convolutions with one frame of padding before and none after.
        for (int i = 0; i < 2; i++)
        {
            frames = (frames - 1).FloorDiv(2) + 1;
        }

        return frames;
    }

    /// <inheritdoc/>
    public Value Build(GraphBuilder b)
    {
        Value x;
        Value positions;
        Value? language = null;
        using (b.Group("input"))
        {
            var features = b.Input("features", InputRole.AudioFeatures, DataType.F32, new Shape(Dim.Sym(WellKnown.AudioFrameSymbol), _melBins));
            x = Frontend(b, features);
            positions = b.Input("positions", InputRole.Positions, DataType.I32, new Shape(x.Shape[0], 1));
            if (_languageSlots > 0)
            {
                // The language prompt: the normalized slot vector of the language tag, times the embedding table.
                var prompt = b.Input("prompt", InputRole.Other, DataType.F32, new Shape(1, _languageSlots));
                language = b.Linear(prompt, "encoder.language.embedding.transposed", null, "language_embedding");
            }
        }

        foreach (var stack in _stacks)
        {
            x = RunStack(b, x, positions, language, stack);
        }

        using (b.Group("encoder.out_norm"))
        {
            x = b.Scale(b.RmsNorm(x, null, _outEps), _outScale, 0f, "encoder_out");
        }

        if (!_lateFusion)
        {
            return x;
        }

        using (b.Group("encoder.language.fusion"))
        {
            // x + down(relu(up([x, embedding]))).
            const string p = "encoder.language.fusion.";
            var up = b.Add(b.Linear(x, p + "up.hidden", b.HasWeight(p + "up.bias") ? p + "up.bias" : null), b.Linear(language!, p + "up.language", null));
            return b.Add(x, Linear(b, b.Unary("Relu", up), p + "down"), "fused_out");
        }
    }

    private Value Frontend(GraphBuilder b, Value features)
    {
        var x = b.Reshape(features, 0, 1, _melBins);
        long[] pads = _causal ? [2, 1, 0, 1] : [1, 1, 1, 1];
        x = Activation(b, Conv(b, x, "encoder.frontend.conv0", [1, 1], pads, 1), left: false);
        x = Activation(b, Conv(b, x, "encoder.frontend.conv1", [2, 2], [1, 0, 1, 0], 1), left: false);
        x = Activation(b, Conv(b, x, "encoder.frontend.conv2", [2, 2], [1, 0, 1, 0], 1), left: false);

        // ConvNeXt block: depthwise K×K, pointwise expansion, activation, pointwise projection, residual.
        long channels = x.Shape[1].Fixed;
        long k = b.Weight("encoder.frontend.convnext.depthwise.kernel").Shape[2].Fixed;
        long half = (k - 1) / 2;
        long[] dwPads = _causal ? [k - 1, half, 0, half] : [half, half, half, half];
        var y = Conv(b, x, "encoder.frontend.convnext.depthwise", [1, 1], dwPads, channels);
        y = Activation(b, Conv(b, y, "encoder.frontend.convnext.pointwise1", [1, 1], [0, 0, 0, 0], 1), left: true);
        x = b.Add(x, Conv(b, y, "encoder.frontend.convnext.pointwise2", [1, 1], [0, 0, 0, 0], 1));
        x = b.Reshape(x, 0, x.Shape[1].Fixed * x.Shape[2].Fixed);
        return Linear(b, x, "encoder.frontend.out", "frontend_out");
    }

    private Value RunStack(GraphBuilder b, Value x, Value positions, Value? language, Stack stack)
    {
        using var _ = b.Group($"encoder.stacks.{stack.Index}");
        string p = $"encoder.stacks.{stack.Index}.";
        var stackPositions = positions;
        Value projected;
        if (stack.Downsampling == 1)
        {
            projected = b.Linear(x, p + "proj.scaled");
        }
        else
        {
            // ds consecutive rows joined (zero rows padded at the end) and projected in one strided convolution; the same convolution
            // over the positions picks each group's first position, divided by ds: the downsampled row's position.
            long ds = stack.Downsampling;
            var attrs = Attributes.From(("stride", ds), ("pad_right", ds - 1));
            projected = b.Emit1("Conv1d", [x, b.Weight(p + "proj.kernel")], attrs, p + "down");
            float[] pickFirst = new float[ds];
            pickFirst[0] = 1f;
            var pick = b.Constant(p + "pick_first", DataType.F32, new Shape(1, 1, ds), Bytes(pickFirst));
            var firsts = b.Emit1("Conv1d", [b.Emit1("Cast", [positions], Attributes.From(("type", "f32"))), pick], attrs);
            stackPositions = b.Emit1("Cast", [b.Scale(firsts, 1f / ds)], Attributes.From(("type", "i32")));
        }

        var (cos, sin) = RotaryTables(b, stackPositions, stack.QueryDim);
        var sum = b.Scale(projected, stack.ResidualScales[0]);
        var h = stack.InputScale == 1f ? projected : b.Scale(projected, stack.InputScale);
        for (int i = 0; i < stack.Layers; i++)
        {
            h = Layer(b, h, cos, sin, stack, stack.First + i);
            if (language is not null && _filmLayers.Contains(stack.First + i))
            {
                h = Film(b, h, language, stack.Width, $"encoder.layers.{stack.First + i}.film");
            }

            sum = b.Add(sum, b.Scale(h, stack.ResidualScales[i + 1]));
        }

        Value back;
        if (stack.Downsampling == 1)
        {
            back = b.Linear(sum, p + "proj.transposed");
        }
        else
        {
            var up = b.Emit1("ConvTranspose1d", [sum, b.Weight(p + "proj.kernel")], Attributes.From(("stride", (long)stack.Downsampling)), p + "up");
            back = b.Reshape(b.Emit1("GatherAxis", [up, positions], Attributes.From(("axis", 0L))), 0, _hidden);
        }

        return b.Add(x, back);
    }

    private Value Layer(GraphBuilder b, Value x, Value cos, Value sin, Stack stack, int index)
    {
        using var _ = b.Group($"encoder.layers.{index}");
        string p = $"encoder.layers.{index}.";
        var h = b.Add(x, FeedForward(b, x, p + "ff1."));
        h = b.Add(h, Attention(b, x, h, cos, sin, stack, p + "attention."));
        if (stack.Kernel > 0)
        {
            h = b.Add(h, Convolution(b, h, stack.Width, p + "conv."));
            h = b.Add(h, FeedForward(b, h, p + "ff2."));
        }

        return b.RmsNorm(b.Add(x, b.Scale(b.Sub(h, x), 0.25f)), b.Weight(p + "norm.weight"), _eps, p + "out");
    }

    /// <summary>GigaAM's language FiLM after a layer: <c>h · (1 + γ) + β</c> with <c>[γ, β] = film(embedding)</c>.</summary>
    private static Value Film(GraphBuilder b, Value h, Value language, int width, string module)
    {
        using var _ = b.Group(module);
        var film = Linear(b, language, module);
        return b.Add(b.Mul(h, b.Scale(b.Slice(film, 1, 0, width), 1f, 1f)), b.Slice(film, 1, width, width), module + ".out");
    }

    private Value Attention(GraphBuilder b, Value queryInput, Value valueInput, Value cos, Value sin, Stack stack, string p)
    {
        int qk = stack.Heads * stack.QueryDim;
        int v = stack.Heads * stack.ValueDim;
        var qkProj = Linear(b, b.RmsNorm(queryInput, b.Weight(p + "norm.weight"), _eps), p + "qk");
        var q = Rotate(b, b.Reshape(b.Slice(qkProj, 1, 0, qk), 0, stack.Heads, stack.QueryDim), cos, sin, stack);
        var k = Rotate(b, b.Reshape(b.Slice(qkProj, 1, qk, qk), 0, stack.Heads, stack.QueryDim), cos, sin, stack);
        var vg = Linear(b, valueInput, p + "vg");
        var values = b.Mul(b.Slice(vg, 1, 0, v), b.Sigmoid(b.Slice(vg, 1, v, v)));
        var gate = b.Sigmoid(b.Slice(vg, 1, 2 * v, v));
        var attn = b.Emit1("Attention", [q, k, b.Reshape(values, 0, stack.Heads, stack.ValueDim)],
            Attributes.From(("scale", 1f / MathF.Sqrt(stack.QueryDim)), ("causal", false)), p + "attn");
        return Linear(b, b.Mul(b.Reshape(attn, 0, v), gate), p + "o", p + "attn_out");
    }

    /// <summary>Rotary positions on the pairs (2i, 2i + 1) of every head.</summary>
    private static Value Rotate(GraphBuilder b, Value x, Value cos, Value sin, Stack stack)
    {
        int pairs = stack.QueryDim / 2;
        var split = b.Reshape(x, 0, stack.Heads, pairs, 2);
        var even = b.Slice(split, 3, 0, 1);
        var odd = b.Slice(split, 3, 1, 1);
        var re = b.Sub(b.Mul(even, cos), b.Mul(odd, sin));
        var im = b.Add(b.Mul(even, sin), b.Mul(odd, cos));
        return b.Reshape(b.Concat(3, re, im), 0, stack.Heads, stack.QueryDim);
    }

    private static (Value Cos, Value Sin) RotaryTables(GraphBuilder b, Value positions, int queryDim)
    {
        int pairs = queryDim / 2;
        var cos = b.Reshape(b.Gather(b.Weight($"encoder.rope.{queryDim}.cos"), positions), 0, 1, pairs, 1);
        var sin = b.Reshape(b.Gather(b.Weight($"encoder.rope.{queryDim}.sin"), positions), 0, 1, pairs, 1);
        return (cos, sin);
    }

    private Value Convolution(GraphBuilder b, Value x, int dim, string p)
    {
        var proj = Linear(b, x, p + "in");
        var a = b.Slice(proj, 1, 0, dim);
        var gate = b.Sigmoid(b.Slice(proj, 1, dim, dim));
        var mean = b.Mul(b.Emit1("Reduce", [a], Attributes.From(("mode", "mean"), ("axes", new long[] { 0 }), ("keepdims", true))),
            b.Weight(p + "mean_weights"));
        var kernel = b.Weight(p + "depthwise.kernel");
        long pad = (kernel.Shape[2].Fixed - 1) / 2;
        Value[] inputs = b.HasWeight(p + "depthwise.bias") ? [a, kernel, b.Weight(p + "depthwise.bias")] : [a, kernel];
        var conv = b.Emit1("Conv1d", inputs, Attributes.From(("pad_left", pad), ("pad_right", pad), ("groups", (long)dim)), p + "depthwise");
        return Linear(b, Activation(b, b.Mul(b.Add(conv, mean), gate), left: false), p + "out");
    }

    private Value FeedForward(GraphBuilder b, Value x, string p) => Linear(b, Activation(b, Linear(b, x, p + "up"), left: false), p + "down");

    private static Value Conv(GraphBuilder b, Value x, string module, long[] strides, long[] pads, long groups)
    {
        Value[] inputs = b.HasWeight(module + ".bias")
            ? [x, b.Weight(module + ".kernel"), b.Weight(module + ".bias")]
            : [x, b.Weight(module + ".kernel")];
        return b.Emit1("SequenceConv2d", inputs, Attributes.From(("strides", strides), ("pads", pads), ("groups", groups)), module);
    }

    /// <summary>
    /// SiLU, or GigaAM's shifted swish pair (Zipformer's SwishR / SwishL): <c>silu(a·x + b) + c·x + d</c> with fixed constants; the left form
    /// follows the ConvNeXt expansion.
    /// </summary>
    private Value Activation(GraphBuilder b, Value x, bool left) => _activation switch
    {
        "silu" => b.Silu(x),
        "swish" when left => b.Add(b.Silu(b.Scale(x, 0.6395216f, -2.0870407f)), b.Scale(x, -0.021007253f, 0.23033164f)),
        "swish" => b.Add(b.Silu(b.Scale(x, 0.68320286f, -0.31602f)), b.Scale(x, -0.0128980065f, 0.13324858f)),
        var other => throw new NotSupportedException($"{_src.Architecture}: unknown encoder activation '{other}'."),
    };

    private static Value Linear(GraphBuilder b, Value v, string module, string? name = null)
        => b.Linear(v, module + ".weight", b.HasWeight(module + ".bias") ? module + ".bias" : null, name);

    private WeightInfo Required(string name)
        => _src.Weight(name) ?? throw new NotSupportedException($"{_src.Architecture}: missing '{name}'.");

    /// <summary>
    /// The stack's scaled input projection: [E, H] and its transpose [H, E] without downsampling, otherwise one kernel [E, H, ds] (row j of a
    /// group is the input's slice j · H … (j + 1) · H) that both the strided <c>Conv1d</c> and the <c>ConvTranspose1d</c> take.
    /// </summary>
    private static void AddProjections(IDictionary<string, WeightInfo> weights, string p, WeightInfo proj, int dim, int ds)
    {
        int input = (int)proj.Shape[1].Fixed;
        int hidden = input / ds;
        float factor = (float)(Math.Pow(input, -0.5) / ProjectionRms);

        float[] Scaled()
        {
            float[] values = WeightConversions.ReadFloats(proj);
            for (int i = 0; i < values.Length; i++)
            {
                values[i] *= factor;
            }

            return values;
        }

        if (ds == 1)
        {
            weights[p + "proj.scaled"] = WeightInfo.Derived(p + "proj.scaled", DataType.F32, new Shape(dim, input), () => Bytes(Scaled()));
            weights[p + "proj.transposed"] = WeightInfo.Derived(p + "proj.transposed", DataType.F32, new Shape(input, dim), () =>
            {
                float[] scaled = Scaled();
                float[] transposed = new float[scaled.Length];
                for (int o = 0; o < dim; o++)
                {
                    for (int i = 0; i < input; i++)
                    {
                        transposed[i * dim + o] = scaled[o * input + i];
                    }
                }

                return Bytes(transposed);
            });
            return;
        }

        weights[p + "proj.kernel"] = WeightInfo.Derived(p + "proj.kernel", DataType.F32, new Shape(dim, hidden, ds), () =>
        {
            float[] scaled = Scaled();
            float[] kernel = new float[scaled.Length];
            for (int o = 0; o < dim; o++)
            {
                for (int j = 0; j < ds; j++)
                {
                    for (int c = 0; c < hidden; c++)
                    {
                        kernel[(o * hidden + c) * ds + j] = scaled[o * input + j * hidden + c];
                    }
                }
            }

            return Bytes(kernel);
        });
    }

    private static WeightInfo ToF32(WeightInfo w, string name, Shape shape)
        => w.Type != DataType.F32 ? WeightConversions.ToF32(w, name, shape) : w.As(name, shape);

    private static float[] Transpose(float[] values, int rows, int columns)
    {
        float[] transposed = new float[values.Length];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < columns; c++)
            {
                transposed[c * rows + r] = values[r * columns + c];
            }
        }

        return transposed;
    }

    /// <summary>Columns <paramref name="first"/> … <paramref name="first"/> + <paramref name="count"/> − 1 of a row-major [rows, columns] matrix.</summary>
    private static float[] Columns(float[] values, int rows, int columns, int first, int count)
    {
        float[] part = new float[rows * count];
        for (int r = 0; r < rows; r++)
        {
            Array.Copy(values, r * columns + first, part, r * count, count);
        }

        return part;
    }

    private static byte[] Bytes(float[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    /// <summary>One stack of layers at a downsampled rate.</summary>
    private sealed record Stack(int Index, int First, int Layers, int Width, int Downsampling, int Heads, int QueryDim, int ValueDim, int Kernel,
        float InputScale, float[] ResidualScales);
}
