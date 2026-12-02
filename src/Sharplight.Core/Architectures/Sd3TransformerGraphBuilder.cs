using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Builds the denoiser graph (<see cref="DiffusionGraphs.Denoise"/>) of an SD3-style MMDiT for one latent size and one conditioning
/// length: the latents are cut into p×p patches (tokens) and embedded, plus the 2D sin-cos position embeddings cropped from the centre
/// of a fixed grid; the timestep and the pooled text embedding form the modulation vector; every block attends jointly over the image
/// and text tokens (image first) with separate weights per stream, SD3.5's first blocks add a second, image-only attention, and the last
/// block only updates the image stream; the image tokens are projected back to latents. One image per run (a fixed batch of 1).
/// </summary>
/// <remarks>
/// Canonical weights (each <c>.weight</c> with its <c>.bias</c>, except the norm scales): <c>transformer.patch_embed</c> [D, C·p²]
/// (patch features ordered (channel, row in patch, column in patch)), <c>transformer.pos_embed</c> [G·G, D] (the grid of
/// <see cref="Sd3HyperParameters.PositionGrid"/>), <c>transformer.txt_in</c> [D, context], <c>transformer.time_in.in_layer|out_layer</c>,
/// <c>transformer.vector_in.in_layer|out_layer</c>; per block <c>transformer.joint.{i}.</c> <c>img_mod</c> [6D, D] (shift, scale, gate of
/// the attention, then of the MLP; [9D, D] with the second attention's shift, scale, gate), <c>txt_mod</c> [6D, D] ([2D, D] (shift,
/// scale) in the last block), <c>{img,txt}_attn.qkv</c> [3D, D], optional <c>{img,txt}_attn.norm_q|norm_k.weight</c> [head dim],
/// <c>img_attn.proj</c>, <c>txt_attn.proj</c> (not in the last block), <c>{img,txt}_mlp.up|down</c> (no <c>txt_mlp</c> in the last
/// block), with the second attention <c>img_attn2.qkv</c>, <c>img_attn2.norm_q|norm_k.weight</c>, <c>img_attn2.proj</c>;
/// <c>transformer.final.mod</c> [2D, D] (shift, scale), <c>transformer.final.linear</c> [p²·C, D] (output features ordered (row in
/// patch, column in patch, channel)).
/// <para>
/// With SD3 ControlNets (<see cref="Sd3ControlNetHyperParameters"/>, diffusers' <c>SD3ControlNetModel</c>) the graph is
/// <see cref="DiffusionGraphs.DenoiseControl"/>: per control condition (K, the first dimension of <see cref="DiffusionGraphs.ControlLatent"/>)
/// a ControlNet runs first on the same inputs: its own conditioning vector (timestep and the pooled text, or zeros for ControlNets with
/// <see cref="Sd3ControlNetHyperParameters.ZeroPooled"/>), the image tokens of its own patch and position embedding (or the transformer's)
/// plus the patch embedding of the control latents, its joint-attention blocks with the text tokens (InstantX) or image-only blocks (SD3.5
/// Large), and one residual projection per block scaled by the condition's <see cref="DiffusionGraphs.ControlScale"/>. Residuals are summed
/// over the conditions (diffusers' <c>SD3MultiControlNetModel</c>) and added to the image stream after transformer block i (all but the last,
/// which only updates the image stream) by index ⌊i / (blocks / residuals)⌋ (diffusers' <c>interval_control</c>). The control latents are the
/// VAE encoder's model latents ((mean − shift) · scale); ControlNets with <see cref="Sd3ControlNetHyperParameters.ZeroPooled"/> get them
/// without the shift (mean · scale), as diffusers' pipeline encodes them. An inpainting ControlNet
/// (<see cref="Sd3ControlNetHyperParameters.ExtraChannels"/>, alone) takes [K, C + 1, h, w]: the shifted latents of the masked image and the
/// inverted mask, embedded together, with zero pooled text (diffusers' <c>StableDiffusion3ControlNetInpaintingPipeline</c>).
/// </para>
/// </remarks>
internal sealed class Sd3TransformerGraphBuilder
{
    private const string P = "transformer.";
    private const float NormEps = 1e-6f;
    private const int FrequencyChannels = 256;

    private readonly GraphBuilder _b;
    private readonly Sd3HyperParameters _hp;
    private readonly int _textRows;
    private readonly int _imageRows;
    private readonly long _latentHeight;
    private readonly long _latentWidth;
    private readonly IReadOnlyList<Sd3ControlNetHyperParameters> _controls;
    private readonly int _conditions;
    private readonly float _controlLatentShift;
    private int _heads;
    private bool _qkNorm;
    private Value? _zeroPooled;

    private Sd3TransformerGraphBuilder(Func<string, WeightInfo?> weights, Sd3HyperParameters hp, long latentHeight, long latentWidth, int textRows,
        IReadOnlyList<Sd3ControlNetHyperParameters> controls, int conditions, float controlLatentShift)
    {
        _b = new GraphBuilder(controls.Count == 0 ? DiffusionGraphs.Denoise : DiffusionGraphs.DenoiseControl, weights);
        _hp = hp;
        _heads = hp.HeadCount;
        _qkNorm = hp.QkNorm;
        _controls = controls;
        _conditions = conditions;
        _controlLatentShift = controlLatentShift;
        _textRows = textRows;
        _latentHeight = latentHeight;
        _latentWidth = latentWidth;
        _imageRows = (int)(latentHeight / hp.PatchSize * (latentWidth / hp.PatchSize));
    }

    /// <summary>Builds the graph.</summary>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="hp">The transformer hyper-parameters.</param>
    /// <param name="latentHeight">Latent height (a multiple of the patch size).</param>
    /// <param name="latentWidth">Latent width (a multiple of the patch size).</param>
    /// <param name="textRows">Tokens of the text conditioning (CLIP and T5 rows together).</param>
    /// <param name="controls">
    /// The SD3 ControlNets to build <see cref="DiffusionGraphs.DenoiseControl"/> with (weights <c>controlnet.*</c>, <c>controlnet2.*</c>, ...), or
    /// null / empty for the plain <see cref="DiffusionGraphs.Denoise"/>.
    /// </param>
    /// <param name="conditions">
    /// Control conditions per run (K): the number of ControlNets when there are several, any count ≥ 1 for one ControlNet (it runs once per
    /// condition); 0 = one per ControlNet.
    /// </param>
    /// <param name="vaeShiftTimesScale">
    /// The VAE's shift factor times its scaling factor: added back to the control latents of ControlNets that take them unshifted.
    /// </param>
    public static ComputeGraph Build(Func<string, WeightInfo?> weights, Sd3HyperParameters hp, long latentHeight, long latentWidth, int textRows,
        IReadOnlyList<Sd3ControlNetHyperParameters>? controls = null, int conditions = 0, float vaeShiftTimesScale = 0f)
    {
        controls ??= [];
        if (controls.Count > 0)
        {
            conditions = conditions <= 0 ? controls.Count : conditions;
            if (controls.Count > 1 && conditions != controls.Count)
            {
                throw new ArgumentOutOfRangeException(nameof(conditions), $"{controls.Count} ControlNets take {controls.Count} control conditions, not {conditions}.");
            }

            if (controls.Count > 1 && controls.Any(net => net.Inpainting))
            {
                throw new NotSupportedException("An SD3 inpainting ControlNet (extra conditioning channels) runs alone, not in a multi-ControlNet set.");
            }

            foreach (var net in controls)
            {
                if (net.HiddenSize != hp.HiddenSize)
                {
                    throw new NotSupportedException($"The SD3 ControlNet is {net.HiddenSize} wide, the transformer {hp.HiddenSize}: it was trained for another SD3 model "
                        + "(InstantX's SD3 ControlNets condition SD3 Medium, Stability's SD3.5 Large ControlNets SD3.5 Large).");
                }
            }
        }

        return new Sd3TransformerGraphBuilder(weights, hp, latentHeight, latentWidth, textRows, controls, conditions, vaeShiftTimesScale).Build();
    }

    private ComputeGraph Build()
    {
        int d = _hp.HiddenSize;
        long rows = _latentHeight / _hp.PatchSize;
        long columns = _latentWidth / _hp.PatchSize;
        if (rows > _hp.PositionGrid || columns > _hp.PositionGrid)
        {
            throw new ArgumentException($"The image is {columns}×{rows} tokens; this SD3 transformer's position embeddings cover at most {_hp.PositionGrid}×{_hp.PositionGrid} "
                + $"({_hp.PositionGrid * _hp.PatchSize * 8} pixels).");
        }

        var latent = _b.Input(DiffusionGraphs.Latent, InputRole.Other, DataType.F32, new Shape(1, _hp.LatentChannels, _latentHeight, _latentWidth));
        var timestep = _b.Input(DiffusionGraphs.Timestep, InputRole.Other, DataType.F32, new Shape(1));
        var context = _b.Input(DiffusionGraphs.Context, InputRole.Other, DataType.F32, new Shape(1, _textRows, _hp.ContextDim));
        var pooled = _b.Input(DiffusionGraphs.Pooled, InputRole.Other, DataType.F32, new Shape(1, _hp.PooledDim));

        Value vector;
        using (_b.Group("conditioning"))
        {
            vector = _b.Add(Mlp(Sinusoids(timestep, "time_frequencies"), P + "time_in"), Mlp(pooled, P + "vector_in"));
        }

        var modulationInput = _b.Silu(vector);
        Value image;
        Value text;
        using (_b.Group("input"))
        {
            image = _b.Add(Linear(Patchify(latent), P + "patch_embed"), PositionEmbeddings(P, _hp.PositionGrid, rows, columns));
            text = Linear(_b.Reshape(context, _textRows, _hp.ContextDim), P + "txt_in");
        }

        var residuals = _controls.Count > 0 ? ControlNets(latent, context, timestep, pooled, image, rows, columns) : [];
        for (int i = 0; i < _hp.Layers; i++)
        {
            using var _ = _b.Group($"joint.{i}");
            bool last = i == _hp.Layers - 1;
            (image, text) = JointBlock(image, text, modulationInput, $"{P}joint.{i}.", last, dual: i < _hp.DualAttentionLayers);
            if (residuals.Count > 0 && !last)
            {
                // diffusers: interval_control = len(transformer_blocks) / len(residuals) (a float), residual int(i / interval_control).
                image = _b.Add(image, residuals[(int)(i / ((double)_hp.Layers / residuals.Count))]);
            }
        }

        using (_b.Group("output"))
        {
            var final = Linear(modulationInput, P + "final.mod");
            var normed = Modulate(image, Chunk(final, 0, d), Chunk(final, 1, d));
            _b.Output(DiffusionGraphs.Prediction, Unpatchify(Linear(normed, P + "final.linear")));
        }

        return _b.Build();
    }

    /// <summary>
    /// Every control condition's ControlNet pass (<see cref="ControlNet"/>); returns the residuals summed over the conditions (diffusers'
    /// <c>SD3MultiControlNetModel</c>), each scaled by its condition's <see cref="DiffusionGraphs.ControlScale"/>.
    /// </summary>
    private List<Value> ControlNets(Value latent, Value context, Value timestep, Value pooled, Value image, long rows, long columns)
    {
        int k = _conditions;
        // Inpainting ControlNets take the mask channel(s) after the latents (one ControlNet only).
        int channels = _hp.LatentChannels + _controls[0].ExtraChannels;
        var control = _b.Input(DiffusionGraphs.ControlLatent, InputRole.Other, DataType.F32, new Shape(k, channels, _latentHeight, _latentWidth));
        var scales = _b.Input(DiffusionGraphs.ControlScale, InputRole.Other, DataType.F32, new Shape(k));
        List<Value> total = [];
        for (int c = 0; c < k; c++)
        {
            int index = _controls.Count == 1 ? 0 : c;
            var scale = _b.Reshape(k == 1 ? scales : _b.Slice(scales, 0, c, 1), 1, 1);
            var input = k == 1 ? control : _b.Contiguous(_b.Slice(control, 0, c, 1));
            List<Value> residuals;
            using (_b.Group(c == 0 ? "controlnet" : $"controlnet.{c}"))
            {
                residuals = ControlNet(_controls[index], index, latent, context, timestep, pooled, image, input, scale, rows, columns);
            }

            // diffusers sums the nets' residuals up to the shorter list.
            total = total.Count == 0 ? residuals : [.. total.Zip(residuals, (a, b) => _b.Add(a, b))];
        }

        return total;
    }

    /// <summary>
    /// One SD3 ControlNet pass (diffusers' <c>SD3ControlNetModel.forward</c>): its conditioning vector, the image tokens (its own patch and
    /// position embedding, or the transformer's <paramref name="image"/>) plus the patch embedding of the control latents, its blocks, and each
    /// block's image stream through its residual projection times <paramref name="scale"/>.
    /// </summary>
    private List<Value> ControlNet(Sd3ControlNetHyperParameters net, int index, Value latent, Value context, Value timestep, Value pooled, Value image,
        Value control, Value scale, long rows, long columns)
    {
        string c = net.WeightPrefix;
        string tag = index == 0 ? "controlnet_" : $"controlnet{index + 1}_";
        if (net.PositionGrid > 0 && (rows > net.PositionGrid || columns > net.PositionGrid))
        {
            throw new ArgumentException($"The image is {columns}×{rows} tokens; the SD3 ControlNet's position embeddings cover at most {net.PositionGrid}×{net.PositionGrid}.");
        }

        // The inpainting pipeline zeroes the ControlNet's pooled text whatever force_zeros_for_pooled_projection says.
        bool zeroPooled = net.ZeroPooled || net.Inpainting;
        if (zeroPooled)
        {
            _zeroPooled ??= _b.Constant("controlnet_zero_pooled", DataType.F32, new Shape(1, _hp.PooledDim), new byte[sizeof(float) * _hp.PooledDim]);
        }

        var vector = _b.Add(Mlp(Sinusoids(timestep, tag + "time_frequencies"), c + "time_in"), Mlp(zeroPooled ? _zeroPooled! : pooled, c + "vector_in"));
        var modulationInput = _b.Silu(vector);
        if (net.PositionGrid > 0)
        {
            image = _b.Add(Linear(Patchify(latent), c + "patch_embed"), PositionEmbeddings(c, net.PositionGrid, rows, columns));
        }

        // The VAE encoder gives (mean - shift) * scale; ControlNets with force_zeros_for_pooled_projection take mean * scale (StableDiffusion3-
        // ControlNetPipeline), inpainting ControlNets (mean - shift) * scale followed by the inverted mask (prepare_image_with_mask).
        var latents = net.ZeroPooled && !net.Inpainting && _controlLatentShift != 0f ? _b.Scale(control, 1f, _controlLatentShift) : control;
        image = _b.Add(image, Linear(Patchify(latents, _hp.LatentChannels + net.ExtraChannels), c + "control_in"));
        var text = net.Joint ? Linear(_b.Reshape(context, _textRows, _hp.ContextDim), c + "txt_in") : null;
        _heads = net.HeadCount;
        _qkNorm = _b.HasWeight(c + "joint.0.img_attn.norm_q.weight");
        var residuals = new List<Value>();
        for (int i = 0; i < net.Layers; i++)
        {
            string p = $"{c}joint.{i}.";
            if (text is not null)
            {
                (image, text) = JointBlock(image, text, modulationInput, p, last: false, dual: i < net.DualAttentionLayers);
            }
            else
            {
                image = ImageBlock(image, modulationInput, p);
            }

            residuals.Add(_b.Mul(Linear(image, $"{c}blocks.{i}"), scale));
        }

        _heads = _hp.HeadCount;
        _qkNorm = _hp.QkNorm;
        return residuals;
    }

    /// <summary>
    /// An image-only block (diffusers' <c>SD3SingleTransformerBlock</c>, the blocks of SD3.5 Large's ControlNets): modulated pre-norm
    /// self-attention over the image tokens and a modulated MLP, with the modulation chunks of a joint block's image stream.
    /// </summary>
    private Value ImageBlock(Value image, Value modulationInput, string p)
    {
        int d = _hp.HiddenSize;
        var mod = Linear(modulationInput, p + "img_mod");
        var (q, k, v) = Projections(Modulate(image, Chunk(mod, 0, d), Chunk(mod, 1, d)), p + "img_attn", _imageRows);
        image = _b.Add(image, _b.Mul(Chunk(mod, 2, d), Linear(Attend(q, k, v, _imageRows), p + "img_attn.proj")));
        return _b.Add(image, _b.Mul(Chunk(mod, 5, d), FeedForward(Modulate(image, Chunk(mod, 3, d), Chunk(mod, 4, d)), p + "img_mlp")));
    }

    /// <summary>The position embeddings of the image tokens [rows · columns, D]: the centre crop of the stored grid (<c>{prefix}pos_embed</c>).</summary>
    private Value PositionEmbeddings(string prefix, int grid, long rows, long columns)
    {
        long top = (grid - rows) / 2;
        long left = (grid - columns) / 2;
        var table = _b.Reshape(_b.Weight(prefix + "pos_embed"), grid, grid, _hp.HiddenSize);
        var crop = _b.Slice(_b.Slice(table, 0, top, rows), 1, left, columns);
        var embeddings = _b.Reshape(_b.Contiguous(crop), rows * columns, _hp.HiddenSize);
        return _b.Emit1("Cast", [embeddings], Attributes.From(("type", "f32")));
    }

    /// <summary>
    /// A joint-attention block: modulated pre-norm attention over the image and text tokens together (each stream with its own
    /// projections), the optional second image-only attention from the same normed input, and modulated MLPs. The last block only
    /// projects the text stream to keys and values (its text output is unused).
    /// </summary>
    private (Value Image, Value Text) JointBlock(Value image, Value text, Value modulationInput, string p, bool last, bool dual)
    {
        int d = _hp.HiddenSize;
        var imageMod = Linear(modulationInput, p + "img_mod");
        var textMod = Linear(modulationInput, p + "txt_mod");
        var normedImage = _b.Emit1("LayerNorm", [image], Attributes.From(("eps", NormEps)));
        var normedText = _b.Emit1("LayerNorm", [text], Attributes.From(("eps", NormEps)));
        var (iq, ik, iv) = Projections(Affine(normedImage, Chunk(imageMod, 0, d), Chunk(imageMod, 1, d)), p + "img_attn", _imageRows);
        var (tq, tk, tv) = Projections(Affine(normedText, Chunk(textMod, 0, d), Chunk(textMod, 1, d)), p + "txt_attn", _textRows);
        var attended = Attend(_b.Concat(0, iq, tq), _b.Concat(0, ik, tk), _b.Concat(0, iv, tv), _imageRows + _textRows);
        var imageAttention = _b.Slice(attended, 0, 0, _imageRows);
        image = _b.Add(image, _b.Mul(Chunk(imageMod, 2, d), Linear(imageAttention, p + "img_attn.proj")));
        if (dual)
        {
            var (q2, k2, v2) = Projections(Affine(normedImage, Chunk(imageMod, 6, d), Chunk(imageMod, 7, d)), p + "img_attn2", _imageRows);
            image = _b.Add(image, _b.Mul(Chunk(imageMod, 8, d), Linear(Attend(q2, k2, v2, _imageRows), p + "img_attn2.proj")));
        }

        image = _b.Add(image, _b.Mul(Chunk(imageMod, 5, d), FeedForward(Modulate(image, Chunk(imageMod, 3, d), Chunk(imageMod, 4, d)), p + "img_mlp")));
        if (last)
        {
            return (image, text);
        }

        var textAttention = _b.Slice(attended, 0, _imageRows, _textRows);
        text = _b.Add(text, _b.Mul(Chunk(textMod, 2, d), Linear(textAttention, p + "txt_attn.proj")));
        text = _b.Add(text, _b.Mul(Chunk(textMod, 5, d), FeedForward(Modulate(text, Chunk(textMod, 3, d), Chunk(textMod, 4, d)), p + "txt_mlp")));
        return (image, text);
    }

    /// <summary>The query, key and value heads of one stream, queries and keys RMS-normed when the model has the norms.</summary>
    private (Value Q, Value K, Value V) Projections(Value x, string p, int rows)
    {
        int d = _hp.HiddenSize;
        var qkv = Linear(x, p + ".qkv");
        var q = Heads(_b.Contiguous(_b.Slice(qkv, 1, 0, d)), rows);
        var k = Heads(_b.Contiguous(_b.Slice(qkv, 1, d, d)), rows);
        var v = Heads(_b.Contiguous(_b.Slice(qkv, 1, 2 * d, d)), rows);
        if (_b.HasWeight(p + ".norm_q.weight"))
        {
            q = _b.RmsNorm(q, _b.Weight(p + ".norm_q.weight"), NormEps);
            k = _b.RmsNorm(k, _b.Weight(p + ".norm_k.weight"), NormEps);
        }

        return (q, k, v);
    }

    /// <summary>Bidirectional attention; returns rows [T, D].</summary>
    private Value Attend(Value q, Value k, Value v, int rows)
    {
        // f16 products with f32 accumulation (tensor-core flash attention) when queries and keys are RMS-normed (SD3.5, as FLUX): their
        // scores stay small. SD3's unnormed queries and keys give large scores whose f16 rounding costs ~1 % of the output.
        var attended = _b.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(_hp.HiddenSize / _heads)), ("causal", false),
            (StandardOps.F16ProductsAttribute, _qkNorm)));
        return _b.Reshape(attended, rows, _hp.HiddenSize);
    }

    private Value Heads(Value x, int rows) => _b.Reshape(x, rows, _heads, _hp.HiddenSize / _heads);

    /// <summary>LayerNorm without affine parameters, then x · (1 + scale) + shift (per-feature vectors [1, D]).</summary>
    private Value Modulate(Value x, Value shift, Value scale) => Affine(_b.Emit1("LayerNorm", [x], Attributes.From(("eps", NormEps))), shift, scale);

    private Value Affine(Value normed, Value shift, Value scale) => _b.Add(_b.Mul(normed, _b.Scale(scale, 1f, 1f)), shift);

    /// <summary>Chunk <paramref name="index"/> of width <paramref name="width"/> of a modulation vector [1, k·D].</summary>
    private Value Chunk(Value modulation, int index, int width) => _b.Slice(modulation, 1, (long)index * width, width);

    private Value FeedForward(Value x, string p) => Linear(_b.Unary("GeluTanh", Linear(x, p + ".up")), p + ".down");

    /// <summary>Two linear layers with a SiLU between (the timestep and pooled-text embedders).</summary>
    private Value Mlp(Value x, string p) => Linear(_b.Silu(Linear(x, p + ".in_layer")), p + ".out_layer");

    private Value Linear(Value x, string module) => _b.Linear(x, module + ".weight", _b.HasWeight(module + ".bias") ? module + ".bias" : null);

    /// <summary>
    /// The sinusoidal embedding of the timestep [1] into 256 channels, cosines first, frequencies 10000^(−i / 128) (diffusers'
    /// <c>Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)</c>).
    /// </summary>
    private Value Sinusoids(Value values, string name)
    {
        int half = FrequencyChannels / 2;
        var frequencies = new float[half];
        for (int i = 0; i < half; i++)
        {
            frequencies[i] = (float)Math.Exp(-Math.Log(10000) * i / half);
        }

        var table = _b.Constant(name, DataType.F32, new Shape(1, half), MemoryMarshal.AsBytes(frequencies.AsSpan()).ToArray());
        var arguments = _b.Mul(_b.Reshape(values, 1, 1), table);
        return _b.Concat(1, _b.Unary("Cos", arguments), _b.Unary("Sin", arguments));
    }

    /// <summary>Latents [1, C, h, w] → patch rows [h/p · w/p, C·p·p], features ordered (channel, row in patch, column in patch).</summary>
    private Value Patchify(Value latent, int channels = 0)
    {
        int p = _hp.PatchSize;
        int c = channels > 0 ? channels : _hp.LatentChannels;
        long rows = _latentHeight / p;
        long columns = _latentWidth / p;
        var split = _b.Reshape(latent, c, rows, p, columns, p);
        var ordered = _b.Contiguous(_b.Permute(split, 1, 3, 0, 2, 4));
        return _b.Reshape(ordered, rows * columns, (long)c * p * p);
    }

    /// <summary>Patch rows [h/p · w/p, p·p·C] (features ordered (row in patch, column in patch, channel)) → latents [1, C, h, w].</summary>
    private Value Unpatchify(Value patches)
    {
        int p = _hp.PatchSize;
        int c = _hp.LatentChannels;
        long rows = _latentHeight / p;
        long columns = _latentWidth / p;
        var split = _b.Reshape(patches, rows, columns, p, p, c);
        var ordered = _b.Contiguous(_b.Permute(split, 4, 0, 2, 1, 3));
        return _b.Reshape(ordered, 1, c, _latentHeight, _latentWidth);
    }
}
