using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Builds the denoiser graph (<see cref="DiffusionGraphs.Denoise"/>) of a FLUX-style rectified-flow transformer for one latent size
/// and one prompt length: the latents are cut into p×p patches (tokens), the timestep (and, guidance-distilled, the guidance scale)
/// and the pooled text embedding form the modulation vector, dual-stream blocks attend jointly over the text and image tokens with
/// separate weights per stream, single-stream blocks run over the joined sequence (attention and MLP in parallel), and the image
/// tokens are projected back to latents. Attention uses per-head RMS-normed queries and keys and 3-axis RoPE over (0, row, column)
/// positions (text tokens at the origin). One image per run (a fixed batch of 1). Qwen-Image's MMDiT is the same network without
/// single-stream blocks, pooled embedding or guidance: the text features RMS-normed first, separate q/k/v projections, centred RoPE
/// positions (<see cref="FluxHyperParameters.CenteredPositions"/>). With FLUX ControlNets (<see cref="FluxControlNetHyperParameters"/>) the graph
/// is <see cref="DiffusionGraphs.DenoiseControl"/>: per control condition (K, the first dimension of the control inputs) a ControlNet's own
/// embedders and blocks run first on the same inputs, its image tokens plus the projected control latents (<see cref="DiffusionGraphs.ControlLatent"/>)
/// or the packed hint block output of the control pixels (<see cref="DiffusionGraphs.ControlImage"/>, XLabs), its text tokens after the
/// control mode's embedding row for union ControlNets (<see cref="DiffusionGraphs.ControlMode"/>, at the text tokens' RoPE position), and the
/// residual projection of each of its blocks, times the condition's <see cref="DiffusionGraphs.ControlScale"/>, summed over the conditions, is
/// added to the image stream after the transformer's blocks (block i takes residual ⌊i / ⌈blocks / residuals⌉⌋, as diffusers'
/// <c>FluxTransformer2DModel</c>, or i mod residuals for XLabs ControlNets, diffusers' <c>controlnet_blocks_repeat</c>). Condition k runs
/// ControlNet k of a multi-ControlNet set, or the only ControlNet for every condition (diffusers' <c>FluxMultiControlNetModel</c>).
/// </summary>
/// <remarks>
/// Canonical weights (each <c>.weight</c> with its <c>.bias</c>, except the norm scales): <c>transformer.img_in</c> [D, C·p²],
/// <c>transformer.txt_in</c> [D, context], optional <c>transformer.txt_norm.weight</c> [context], <c>transformer.time_in.in_layer|out_layer</c>,
/// <c>transformer.vector_in.in_layer|out_layer</c> (with a pooled embedding),
/// optional <c>transformer.guidance_in.in_layer|out_layer</c>; per dual-stream block <c>transformer.double.{i}.</c>
/// <c>{img,txt}_mod</c> [6D, D] (shift, scale, gate of the attention, then of the MLP), <c>{img,txt}_attn.qkv</c> [3D, D] (or
/// <c>{img,txt}_attn.q|k|v</c> [D, D]),
/// <c>{img,txt}_attn.norm_q|norm_k.weight</c> [head dim], <c>{img,txt}_attn.proj</c>, <c>{img,txt}_mlp.up|down</c>; per single-stream
/// block <c>transformer.single.{i}.</c> <c>mod</c> [3D, D], <c>linear1</c> [3D + M, D] (q, k, v, MLP input), <c>norm_q|norm_k.weight</c>,
/// <c>linear2</c> [D, D + M]; <c>transformer.final.mod</c> [2D, D] (shift, scale), <c>transformer.final.linear</c> [C·p², D].
/// Patch features are ordered (channel, row in patch, column in patch).
/// </remarks>
internal sealed class FluxTransformerGraphBuilder
{
    private const string P = "transformer.";
    private const float NormEps = 1e-6f;
    private const int FrequencyChannels = 256;
    private const float F16ProductBound = 50f;

    private readonly GraphBuilder _b;
    private readonly Func<string, WeightInfo?> _weights;
    private readonly FluxHyperParameters _hp;
    private int _textRows;
    private readonly int _imageRows;
    private readonly int _outputRows;
    private readonly int _references;
    private readonly long _latentHeight;
    private readonly long _latentWidth;
    private readonly IReadOnlyList<FluxControlNetHyperParameters> _controls;
    private readonly int _conditions;
    private Value _positions = null!;
    private Value? _modePositions;
    private Value _frequencyFactors = null!;
    private Value? _modulations;
    private Value? _keyBias;
    private Value _modulationInput = null!;
    private Value? _zeroModulationInput;
    private readonly Dictionary<string, Value> _sharedModulations = new(StringComparer.Ordinal);

    private FluxTransformerGraphBuilder(Func<string, WeightInfo?> weights, FluxHyperParameters hp, long latentHeight, long latentWidth, int textRows, int references,
        IReadOnlyList<FluxControlNetHyperParameters> controls, int conditions)
    {
        _b = new GraphBuilder(controls.Count == 0 ? DiffusionGraphs.Denoise : DiffusionGraphs.DenoiseControl, weights);
        _controls = controls;
        _conditions = conditions;
        _weights = weights;
        _hp = hp;
        _textRows = textRows;
        _latentHeight = latentHeight;
        _latentWidth = latentWidth;
        _outputRows = (int)(latentHeight / hp.PatchSize * (latentWidth / hp.PatchSize));
        _references = references;
        // The image stream holds the image's tokens followed by those of the reference images (editing).
        _imageRows = _outputRows * (1 + references);
    }

    /// <summary>Builds the graph.</summary>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="hp">The transformer hyper-parameters.</param>
    /// <param name="latentHeight">Latent height (a multiple of the patch size).</param>
    /// <param name="latentWidth">Latent width (a multiple of the patch size).</param>
    /// <param name="textRows">Tokens of the text conditioning.</param>
    /// <param name="references">
    /// Reference images of an editing model (input <see cref="DiffusionGraphs.ReferenceLatent"/> [R, C, h, w], latents of the output's size), or 0.
    /// </param>
    /// <param name="controls">
    /// The FLUX ControlNets to build <see cref="DiffusionGraphs.DenoiseControl"/> with (weights <c>controlnet.*</c>, <c>controlnet2.*</c>, ...), or
    /// null / empty for <see cref="DiffusionGraphs.Denoise"/>.
    /// </param>
    /// <param name="conditions">
    /// Control conditions per run (K): the number of ControlNets when there are several, any count ≥ 1 for one ControlNet (it runs once per
    /// condition); 0 for that default.
    /// </param>
    public static ComputeGraph Build(Func<string, WeightInfo?> weights, FluxHyperParameters hp, long latentHeight, long latentWidth, int textRows, int references = 0,
        IReadOnlyList<FluxControlNetHyperParameters>? controls = null, int conditions = 0)
    {
        controls ??= [];
        if (references > hp.MaxReferences)
        {
            throw new ArgumentOutOfRangeException(nameof(references), $"The transformer takes at most {hp.MaxReferences} reference image(s).");
        }

        if (controls.Count > 0 && (references > 0 || hp.ApproximatorLayers > 0 || hp.SharedModulation || hp.MaskedText || hp.CenteredPositions))
        {
            throw new NotSupportedException("FLUX ControlNets condition the FLUX.1 transformer without reference images.");
        }

        if (controls.Count > 0)
        {
            conditions = conditions <= 0 ? controls.Count : conditions;
            if (controls.Count > 1 && conditions != controls.Count)
            {
                throw new ArgumentOutOfRangeException(nameof(conditions), $"{controls.Count} ControlNets take {controls.Count} control conditions, not {conditions}.");
            }

            if (controls.Any(c => c.Hint != controls[0].Hint))
            {
                throw new NotSupportedException("A multi-ControlNet set mixes XLabs ControlNets (control pixels through a hint block) with ControlNets that take the "
                    + "control image's latents; diffusers' FluxControlNetPipeline does not run such a set either.");
            }
        }

        return new FluxTransformerGraphBuilder(weights, hp, latentHeight, latentWidth, textRows, references, controls, conditions).Build();
    }

    private ComputeGraph Build()
    {
        int d = _hp.HiddenSize;
        var latent = _b.Input(DiffusionGraphs.Latent, InputRole.Other, DataType.F32, new Shape(1, _hp.LatentChannels, _latentHeight, _latentWidth));
        var timestep = _b.Input(DiffusionGraphs.Timestep, InputRole.Other, DataType.F32, new Shape(1));
        var context = _b.Input(DiffusionGraphs.Context, InputRole.Other, DataType.F32, new Shape(1, _textRows, _hp.ContextDim));
        DeclarePositions();
        if (_hp.MaskedText)
        {
            // Masked text keys get −1e9 (0 → −1e9, 1 → 0); the image keys none.
            var mask = _b.Input(DiffusionGraphs.ContextMask, InputRole.Other, DataType.F32, new Shape(1, _textRows));
            var zeros = _b.Constant("image_key_bias", DataType.F32, new Shape(_imageRows), new byte[_imageRows * sizeof(float)]);
            _keyBias = _b.Concat(0, _b.Reshape(_b.Scale(mask, 1e9f, -1e9f), _textRows), zeros);
        }

        Value? guidance = null;
        Value? pooled = null;
        using (_b.Group("conditioning"))
        {
            if (_hp.ApproximatorLayers > 0)
            {
                _modulations = Approximator(timestep);
            }
            else
            {
                guidance = _hp.GuidanceEmbed ? _b.Input(DiffusionGraphs.Guidance, InputRole.Other, DataType.F32, new Shape(1)) : null;
                pooled = _hp.PooledDim > 0 ? _b.Input(DiffusionGraphs.Pooled, InputRole.Other, DataType.F32, new Shape(1, _hp.PooledDim)) : null;
                _modulationInput = _b.Silu(ConditioningVector(P, timestep, guidance, pooled));
                if (_hp.ZeroConditionTimestep && _references > 0)
                {
                    // Qwen-Image-Edit-2511: the reference images' tokens are modulated as at timestep 0 (diffusers' zero_cond_t).
                    _zeroModulationInput = _b.Silu(Mlp(Sinusoids(_b.Scale(timestep, 0f), "time_frequencies_zero", FrequencyChannels), P + "time_in"));
                }
            }
        }

        Value image;
        Value text;
        using (_b.Group("input"))
        {
            image = Linear(Patchify(latent), P + "img_in");
            if (_references > 0)
            {
                var referenceLatents = _b.Input(DiffusionGraphs.ReferenceLatent, InputRole.Other, DataType.F32,
                    new Shape(_references, _hp.LatentChannels, _latentHeight, _latentWidth));
                var parts = new List<Value> { image };
                for (int r = 0; r < _references; r++)
                {
                    parts.Add(Linear(Patchify(_b.Contiguous(_b.Slice(referenceLatents, 0, r, 1))), P + "img_in"));
                }

                image = _b.Concat(0, [.. parts]);
            }
            text = _b.Reshape(context, _textRows, _hp.ContextDim);
            if (_b.HasWeight(P + "txt_norm.weight"))
            {
                // Qwen-Image RMS-normalizes the text features before projecting them.
                text = _b.RmsNorm(text, _b.Weight(P + "txt_norm.weight"), NormEps);
            }

            text = Linear(text, P + "txt_in");
        }

        List<Value> doubleResiduals = [];
        List<Value> singleResiduals = [];
        if (_controls.Count > 0)
        {
            (doubleResiduals, singleResiduals) = ControlNets(latent, context, timestep, guidance, pooled);
        }

        // XLabs ControlNets repeat their residuals over the transformer's dual-stream blocks.
        bool repeat = _controls.Count > 0 && _controls[0].Hint;

        for (int i = 0; i < _hp.DoubleLayers; i++)
        {
            using var _ = _b.Group($"double.{i}");
            (image, text) = DoubleBlock(image, text, i, $"{P}double.{i}.");
            if (doubleResiduals.Count > 0)
            {
                image = _b.Add(image, doubleResiduals[repeat ? i % doubleResiduals.Count : i / ResidualInterval(_hp.DoubleLayers, doubleResiduals.Count)]);
            }
        }

        var x = _b.Concat(0, text, image);
        for (int i = 0; i < _hp.SingleLayers; i++)
        {
            using var _ = _b.Group($"single.{i}");
            x = SingleBlock(x, i, $"{P}single.{i}.");
            if (singleResiduals.Count > 0)
            {
                var residual = singleResiduals[i / ResidualInterval(_hp.SingleLayers, singleResiduals.Count)];
                x = _b.Concat(0, _b.Slice(x, 0, 0, _textRows), _b.Add(_b.Slice(x, 0, _textRows, _imageRows), residual));
            }
        }

        using (_b.Group("output"))
        {
            image = _b.Slice(x, 0, _textRows, _outputRows);
            var final = Modulation(P + "final.mod", 2, ModulationRows - 2);
            var normed = Modulate(image, Chunk(final, 0, d), Chunk(final, 1, d));
            _b.Output(DiffusionGraphs.Prediction, Unpatchify(Linear(normed, P + "final.linear")));
        }

        return _b.Build();
    }

    /// <summary>
    /// The conditioning vector of a transformer (prefix <paramref name="p"/>): timestep, optional guidance and pooled text embeddings; its
    /// constants' names start with <paramref name="tag"/>.
    /// </summary>
    private Value ConditioningVector(string p, Value timestep, Value? guidance, Value? pooled, string tag = "")
    {
        var vector = Mlp(Sinusoids(timestep, tag + "time_frequencies", FrequencyChannels), p + "time_in");
        if (guidance is not null && _b.HasWeight(p + "guidance_in.in_layer.weight"))
        {
            vector = _b.Add(vector, Mlp(Sinusoids(_b.Scale(guidance, 1000f), tag + "guidance_frequencies", FrequencyChannels), p + "guidance_in"));
        }

        if (pooled is not null)
        {
            vector = _b.Add(vector, Mlp(pooled, p + "vector_in"));
        }

        return vector;
    }

    /// <summary>diffusers' <c>interval_control</c>: transformer blocks per ControlNet residual, ⌈blocks / residuals⌉.</summary>
    private static int ResidualInterval(int blocks, int residuals) => (blocks + residuals - 1) / residuals;

    /// <summary>
    /// Every control condition's ControlNet pass (<see cref="ControlNet"/>); returns the residuals of the dual- and single-stream blocks summed
    /// over the conditions (diffusers' <c>FluxMultiControlNetModel</c>), each scaled by its condition's <see cref="DiffusionGraphs.ControlScale"/>.
    /// </summary>
    private (List<Value> Double, List<Value> Single) ControlNets(Value latent, Value context, Value timestep, Value? guidance, Value? pooled)
    {
        int k = _conditions;
        bool hint = _controls[0].Hint;
        var control = hint
            ? _b.Input(DiffusionGraphs.ControlImage, InputRole.Media, DataType.F32, new Shape(k, 3, _latentHeight * HintDownscale(_controls[0]), _latentWidth * HintDownscale(_controls[0])))
            : _b.Input(DiffusionGraphs.ControlLatent, InputRole.Other, DataType.F32, new Shape(k, _hp.LatentChannels, _latentHeight, _latentWidth));
        var scales = _b.Input(DiffusionGraphs.ControlScale, InputRole.Other, DataType.F32, new Shape(k));
        var modes = _controls.Any(c => c.Modes > 0) ? _b.Input(DiffusionGraphs.ControlMode, InputRole.Other, DataType.I32, new Shape(k)) : null;
        List<Value> doubleResiduals = [];
        List<Value> singleResiduals = [];
        var conditioning = new Dictionary<int, Value>();
        for (int c = 0; c < k; c++)
        {
            int index = _controls.Count == 1 ? 0 : c;
            var net = _controls[index];
            var scale = _b.Reshape(k == 1 ? scales : _b.Slice(scales, 0, c, 1), 1, 1);
            var input = k == 1 ? control : _b.Contiguous(_b.Slice(control, 0, c, 1));
            var mode = net.Modes == 0 ? null : k == 1 ? modes! : _b.Slice(modes!, 0, c, 1);
            var (doubles, singles) = ControlNet(net, c, latent, context, timestep, guidance, pooled, input, mode, scale, conditioning, index);
            doubleResiduals = Sum(doubleResiduals, doubles);
            singleResiduals = Sum(singleResiduals, singles);
        }

        return (doubleResiduals, singleResiduals);
    }

    /// <summary>Residuals of the conditions so far plus those of one more (lists of one ControlNet's blocks; diffusers sums up to the shorter).</summary>
    private List<Value> Sum(List<Value> total, List<Value> more)
        => total.Count == 0 ? more : more.Count == 0 ? total : [.. total.Zip(more, (a, b) => _b.Add(a, b))];

    /// <summary>The hint block's downscale: 2 per stride-2 convolution (every second of its blocks).</summary>
    private int HintDownscale(FluxControlNetHyperParameters net) => 1 << (HintBlocks(net) / 2);

    private int HintBlocks(FluxControlNetHyperParameters net)
    {
        int blocks = 0;
        while (_b.HasWeight($"{net.WeightPrefix}condition_embedding.blocks.{blocks}.weight"))
        {
            blocks++;
        }

        return blocks;
    }

    /// <summary>
    /// One FLUX ControlNet pass (diffusers' <c>FluxControlNetModel</c>) for control condition <paramref name="condition"/>: its own conditioning
    /// vector, image tokens of the latents plus the projection of the control latents (or of the packed hint block output of the control
    /// pixels, mapped from [0, 1] to diffusers' [−1, 1]), text tokens (after the control mode's embedding row for union ControlNets, at the text
    /// tokens' RoPE position) and blocks over the transformer's RoPE positions; returns the residual projections of the image stream after
    /// each dual- and single-stream block, times <paramref name="scale"/>.
    /// </summary>
    private (List<Value> Double, List<Value> Single) ControlNet(FluxControlNetHyperParameters net, int condition, Value latent, Value context, Value timestep,
        Value? guidance, Value? pooled, Value control, Value? mode, Value scale, Dictionary<int, Value> conditioning, int index)
    {
        string c = net.WeightPrefix;
        if (_b.HasWeight(c + "guidance_in.in_layer.weight") && guidance is null)
        {
            throw new NotSupportedException("The FLUX ControlNet is guidance-distilled (FLUX.1-dev), the transformer is not.");
        }

        var transformerInput = _modulationInput;
        var transformerPositions = _positions;
        int transformerTextRows = _textRows;
        var doubleResiduals = new List<Value>();
        var singleResiduals = new List<Value>();
        string tag = condition == 0 && index == 0 ? "controlnet_" : $"controlnet{index}_";
        using (_b.Group(condition == 0 ? "controlnet" : $"controlnet.{condition}"))
        {
            if (!conditioning.TryGetValue(index, out var modulation))
            {
                conditioning[index] = modulation = _b.Silu(ConditioningVector(c, timestep, guidance, pooled, tag));
            }

            _modulationInput = modulation;
            Value controlTokens;
            if (net.Hint)
            {
                // diffusers' ControlNetConditioningEmbedding on the [-1, 1] pixels: a SiLU after every convolution but the last.
                var embedding = _b.Silu(DiffusionBlocks.Conv(_b, _b.Scale(control, 2f, -1f), c + "condition_embedding.input_conv"));
                int blocks = HintBlocks(net);
                for (int i = 0; i < blocks; i++)
                {
                    embedding = _b.Silu(DiffusionBlocks.Conv(_b, embedding, $"{c}condition_embedding.blocks.{i}", stride: i % 2 == 1 ? 2 : 1));
                }

                embedding = DiffusionBlocks.Conv(_b, embedding, c + "condition_embedding.output_conv");
                if (embedding.Shape[1].Fixed != _hp.LatentChannels)
                {
                    throw new NotSupportedException($"The FLUX ControlNet's hint block gives {embedding.Shape[1].Fixed} channels; the transformer's tokens pack {_hp.LatentChannels}.");
                }

                controlTokens = Patchify(embedding);
            }
            else
            {
                controlTokens = Patchify(control);
            }

            var image = _b.Add(Linear(Patchify(latent), c + "img_in"), Linear(controlTokens, c + "control_in"));
            var text = Linear(_b.Reshape(context, _textRows, _hp.ContextDim), c + "txt_in");
            if (mode is not null)
            {
                // Union ControlNets: the mode's embedding row before the text tokens, at the first text token's position (txt_ids[:1]).
                text = _b.Concat(0, _b.Gather(_b.Weight(c + "mode_embedding.weight"), mode), text);
                _textRows = transformerTextRows + 1;
                _positions = _modePositions ??= Positions(_textRows, "rope_positions_mode");
            }

            for (int i = 0; i < net.DoubleLayers; i++)
            {
                (image, text) = DoubleBlock(image, text, i, $"{c}double.{i}.");
                doubleResiduals.Add(_b.Mul(Linear(image, $"{c}blocks.{i}"), scale));
            }

            var x = _b.Concat(0, text, image);
            for (int i = 0; i < net.SingleLayers; i++)
            {
                x = SingleBlock(x, i, $"{c}single.{i}.");
                singleResiduals.Add(_b.Mul(Linear(_b.Slice(x, 0, _textRows, _imageRows), $"{c}single_blocks.{i}"), scale));
            }
        }

        _modulationInput = transformerInput;
        _positions = transformerPositions;
        _textRows = transformerTextRows;
        return (doubleResiduals, singleResiduals);
    }

    /// <summary>
    /// The constant RoPE positions [text + image rows, 3] and the per-frequency divisors that turn the op's single geometric frequency
    /// series into FLUX's per-axis series θ^(−2j / axis dims). FLUX: text at the origin, image tokens at (0, row, column). Centred
    /// (Qwen-Image): image tokens at (0, row − ⌈rows / 2⌉, column − ⌈columns / 2⌉), text token j at m + j on all three axes with
    /// m = max(⌊rows / 2⌋, ⌊columns / 2⌋).
    /// </summary>
    private void DeclarePositions()
    {
        _positions = Positions(_textRows, "rope_positions");
        _frequencyFactors = AxialRope.FrequencyFactors(_b, "rope_frequency_factors", _hp.HeadDim, _hp.AxesDim, _hp.RopeTheta);
    }

    /// <summary>The RoPE positions constant [<paramref name="textRows"/> + image rows, axes] (<see cref="DeclarePositions"/>).</summary>
    private Value Positions(int textRows, string name)
    {
        int rows = textRows + _imageRows;
        int axes = _hp.AxesDim.Length;
        var positions = new int[rows * axes];
        int gridRows = (int)(_latentHeight / _hp.PatchSize);
        int columns = (int)(_latentWidth / _hp.PatchSize);
        int rowOffset = _hp.CenteredPositions ? gridRows - gridRows / 2 : 0;
        int columnOffset = _hp.CenteredPositions ? columns - columns / 2 : 0;
        if (_hp.CenteredPositions)
        {
            int start = Math.Max(gridRows / 2, columns / 2);
            for (int t = 0; t < textRows; t++)
            {
                positions[t * axes] = positions[t * axes + 1] = positions[t * axes + 2] = start + t;
            }
        }
        else if (_hp.TextPositionAxis >= 0)
        {
            for (int t = 0; t < textRows; t++)
            {
                positions[t * axes + _hp.TextPositionAxis] = t;
            }
        }

        for (int t = 0; t < _imageRows; t++)
        {
            int row = textRows + t;
            int reference = t / _outputRows;
            int cell = t % _outputRows;
            positions[row * axes] = reference == 0 ? 0 : _hp.ReferenceIndexBase + _hp.ReferenceIndexStep * (reference - 1);
            positions[row * axes + 1] = cell / columns - rowOffset;
            positions[row * axes + 2] = cell % columns - columnOffset;
        }

        return _b.Constant(name, DataType.I32, new Shape(rows, axes), MemoryMarshal.AsBytes(positions.AsSpan()).ToArray());
    }

    /// <summary>A dual-stream block: modulated pre-norm joint attention and modulated MLPs, each stream with its own weights.</summary>
    private (Value Image, Value Text) DoubleBlock(Value image, Value text, int index, string p)
    {
        int d = _hp.HiddenSize;
        var imageMod = Modulation(p + "img_mod", 6, 3 * _hp.SingleLayers + 6 * index);
        var zeroMod = _zeroModulationInput is null ? null : Linear(_zeroModulationInput, p + "img_mod");
        var textMod = Modulation(p + "txt_mod", 6, 3 * _hp.SingleLayers + 6 * _hp.DoubleLayers + 6 * index);
        var (iq, ik, iv) = Projections(ModulateImage(image, imageMod, zeroMod, 0, 1), p + "img_attn", _imageRows);
        var (tq, tk, tv) = Projections(Modulate(text, Chunk(textMod, 0, d), Chunk(textMod, 1, d)), p + "txt_attn", _textRows);
        var attended = Attend(_b.Concat(0, tq, iq), _b.Concat(0, tk, ik), _b.Concat(0, tv, iv), F16Safe(p + "img_attn.") && F16Safe(p + "txt_attn."));
        var textAttention = _b.Slice(attended, 0, 0, _textRows);
        var imageAttention = _b.Slice(attended, 0, _textRows, _imageRows);
        image = _b.Add(image, GateImage(Linear(imageAttention, p + "img_attn.proj"), imageMod, zeroMod, 2));
        image = _b.Add(image, GateImage(FeedForward(ModulateImage(image, imageMod, zeroMod, 3, 4), p + "img_mlp"), imageMod, zeroMod, 5));
        text = _b.Add(text, _b.Mul(Chunk(textMod, 2, d), Linear(textAttention, p + "txt_attn.proj")));
        text = _b.Add(text, _b.Mul(Chunk(textMod, 5, d), FeedForward(Modulate(text, Chunk(textMod, 3, d), Chunk(textMod, 4, d)), p + "txt_mlp")));
        return (image, text);
    }

    /// <summary>
    /// The image stream's modulation by chunks (<paramref name="shift"/>, <paramref name="scale"/>) of <paramref name="modulation"/>; with
    /// <paramref name="zeroModulation"/> the reference images' rows (after the output's) take the chunks of that one instead.
    /// </summary>
    private Value ModulateImage(Value image, Value modulation, Value? zeroModulation, int shift, int scale)
    {
        int d = _hp.HiddenSize;
        if (zeroModulation is null)
        {
            return Modulate(image, Chunk(modulation, shift, d), Chunk(modulation, scale, d));
        }

        var target = Modulate(_b.Slice(image, 0, 0, _outputRows), Chunk(modulation, shift, d), Chunk(modulation, scale, d));
        var references = Modulate(_b.Slice(image, 0, _outputRows, _imageRows - _outputRows), Chunk(zeroModulation, shift, d), Chunk(zeroModulation, scale, d));
        return _b.Concat(0, target, references);
    }

    /// <summary>The image stream's gate (chunk <paramref name="chunk"/> of the modulation, the zero-timestep one for the reference rows) times a block output.</summary>
    private Value GateImage(Value output, Value modulation, Value? zeroModulation, int chunk)
    {
        int d = _hp.HiddenSize;
        if (zeroModulation is null)
        {
            return _b.Mul(Chunk(modulation, chunk, d), output);
        }

        var target = _b.Mul(Chunk(modulation, chunk, d), _b.Slice(output, 0, 0, _outputRows));
        var references = _b.Mul(Chunk(zeroModulation, chunk, d), _b.Slice(output, 0, _outputRows, _imageRows - _outputRows));
        return _b.Concat(0, target, references);
    }

    /// <summary>A single-stream block: one projection to q, k, v and the MLP input, attention and MLP side by side, one output projection.</summary>
    private Value SingleBlock(Value x, int index, string p)
    {
        int d = _hp.HiddenSize;
        int rows = _textRows + _imageRows;
        var mod = Modulation(p + "mod", 3, 3 * index);
        var projected = Linear(Modulate(x, Chunk(mod, 0, d), Chunk(mod, 1, d)), p + "linear1");
        long mlpWidth = projected.Shape[1].Fixed - 3 * d;
        var q = _b.RmsNorm(Heads(_b.Contiguous(_b.Slice(projected, 1, 0, d)), rows), _b.Weight(p + "norm_q.weight"), NormEps);
        var k = _b.RmsNorm(Heads(_b.Contiguous(_b.Slice(projected, 1, d, d)), rows), _b.Weight(p + "norm_k.weight"), NormEps);
        var v = Heads(_b.Contiguous(_b.Slice(projected, 1, 2 * d, d)), rows);
        var mlp = _hp.SwiGlu ? SwiGlu(_b.Slice(projected, 1, 3 * d, mlpWidth)) : _b.Unary("GeluTanh", _b.Slice(projected, 1, 3 * d, mlpWidth));
        var joined = _b.Concat(1, Attend(q, k, v, F16Safe(p)), mlp);
        return _b.Add(x, _b.Mul(Chunk(mod, 2, d), Linear(joined, p + "linear2")));
    }

    /// <summary>
    /// Whether a block's attention may take f16 products: its RMS-normed queries and keys are bounded by the norm scales, and products of
    /// up to <see cref="F16ProductBound"/> keep the f16 rounding of the scores small. Qwen-Image's first block scales queries and keys by
    /// up to 63 and 48 (scores lose 2 % in f16): it runs the exact kernel.
    /// </summary>
    private bool F16Safe(string p)
    {
        var q = _weights(p + "norm_q.weight");
        var k = _weights(p + "norm_k.weight");
        if (q is null || k is null || !WeightConversions.IsFloat(q.Type) || !WeightConversions.IsFloat(k.Type))
        {
            return true;
        }

        float bound = WeightConversions.ReadFloats(q).Max(MathF.Abs) * WeightConversions.ReadFloats(k).Max(MathF.Abs);
        return bound <= F16ProductBound;
    }

    /// <summary>The RMS-normed query, key and value heads of one stream.</summary>
    private (Value Q, Value K, Value V) Projections(Value x, string p, int rows)
    {
        int d = _hp.HiddenSize;
        Value query;
        Value key;
        Value value;
        if (_b.HasWeight(p + ".qkv.weight"))
        {
            var qkv = Linear(x, p + ".qkv");
            query = _b.Contiguous(_b.Slice(qkv, 1, 0, d));
            key = _b.Contiguous(_b.Slice(qkv, 1, d, d));
            value = _b.Contiguous(_b.Slice(qkv, 1, 2 * d, d));
        }
        else
        {
            // Separate projections (Qwen-Image files: their quantization types may differ, so they are not joined).
            query = Linear(x, p + ".q");
            key = Linear(x, p + ".k");
            value = Linear(x, p + ".v");
        }

        var q = _b.RmsNorm(Heads(query, rows), _b.Weight(p + ".norm_q.weight"), NormEps);
        var k = _b.RmsNorm(Heads(key, rows), _b.Weight(p + ".norm_k.weight"), NormEps);
        var v = Heads(value, rows);
        return (q, k, v);
    }

    /// <summary>Bidirectional attention over the joint sequence with RoPE on queries and keys; returns rows [T, D].</summary>
    private Value Attend(Value q, Value k, Value v, bool f16Products)
    {
        int rows = _textRows + _imageRows;
        var rope = AxialRope.Attributes(_hp.HeadDim, _hp.AxesDim, _hp.RopeTheta);
        q = _b.Emit1("Rope", [q, _positions, _frequencyFactors], rope);
        k = _b.Emit1("Rope", [k, _positions, _frequencyFactors], rope);
        // f16 products with f32 accumulation (tensor-core flash attention): FLUX is trained and run in bf16, and the exact f32
        // kernel for 128-wide heads is the scalar one (96 % of a 1024×1024 step).
        var attended = _b.Emit1("Attention", _keyBias is null ? [q, k, v] : [q, k, v, _keyBias], Attributes.From(("scale", 1f / MathF.Sqrt(_hp.HeadDim)),
            ("causal", false), (StandardOps.F16ProductsAttribute, f16Products)));
        return _b.Reshape(attended, rows, _hp.HiddenSize);
    }

    /// <summary>The modulation rows of Chroma's approximator, or of FLUX's projections of the conditioning vector.</summary>
    private int ModulationRows => 3 * _hp.SingleLayers + 12 * _hp.DoubleLayers + 2;

    /// <summary>
    /// A modulation vector [1, chunks · D]: with the approximator its rows [first, first + chunks) (Chroma), else the projection
    /// <paramref name="module"/> of the SiLU'd conditioning vector (FLUX).
    /// </summary>
    private Value Modulation(string module, int chunks, int first)
    {
        if (_modulations is { } rows)
        {
            return _b.Reshape(_b.Contiguous(_b.Slice(rows, 0, first, chunks)), 1, (long)chunks * _hp.HiddenSize);
        }

        if (!_hp.SharedModulation || module.EndsWith("final.mod", StringComparison.Ordinal))
        {
            return Linear(_modulationInput, module);
        }

        // FLUX.2: one shared projection per stream kind, computed once.
        string shared = P + (module.EndsWith("img_mod", StringComparison.Ordinal) ? "mod_img" : module.EndsWith("txt_mod", StringComparison.Ordinal) ? "mod_txt" : "mod_single");
        if (!_sharedModulations.TryGetValue(shared, out var value))
        {
            _sharedModulations[shared] = value = Linear(_modulationInput, shared);
        }

        return value;
    }

    /// <summary>
    /// Chroma's modulation approximator: per modulation row the sinusoidal embeddings of the timestep (16 channels), of guidance 0
    /// (16) and of the row index · 1000 (32), through an input projection, residual RMS-normed SiLU MLPs and an output projection,
    /// giving [rows, D].
    /// </summary>
    private Value Approximator(Value timestep)
    {
        int rows = ModulationRows;
        int quarter = _hp.ApproximatorChannels / 4;
        var time = Sinusoids(timestep, "time_frequencies", quarter);
        var ones = new float[rows];
        Array.Fill(ones, 1f);
        var broadcast = _b.Constant("approximator_rows", DataType.F32, new Shape(rows, 1), MemoryMarshal.AsBytes(ones.AsSpan()).ToArray());
        var fixedPart = new float[rows * 3 * quarter];
        int half = quarter / 2;
        int indexHalf = quarter;
        for (int row = 0; row < rows; row++)
        {
            int o = row * 3 * quarter;
            // Guidance 0: cos 0 = 1, sin 0 = 0.
            fixedPart.AsSpan(o, half).Fill(1f);
            // The row index · 1000 in 2 · quarter channels, computed in f32 as diffusers' get_timestep_embedding does.
            for (int i = 0; i < indexHalf; i++)
            {
                float exponent = (float)(-Math.Log(10000)) * i / indexHalf;
                float argument = row * 1000f * (float)Math.Exp(exponent);
                fixedPart[o + quarter + i] = (float)Math.Cos(argument);
                fixedPart[o + quarter + indexHalf + i] = (float)Math.Sin(argument);
            }
        }

        var constant = _b.Constant("approximator_fixed", DataType.F32, new Shape(rows, 3 * quarter), MemoryMarshal.AsBytes(fixedPart.AsSpan()).ToArray());
        var x = Linear(_b.Concat(1, _b.Mul(broadcast, time), constant), P + "approximator.in_proj");
        for (int layer = 0; layer < _hp.ApproximatorLayers; layer++)
        {
            string p = $"{P}approximator.layers.{layer}";
            // torch.nn.RMSNorm without eps: the f32 machine epsilon.
            var normed = _b.RmsNorm(x, _b.Weight($"{P}approximator.norms.{layer}.weight"), 1.1920929e-07f);
            x = _b.Add(x, Mlp(normed, p));
        }

        return Linear(x, P + "approximator.out_proj");
    }

    private Value Heads(Value x, int rows) => _b.Reshape(x, rows, _hp.HeadCount, _hp.HeadDim);

    /// <summary>LayerNorm without affine parameters, then x · (1 + scale) + shift (per-feature vectors [1, D]).</summary>
    private Value Modulate(Value x, Value shift, Value scale)
    {
        var normed = _b.Emit1("LayerNorm", [x], Attributes.From(("eps", NormEps)));
        return _b.Add(_b.Mul(normed, _b.Scale(scale, 1f, 1f)), shift);
    }

    /// <summary>Chunk <paramref name="index"/> of width <paramref name="width"/> of a modulation vector [1, k·D].</summary>
    private Value Chunk(Value modulation, int index, int width) => _b.Slice(modulation, 1, (long)index * width, width);

    /// <summary>
    /// The GELU feed-forward. With <see cref="FluxHyperParameters.F32Activations"/> (Qwen-Image: its MLP inputs reach 10⁴ and more) the down
    /// projection keeps f32 activations in the integer-dot kernels of quantized weights.
    /// </summary>
    private Value FeedForward(Value x, string p)
    {
        var hidden = _hp.SwiGlu ? SwiGlu(Linear(x, p + ".up")) : _b.Unary("GeluTanh", Linear(x, p + ".up"));
        if (!_hp.F32Activations)
        {
            return Linear(hidden, p + ".down");
        }

        var y = _b.Emit1("MatMul", [hidden, _b.Weight(p + ".down.weight")], Attributes.From((StandardOps.F32ActivationsAttribute, true)));
        return _b.TryWeight(p + ".down.bias") is { } bias ? _b.Add(y, bias) : y;
    }

    /// <summary>SwiGLU of a fused projection [rows, 2M]: silu(first half) · second half → [rows, M].</summary>
    private Value SwiGlu(Value x)
    {
        long half = x.Shape[1].Fixed / 2;
        return _b.Mul(_b.Silu(_b.Slice(x, 1, 0, half)), _b.Slice(x, 1, half, half));
    }

    /// <summary>Two linear layers with a SiLU between (the timestep, guidance and pooled-text embedders).</summary>
    private Value Mlp(Value x, string p) => Linear(_b.Silu(Linear(x, p + ".in_layer")), p + ".out_layer");

    private Value Linear(Value x, string module) => _b.Linear(x, module + ".weight", _b.HasWeight(module + ".bias") ? module + ".bias" : null);

    /// <summary>
    /// The sinusoidal embedding of values [1] into <paramref name="channels"/> channels, cosines first, frequencies 10000^(−i / half)
    /// (diffusers' <c>Timesteps(channels, flip_sin_to_cos=True, downscale_freq_shift=0)</c>).
    /// </summary>
    private Value Sinusoids(Value values, string name, int channels)
    {
        int half = channels / 2;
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
    private Value Patchify(Value latent)
    {
        int p = _hp.PatchSize;
        int c = _hp.LatentChannels;
        long rows = _latentHeight / p;
        long columns = _latentWidth / p;
        var split = _b.Reshape(latent, c, rows, p, columns, p);
        var ordered = _b.Contiguous(_b.Permute(split, 1, 3, 0, 2, 4));
        return _b.Reshape(ordered, rows * columns, (long)c * p * p);
    }

    /// <summary>Patch rows [h/p · w/p, C·p·p] → latents [1, C, h, w] (the inverse of <see cref="Patchify"/>).</summary>
    private Value Unpatchify(Value patches)
    {
        int p = _hp.PatchSize;
        int c = _hp.LatentChannels;
        long rows = _latentHeight / p;
        long columns = _latentWidth / p;
        var split = _b.Reshape(patches, rows, columns, c, p, p);
        var ordered = _b.Contiguous(_b.Permute(split, 2, 0, 3, 1, 4));
        return _b.Reshape(ordered, 1, c, _latentHeight, _latentWidth);
    }
}
