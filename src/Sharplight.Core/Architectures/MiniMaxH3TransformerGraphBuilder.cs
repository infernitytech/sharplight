using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>
/// Builds the denoiser graph (<see cref="VideoDiffusionGraphs.Denoise"/>) of the MiniMax H3 audio-video transformer for one row layout
/// (<see cref="MiniMaxH3Sequence"/>): a single stack of blocks over one packed sequence of text rows, video rows (1×2×2 latent patches of
/// the generated video and of the conditioning latents) and audio rows (one per audio latent and stereo channel). Attention is full
/// self-attention without a mask; modality-specific are only the two input projections, the AdaLN parameters selected per row by
/// (timestep class, modality) and the two output heads. The text rows first pass a token refiner (plain pre-norm blocks, no rotary
/// embedding). Every block: RMS norm, modulation x · (1 + scale) + shift, attention with per-head RMS-normed queries and keys rotated by
/// the rows' (t, h, w) positions (three axes sharing one frequency series, <c>rotate_half</c> pairing, the remaining head channels pass
/// through), a gated residual, then the same around a SwiGLU feed-forward.
/// </summary>
/// <remarks>
/// <para>
/// Inputs: <see cref="VideoDiffusionGraphs.Latent"/> [C, T, h, w], <see cref="VideoDiffusionGraphs.AudioLatent"/> [audio rows, A],
/// <see cref="VideoDiffusionGraphs.Context"/> [text rows, text dim], <see cref="VideoDiffusionGraphs.Timestep"/> [4] = σ · 1000 of the
/// four timestep classes (generated video and text, generated audio, conditioning video, conditioning audio; the model reads
/// t = 1 − σ), <see cref="VideoDiffusionGraphs.Positions"/> f32 [rows, 3] and, when the layout has them,
/// <see cref="VideoDiffusionGraphs.ConditionRows"/> [rows, C · 4] and <see cref="VideoDiffusionGraphs.AudioConditionRows"/> [rows, A].
/// Outputs: <see cref="VideoDiffusionGraphs.Prediction"/> [C, T, h, w] and <see cref="VideoDiffusionGraphs.AudioPrediction"/>
/// [audio rows, A], both the flow velocity noise − data (the model's data-ward velocity negated), so the flow Euler step runs them.
/// </para>
/// <para>
/// Two checkpoint forms: with a time embedder (sinusoids, MLP, SiLU before every AdaLN projection) and the pruned form, whose AdaLN
/// projections read the linear interpolation of a table of the time-embedding curve (<c>adaln_t_table</c>, no activation).
/// </para>
/// <para>
/// Canonical weights (the original names under <c>transformer.</c>): <c>video_patch_proj</c> [D, C · 4], <c>audio_patch_proj</c> [D, A],
/// <c>condition_proj</c> [D, text dim] (each with a bias); <c>time_embedder.proj_in|proj_out</c> or <c>adaln_t_table</c> [T, grid]
/// (transposed by the importer); per block <c>blocks.{i}.</c> and refiner block <c>token_refiner.blocks.{i}.</c>
/// <c>norm1|norm2.weight</c>, <c>attn.qkv_proj.weight</c> [3 · heads · head dim, D] (all queries, then keys, then values),
/// <c>attn.q_norm|k_norm.weight</c> [head dim], <c>attn.out_proj.weight</c>, <c>mlp.fc1.weight</c> [2 · F, D] (gate half, then value
/// half), <c>mlp.fc2.weight</c>, and for blocks <c>adaln_proj.linear</c> [3 · 6 · D, T] (per modality video / text / audio: shift, scale
/// and gate of the attention, then of the feed-forward); <c>token_refiner.final_norm.weight</c>, <c>final_layer.norm.weight</c>,
/// <c>final_layer.adaln_proj.linear</c> [2 · D, T] (shift, scale), <c>final_layer.video_out</c> [C · 4, D], <c>final_layer.audio_out</c> [A, D].
/// </para>
/// </remarks>
internal sealed class MiniMaxH3TransformerGraphBuilder
{
    /// <summary>Timestep class of the generated video rows and the text rows.</summary>
    public const int VideoClass = 0;

    /// <summary>Timestep class of the generated audio rows.</summary>
    public const int AudioClass = 1;

    /// <summary>Timestep class of the conditioning video rows.</summary>
    public const int ConditionVideoClass = 2;

    /// <summary>Timestep class of the conditioning audio rows.</summary>
    public const int ConditionAudioClass = 3;

    /// <summary>Timestep classes (the length of the <see cref="VideoDiffusionGraphs.Timestep"/> input).</summary>
    public const int TimestepClasses = 4;

    private const int Modalities = 3;
    private const int VideoTag = 0;
    private const int TextTag = 1;
    private const int AudioTag = 2;
    private const float F16ProductBound = 50f;

    private readonly GraphBuilder _b;
    private readonly Func<string, WeightInfo?> _weights;
    private readonly string _prefix;
    private readonly MiniMaxH3HyperParameters _hp;
    private readonly MiniMaxH3Sequence _sequence;
    private readonly List<(int Start, int Length, int Row)> _segments = [];
    private Value _cos = null!;
    private Value _sin = null!;

    private MiniMaxH3TransformerGraphBuilder(Func<string, WeightInfo?> weights, MiniMaxH3HyperParameters hp, MiniMaxH3Sequence sequence, string prefix, string name)
    {
        if (sequence.LatentHeight % hp.PatchSize != 0 || sequence.LatentWidth % hp.PatchSize != 0)
        {
            throw new ArgumentException($"MiniMax H3: the latent size {sequence.LatentWidth}x{sequence.LatentHeight} must be a multiple of the patch size {hp.PatchSize}.");
        }

        if (sequence.Frames <= 0 || sequence.TextRows <= 0 || sequence.AudioRows <= 0 || sequence.VisionRows < 0 || sequence.VisionRows > sequence.TextRows
            || sequence.ConditionRows < 0 || sequence.AudioConditionRows < 0)
        {
            throw new ArgumentException($"MiniMax H3: not a valid row layout: {sequence}.");
        }

        _b = DenoiserGraphs.Builder(name, weights);
        _weights = weights;
        _prefix = prefix;
        _hp = hp;
        _sequence = sequence;
        AddSegment(0, sequence.TextRows - sequence.VisionRows, VideoClass * Modalities + TextTag);
        AddSegment(sequence.TextRows - sequence.VisionRows, sequence.VisionRows, VideoClass * Modalities + VideoTag);
        AddSegment(sequence.VideoStart, sequence.VideoRows, VideoClass * Modalities + VideoTag);
        AddSegment(sequence.ConditionStart, sequence.ConditionRows, ConditionVideoClass * Modalities + VideoTag);
        AddSegment(sequence.AudioStart, sequence.AudioRows, AudioClass * Modalities + AudioTag);
        AddSegment(sequence.AudioConditionStart, sequence.AudioConditionRows, ConditionAudioClass * Modalities + AudioTag);
    }

    /// <summary>Builds the graph.</summary>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="hp">The transformer hyper-parameters.</param>
    /// <param name="sequence">The row layout.</param>
    /// <param name="prefix">Canonical weight prefix.</param>
    /// <param name="name">Graph name.</param>
    public static ComputeGraph Build(Func<string, WeightInfo?> weights, MiniMaxH3HyperParameters hp, MiniMaxH3Sequence sequence,
        string prefix = "transformer.", string name = VideoDiffusionGraphs.Denoise)
        => new MiniMaxH3TransformerGraphBuilder(weights, hp, sequence, prefix, name).Build();

    private ComputeGraph Build()
    {
        var s = _sequence;
        var latent = _b.Input(VideoDiffusionGraphs.Latent, InputRole.Other, DataType.F32, new Shape(_hp.LatentChannels, s.Frames, s.LatentHeight, s.LatentWidth));
        var audio = _b.Input(VideoDiffusionGraphs.AudioLatent, InputRole.Other, DataType.F32, new Shape(s.AudioRows, _hp.AudioChannels));
        var context = _b.Input(VideoDiffusionGraphs.Context, InputRole.Other, DataType.F32, new Shape(s.TextRows, _hp.TextDim));
        var timestep = _b.Input(VideoDiffusionGraphs.Timestep, InputRole.Other, DataType.F32, new Shape(TimestepClasses));
        var positions = _b.Input(VideoDiffusionGraphs.Positions, InputRole.Other, DataType.F32, new Shape(s.Rows, 3));
        var condition = s.ConditionRows > 0
            ? _b.Input(VideoDiffusionGraphs.ConditionRows, InputRole.Other, DataType.F32, new Shape(s.ConditionRows, _hp.PatchDim))
            : null;
        var audioCondition = s.AudioConditionRows > 0
            ? _b.Input(VideoDiffusionGraphs.AudioConditionRows, InputRole.Other, DataType.F32, new Shape(s.AudioConditionRows, _hp.AudioChannels))
            : null;

        Value timeEmbedding;
        using (_b.Group("conditioning"))
        {
            timeEmbedding = TimeEmbedding(timestep);
            DeclareRotation(positions);
        }

        Value text;
        using (_b.Group("token_refiner"))
        {
            text = Linear(context, _prefix + "condition_proj");
            for (int i = 0; i < _hp.RefinerLayers; i++)
            {
                using var _ = _b.Group($"blocks.{i}");
                string p = $"{_prefix}token_refiner.blocks.{i}.";
                text = _b.Add(text, Attention(_b.RmsNorm(text, _b.Weight(p + "norm1.weight"), _hp.NormEps), s.TextRows, p + "attn.", rotate: false));
                text = _b.Add(text, FeedForward(_b.RmsNorm(text, _b.Weight(p + "norm2.weight"), _hp.NormEps), p + "mlp."));
            }

            text = _b.RmsNorm(text, _b.Weight(_prefix + "token_refiner.final_norm.weight"), _hp.FinalNormEps);
        }

        Value x;
        using (_b.Group("input"))
        {
            var parts = new List<Value> { text, Linear(Patchify(latent), _prefix + "video_patch_proj") };
            if (condition is not null)
            {
                parts.Add(Linear(condition, _prefix + "video_patch_proj"));
            }

            parts.Add(Linear(audio, _prefix + "audio_patch_proj"));
            if (audioCondition is not null)
            {
                parts.Add(Linear(audioCondition, _prefix + "audio_patch_proj"));
            }

            x = _b.Concat(0, [.. parts]);
        }

        int d = _hp.HiddenSize;
        for (int i = 0; i < _hp.Layers; i++)
        {
            using var _ = _b.Group($"blocks.{i}");
            string p = $"{_prefix}blocks.{i}.";
            // [classes, modalities · 6 · D] → one row of the six chunks per (class, modality).
            var table = _b.Reshape(Linear(Activated(timeEmbedding), p + "adaln_proj.linear"), TimestepClasses * Modalities, 6L * d);
            var h = Modulate(_b.RmsNorm(x, _b.Weight(p + "norm1.weight"), _hp.NormEps), table, shiftChunk: 0, scaleChunk: 1);
            x = _b.Add(x, Gate(Attention(h, s.Rows, p + "attn.", rotate: true), table, 2));
            h = Modulate(_b.RmsNorm(x, _b.Weight(p + "norm2.weight"), _hp.NormEps), table, shiftChunk: 3, scaleChunk: 4);
            x = _b.Add(x, Gate(FeedForward(h, p + "mlp."), table, 5));
        }

        using (_b.Group("output"))
        {
            string p = _prefix + "final_layer.";
            var table = Linear(Activated(timeEmbedding), p + "adaln_proj.linear");
            var video = Linear(FinalRows(x, table, s.VideoStart, s.VideoRows, VideoClass), p + "video_out");
            var audioRows = Linear(FinalRows(x, table, s.AudioStart, s.AudioRows, AudioClass), p + "audio_out");
            _b.Output(VideoDiffusionGraphs.Prediction, _b.Scale(Unpatchify(video), -1f));
            _b.Output(VideoDiffusionGraphs.AudioPrediction, _b.Scale(audioRows, -1f));
        }

        return _b.Build();
    }

    private void AddSegment(int start, int length, int row)
    {
        if (length == 0)
        {
            return;
        }

        if (_segments.Count > 0 && _segments[^1].Row == row && _segments[^1].Start + _segments[^1].Length == start)
        {
            _segments[^1] = (_segments[^1].Start, _segments[^1].Length + length, row);
            return;
        }

        _segments.Add((start, length, row));
    }

    /// <summary>
    /// The time embedding [classes, T] of t = 1 − σ: sinusoids (cosines first) through the time embedder, or the linear interpolation of
    /// the curve table at t · (grid − 1) — the hat weights max(0, 1 − |t · (grid − 1) − j|) of the grid points times the table.
    /// </summary>
    private Value TimeEmbedding(Value timestep)
    {
        var sigma = _b.Reshape(timestep, TimestepClasses, 1);
        if (_hp.CurveGrid > 0)
        {
            int grid = _hp.CurveGrid;
            var points = new float[grid];
            for (int j = 0; j < grid; j++)
            {
                points[j] = j;
            }

            var position = _b.Scale(sigma, -(grid - 1) / 1000f, grid - 1);
            var distance = _b.Unary("Abs", _b.Sub(position, _b.Constant("curve_grid", new Shape(1, grid), points)));
            return _b.MatMul(_b.Unary("Relu", _b.Scale(distance, -1f, 1f)), _b.Weight(_prefix + "adaln_t_table"));
        }

        int half = _hp.FrequencyDim / 2;
        var frequencies = new float[half];
        for (int i = 0; i < half; i++)
        {
            frequencies[i] = (float)Math.Exp(-Math.Log(10000) * i / half);
        }

        var arguments = _b.Mul(_b.Scale(sigma, -1f / 1000f, 1f), _b.Constant("time_frequencies", new Shape(1, half), frequencies));
        var sinusoids = _b.Concat(1, _b.Unary("Cos", arguments), _b.Unary("Sin", arguments));
        return Linear(_b.Silu(Linear(sinusoids, _prefix + "time_embedder.proj_in")), _prefix + "time_embedder.proj_out");
    }

    /// <summary>The input of an AdaLN projection: SiLU of the time embedding, or the curve coordinates as they are.</summary>
    private Value Activated(Value timeEmbedding) => _hp.CurveGrid > 0 ? timeEmbedding : _b.Silu(timeEmbedding);

    /// <summary>
    /// The rotation tables [rows, 1, 6 · F] of the positions: the angles position · frequency of the axes t, h, w one after the other,
    /// twice (the two halves of each <c>rotate_half</c> pair); the sine table carries the sign of the first half.
    /// </summary>
    private void DeclareRotation(Value positions)
    {
        int f = _hp.RopeFrequencies;
        if (6 * f > _hp.HeadDim)
        {
            throw new InvalidDataException($"MiniMax H3: {f} rotary frequencies per axis rotate {6 * f} channels, more than the head width {_hp.HeadDim}.");
        }

        var frequencies = new float[f];
        for (int i = 0; i < f; i++)
        {
            frequencies[i] = (float)(1.0 / Math.Pow(_hp.RopeTheta, (double)i / f));
        }

        long rows = _sequence.Rows;
        var angles = _b.Reshape(_b.Mul(_b.Reshape(positions, rows, 3, 1), _b.Constant("rope_frequencies", new Shape(1, 1, f), frequencies)), rows, 3L * f);
        var cos = _b.Unary("Cos", angles);
        var sin = _b.Unary("Sin", angles);
        _cos = _b.Reshape(_b.Concat(1, cos, cos), rows, 1, 6L * f);
        _sin = _b.Reshape(_b.Concat(1, _b.Scale(sin, -1f), sin), rows, 1, 6L * f);
    }

    /// <summary>Rotates the first 6 · F channels of every head [rows, heads, head dim]: x · cos + swapped halves · signed sin.</summary>
    private Value Rotate(Value heads)
    {
        int rotated = 6 * _hp.RopeFrequencies;
        int half = rotated / 2;
        var swapped = _b.Concat(2, _b.Slice(heads, 2, half, half), _b.Slice(heads, 2, 0, half));
        var turned = _b.Add(_b.Mul(_b.Slice(heads, 2, 0, rotated), _cos), _b.Mul(swapped, _sin));
        return rotated == _hp.HeadDim ? turned : _b.Concat(2, turned, _b.Slice(heads, 2, rotated, _hp.HeadDim - rotated));
    }

    /// <summary>Self-attention over <paramref name="rows"/> rows [rows, D] → [rows, D].</summary>
    private Value Attention(Value x, int rows, string p, bool rotate)
    {
        int inner = _hp.InnerDim;
        var qkv = Linear(x, p + "qkv_proj");
        var q = _b.RmsNorm(Heads(_b.Slice(qkv, 1, 0, inner), rows), _b.Weight(p + "q_norm.weight"), _hp.QkNormEps);
        var k = _b.RmsNorm(Heads(_b.Slice(qkv, 1, inner, inner), rows), _b.Weight(p + "k_norm.weight"), _hp.QkNormEps);
        var v = Heads(_b.Slice(qkv, 1, 2L * inner, inner), rows);
        if (rotate)
        {
            q = Rotate(q);
            k = Rotate(k);
        }

        var attended = _b.Emit1("Attention", [q, k, v],
            Attributes.From(("scale", 1f / MathF.Sqrt(_hp.HeadDim)), ("causal", false), (StandardOps.F16ProductsAttribute, F16Safe(p))));
        return Linear(_b.Reshape(attended, rows, inner), p + "out_proj");
    }

    private Value Heads(Value x, int rows) => _b.Reshape(_b.Contiguous(x), rows, _hp.HeadCount, _hp.HeadDim);

    /// <summary>Whether the RMS norm scales of the queries and keys bound the scores well enough for f16 products (see FLUX's builder).</summary>
    private bool F16Safe(string p)
    {
        var q = _weights(p + "q_norm.weight");
        var k = _weights(p + "k_norm.weight");
        if (q is null || k is null || !WeightValues.IsFloat(q.Type) || !WeightValues.IsFloat(k.Type))
        {
            return true;
        }

        return WeightValues.ReadFloats(q).Max(MathF.Abs) * WeightValues.ReadFloats(k).Max(MathF.Abs) <= F16ProductBound;
    }

    /// <summary>The SwiGLU feed-forward fc2(silu(gate) · value) over the fused [gate; value] projection.</summary>
    private Value FeedForward(Value x, string p)
    {
        var fused = Linear(x, p + "fc1");
        var hidden = _b.Mul(_b.Silu(_b.Slice(fused, 1, 0, _hp.FfnDim)), _b.Slice(fused, 1, _hp.FfnDim, _hp.FfnDim));
        return _b.Emit1("MatMul", [hidden, _b.Weight(p + "fc2.weight")], Attributes.From((StandardOps.F32ActivationsAttribute, true)));
    }

    /// <summary>Chunk <paramref name="chunk"/> [1, D] of row <paramref name="row"/> of a modulation table [rows, chunks · D].</summary>
    private Value Chunk(Value table, int row, int chunk) => _b.Slice(_b.Slice(table, 0, row, 1), 1, (long)chunk * _hp.HiddenSize, _hp.HiddenSize);

    /// <summary>x · (1 + scale) + shift with the parameters of every row's (timestep class, modality).</summary>
    private Value Modulate(Value x, Value table, int shiftChunk, int scaleChunk)
        => PerSegment(x, (rows, row) => _b.Add(_b.Mul(rows, _b.Scale(Chunk(table, row, scaleChunk), 1f, 1f)), Chunk(table, row, shiftChunk)));

    /// <summary>x · gate with the gate of every row's (timestep class, modality).</summary>
    private Value Gate(Value x, Value table, int chunk) => PerSegment(x, (rows, row) => _b.Mul(rows, Chunk(table, row, chunk)));

    private Value PerSegment(Value x, Func<Value, int, Value> apply)
    {
        if (_segments.Count == 1)
        {
            return apply(x, _segments[0].Row);
        }

        var parts = new Value[_segments.Count];
        for (int i = 0; i < parts.Length; i++)
        {
            parts[i] = apply(_b.Slice(x, 0, _segments[i].Start, _segments[i].Length), _segments[i].Row);
        }

        return _b.Concat(0, parts);
    }

    /// <summary>The final norm of the rows of one generated stream, modulated by its timestep class (shift, then scale).</summary>
    private Value FinalRows(Value x, Value table, int start, int length, int timestepClass)
    {
        var normed = _b.RmsNorm(_b.Slice(x, 0, start, length), _b.Weight(_prefix + "final_layer.norm.weight"), _hp.FinalNormEps);
        return _b.Add(_b.Mul(normed, _b.Scale(Chunk(table, timestepClass, 1), 1f, 1f)), Chunk(table, timestepClass, 0));
    }

    private Value Linear(Value x, string module) => _b.Linear(x, module + ".weight", _b.HasWeight(module + ".bias") ? module + ".bias" : null);

    /// <summary>Latents [C, T, h, w] → patch rows [T · h/2 · w/2, C · 4] in (frame, row, column) order, features (channel, row in patch, column in patch).</summary>
    private Value Patchify(Value latent)
    {
        int p = _hp.PatchSize;
        int c = _hp.LatentChannels;
        long rows = _sequence.LatentHeight / p;
        long columns = _sequence.LatentWidth / p;
        var split = _b.Reshape(latent, c, _sequence.Frames, rows, p, columns, p);
        var ordered = _b.Contiguous(_b.Permute(split, 1, 2, 4, 0, 3, 5));
        return _b.Reshape(ordered, _sequence.VideoRows, (long)c * p * p);
    }

    /// <summary>Patch rows → latents [C, T, h, w] (the inverse of <see cref="Patchify"/>).</summary>
    private Value Unpatchify(Value patches)
    {
        int p = _hp.PatchSize;
        int c = _hp.LatentChannels;
        long rows = _sequence.LatentHeight / p;
        long columns = _sequence.LatentWidth / p;
        var split = _b.Reshape(patches, _sequence.Frames, rows, columns, c, p, p);
        var ordered = _b.Contiguous(_b.Permute(split, 3, 0, 1, 4, 2, 5));
        return _b.Reshape(ordered, c, _sequence.Frames, _sequence.LatentHeight, _sequence.LatentWidth);
    }
}
