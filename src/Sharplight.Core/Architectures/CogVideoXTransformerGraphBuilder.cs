using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>
/// Builds the denoiser graph (<see cref="VideoDiffusionGraphs.Denoise"/>) of a CogVideoX transformer for one latent size: the projected
/// T5 tokens and the 2×2-patch video tokens form one sequence under full self-attention (an "expert" adaptive LayerNorm modulates the
/// text and the video tokens with separate shift / scale / gate from the timestep embedding), with per-head LayerNorm on queries and keys,
/// a GELU-tanh feed-forward, and either sinusoidal 3-D positions added to the video tokens (CogVideoX-2B) or a 3-D RoPE on the video
/// tokens' queries and keys (5B); the output is an adaptive LayerNorm and the unpatchifying projection (the v-prediction).
/// CogVideoX-5b-I2V adds a learned position table over the joint sequence (at its sample size and frame count; the sinusoidal table at
/// other frame counts, as diffusers); CogVideoX 1.5 takes patches of 2 latent frames × 2 × 2 through a Linear (frames padded by the
/// caller to whole patches), positions its RoPE on the integer grid without a crop and (I2V) adds the offset embedding of ofs = 2 to the
/// time embedding.
/// </summary>
/// <remarks>
/// Canonical weights (diffusers' <c>CogVideoXTransformer3DModel</c> names under <c>transformer.</c>): <c>patch_embed.proj</c> (2-D
/// convolution, or a Linear over (C, pt, p, p) with temporal patches), <c>patch_embed.text_proj</c>, <c>patch_embed.pos_embedding</c> (learned
/// positions), <c>time_embedding.linear_1|linear_2</c>, <c>ofs_embedding.linear_1|linear_2</c>; per block <c>transformer_blocks.{i}.</c>
/// <c>norm1|norm2.linear</c> [6D] and <c>.norm</c> (LayerNorm), <c>attn1.to_q|to_k|to_v|to_out.0</c>, <c>attn1.norm_q|norm_k</c> (LayerNorm
/// over the head), <c>ff.net.0.proj</c>, <c>ff.net.2</c>; <c>norm_final</c>, <c>norm_out.linear|norm</c>, <c>proj_out</c>.
/// </remarks>
internal sealed class CogVideoXTransformerGraphBuilder
{
    private const string P = "transformer.";
    private const float HeadNormEps = 1e-6f;

    private readonly GraphBuilder _b;
    private readonly CogVideoXHyperParameters _hp;
    private readonly long _frames;
    private readonly long _tokenFrames;
    private readonly long _rows;
    private readonly long _columns;
    private readonly int _textRows;
    private readonly int _tokens;
    private Value? _cos;
    private Value? _sin;

    private CogVideoXTransformerGraphBuilder(Func<string, WeightInfo?> weights, CogVideoXHyperParameters hp, long frames, long latentHeight, long latentWidth, int textRows)
    {
        _b = DenoiserGraphs.Builder(VideoDiffusionGraphs.Denoise, weights);
        _hp = hp;
        _frames = frames;
        _tokenFrames = frames / hp.TemporalPatchSize;
        _rows = latentHeight / hp.PatchSize;
        _columns = latentWidth / hp.PatchSize;
        _textRows = textRows;
        _tokens = (int)(_tokenFrames * _rows * _columns);
    }

    /// <summary>Builds the graph.</summary>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="hp">The transformer hyper-parameters.</param>
    /// <param name="latentFrames">Latent frames of the denoiser (a multiple of the temporal patch size).</param>
    /// <param name="latentHeight">Latent height (a multiple of the patch size).</param>
    /// <param name="latentWidth">Latent width (a multiple of the patch size).</param>
    /// <param name="textRows">Tokens of the text conditioning.</param>
    public static ComputeGraph Build(Func<string, WeightInfo?> weights, CogVideoXHyperParameters hp, long latentFrames, long latentHeight, long latentWidth, int textRows)
        => new CogVideoXTransformerGraphBuilder(weights, hp, latentFrames, latentHeight, latentWidth, textRows).Build();

    private ComputeGraph Build()
    {
        int d = _hp.HiddenSize;
        int c = _hp.LatentChannels;
        int outChannels = _hp.OutChannels;
        int p = _hp.PatchSize;
        long latentHeight = _rows * p;
        long latentWidth = _columns * p;
        var latent = _b.Input(VideoDiffusionGraphs.Latent, InputRole.Other, DataType.F32, new Shape(c, _frames, latentHeight, latentWidth));
        var timestep = _b.Input(VideoDiffusionGraphs.Timestep, InputRole.Other, DataType.F32, new Shape(1));
        var context = _b.Input(VideoDiffusionGraphs.Context, InputRole.Other, DataType.F32, new Shape(_textRows, _hp.TextDim));

        Value embedded;
        Value text;
        Value video;
        using (_b.Group("conditioning"))
        {
            embedded = Linear(_b.Silu(Linear(Sinusoids(timestep, d, "time_frequencies"), P + "time_embedding.linear_1")), P + "time_embedding.linear_2");
            if (_hp.OffsetDim > 0)
            {
                // The pipelines' fixed ofs of 2 (CogVideoX1.5-5B-I2V).
                var ofs = _b.Constant("ofs", DataType.F32, new Shape(1), BitConverter.GetBytes(2f));
                var offset = Linear(_b.Silu(Linear(Sinusoids(ofs, _hp.OffsetDim, "ofs_frequencies"), P + "ofs_embedding.linear_1")), P + "ofs_embedding.linear_2");
                embedded = _b.Add(embedded, offset);
            }

            text = Linear(context, P + "patch_embed.text_proj");
        }

        using (_b.Group("input"))
        {
            if (_hp.TemporalPatchSize == 1)
            {
                // Each frame through the 2×2 stride-2 convolution, tokens ordered (frame, row, column).
                var frames = _b.Contiguous(_b.Permute(latent, 1, 0, 2, 3));
                var attributes = Attributes.From(("strides", new[] { (long)p, p }), ("pads", new[] { 0L, 0L, 0L, 0L }));
                var bias = _b.TryWeight(P + "patch_embed.proj.bias");
                var weight = _b.Weight(P + "patch_embed.proj.weight");
                var patches = _b.Emit1("Conv", bias is null ? [frames, weight] : [frames, weight, bias], attributes);
                video = _b.Reshape(_b.Contiguous(_b.Permute(_b.Reshape(patches, _frames, d, _rows * _columns), 0, 2, 1)), _tokens, d);
            }
            else
            {
                video = Linear(TemporalPatches(latent, c), P + "patch_embed.proj");
            }

            if (_hp.Rotary)
            {
                DeclareRope();
            }

            if (_hp.LearnedPositions && LearnedTableApplies())
            {
                var table = _b.Reshape(_b.Weight(P + "patch_embed.pos_embedding"), _hp.MaxTextLength + _tokens, d);
                text = _b.Add(text, _b.Slice(table, 0, 0, _textRows));
                video = _b.Add(video, _b.Slice(table, 0, _hp.MaxTextLength, _tokens));
            }
            else if (!_hp.Rotary || _hp.LearnedPositions)
            {
                video = _b.Add(video, SinusoidalPositions());
            }
        }

        var modulationInput = _b.Silu(embedded);
        for (int i = 0; i < _hp.LayerCount; i++)
        {
            using var _ = _b.Group($"blocks.{i}");
            (video, text) = Block(video, text, modulationInput, $"{P}transformer_blocks.{i}.");
        }

        using (_b.Group("output"))
        {
            var normed = LayerNorm(video, P + "norm_final");
            var modulation = Linear(modulationInput, P + "norm_out.linear");
            var shift = _b.Slice(modulation, 1, 0, d);
            var scale = _b.Slice(modulation, 1, d, d);
            var modulated = _b.Add(_b.Mul(LayerNorm(normed, P + "norm_out.norm"), _b.Scale(scale, 1f, 1f)), shift);
            var projected = Linear(modulated, P + "proj_out");
            Value ordered;
            if (_hp.TemporalPatchSize == 1)
            {
                // [T, h/p, w/p, C, p, p] → [C, T, h/p, p, w/p, p].
                var split = _b.Reshape(projected, _frames, _rows, _columns, outChannels, p, p);
                ordered = _b.Contiguous(_b.Permute(split, 3, 0, 1, 4, 2, 5));
            }
            else
            {
                // [T/pt · h/p, w/p, C · pt · p, p] → [T/pt, h/p, C, pt, p, w] → [C, T/pt, pt, h/p, p, w].
                int pt = _hp.TemporalPatchSize;
                var columns = _b.Contiguous(_b.Permute(_b.Reshape(projected, _tokenFrames * _rows, _columns, (long)outChannels * pt * p, p), 0, 2, 1, 3));
                var split = _b.Reshape(columns, _tokenFrames, _rows, outChannels, pt, p, latentWidth);
                ordered = _b.Contiguous(_b.Permute(split, 2, 0, 3, 1, 4, 5));
            }

            _b.Output(VideoDiffusionGraphs.Prediction, _b.Reshape(ordered, outChannels, _frames, latentHeight, latentWidth));
        }

        return _b.Build();
    }

    private (Value Video, Value Text) Block(Value video, Value text, Value modulationInput, string p)
    {
        int d = _hp.HiddenSize;
        var first = Linear(modulationInput, p + "norm1.linear");
        Value Part(Value mod, int index) => _b.Slice(mod, 1, (long)index * d, d);
        var normedVideo = _b.Add(_b.Mul(LayerNorm(video, p + "norm1.norm"), _b.Scale(Part(first, 1), 1f, 1f)), Part(first, 0));
        var normedText = _b.Add(_b.Mul(LayerNorm(text, p + "norm1.norm"), _b.Scale(Part(first, 4), 1f, 1f)), Part(first, 3));
        var attended = Attention(_b.Concat(0, normedText, normedVideo), p + "attn1");
        video = _b.Add(video, _b.Mul(_b.Slice(attended, 0, _textRows, _tokens), Part(first, 2)));
        text = _b.Add(text, _b.Mul(_b.Slice(attended, 0, 0, _textRows), Part(first, 5)));

        var second = Linear(modulationInput, p + "norm2.linear");
        normedVideo = _b.Add(_b.Mul(LayerNorm(video, p + "norm2.norm"), _b.Scale(Part(second, 1), 1f, 1f)), Part(second, 0));
        normedText = _b.Add(_b.Mul(LayerNorm(text, p + "norm2.norm"), _b.Scale(Part(second, 4), 1f, 1f)), Part(second, 3));
        var hidden = _b.Concat(0, normedText, normedVideo);
        var feedForward = Linear(_b.Unary("GeluTanh", Linear(hidden, p + "ff.net.0.proj")), p + "ff.net.2");
        video = _b.Add(video, _b.Mul(_b.Slice(feedForward, 0, _textRows, _tokens), Part(second, 2)));
        text = _b.Add(text, _b.Mul(_b.Slice(feedForward, 0, 0, _textRows), Part(second, 5)));
        return (video, text);
    }

    /// <summary>
    /// diffusers' temporal patch gathering of a latent [C, T, h, w] into token rows [T/pt · h/p · w/p, C · pt · p · p] (tokens ordered
    /// (frame patch, row, column), features (channel, frame, patch row, patch column)), in two rank-6 / rank-4 transposes.
    /// </summary>
    private Value TemporalPatches(Value latent, int channels)
    {
        int pt = _hp.TemporalPatchSize;
        int p = _hp.PatchSize;
        long width = _columns * p;
        // [C, T/pt, pt, h/p, p, w] → [T/pt, h/p, C, pt, p, w].
        var split = _b.Reshape(latent, channels, _tokenFrames, pt, _rows, p, width);
        var rows = _b.Contiguous(_b.Permute(split, 1, 3, 0, 2, 4, 5));
        // [T/pt · h/p, C · pt · p, w/p, p] → [T/pt · h/p, w/p, C · pt · p, p].
        var columns = _b.Reshape(rows, _tokenFrames * _rows, (long)channels * pt * p, _columns, p);
        return _b.Reshape(_b.Contiguous(_b.Permute(columns, 0, 2, 1, 3)), _tokens, (long)channels * pt * p * p);
    }

    /// <summary>
    /// Whether the learned table applies: at the sample frame count (other counts take the sinusoidal table, as diffusers recomputes it);
    /// other sizes fail, as diffusers refuses them.
    /// </summary>
    private bool LearnedTableApplies()
    {
        if (_rows * _hp.PatchSize != _hp.SampleHeight || _columns * _hp.PatchSize != _hp.SampleWidth)
        {
            throw new ArgumentException($"This CogVideoX transformer has learned positions for {_hp.SampleWidth * 8}x{_hp.SampleHeight * 8} videos only.");
        }

        if (_textRows != _hp.MaxTextLength)
        {
            throw new ArgumentException($"This CogVideoX transformer's learned positions take {_hp.MaxTextLength} text rows, not {_textRows}.");
        }

        return _tokenFrames == (_hp.SampleFrames - 1) / _hp.TemporalCompression + 1;
    }

    /// <summary>Full self-attention over [text; video] rows with per-head LayerNorm on q / k and the RoPE on the video rows (5B).</summary>
    private Value Attention(Value x, string p)
    {
        long rows = _textRows + _tokens;
        var q = HeadNorm(Heads(Linear(x, p + ".to_q"), rows), p + ".norm_q");
        var k = HeadNorm(Heads(Linear(x, p + ".to_k"), rows), p + ".norm_k");
        var v = Heads(Linear(x, p + ".to_v"), rows);
        if (_hp.Rotary)
        {
            q = RotateVideoRows(q);
            k = RotateVideoRows(k);
        }

        var attended = _b.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(_hp.HeadDim)), ("causal", false),
            (StandardOps.F16ProductsAttribute, true)));
        return Linear(_b.Reshape(attended, rows, _hp.HiddenSize), p + ".to_out.0");
    }

    /// <summary>LayerNorm over each head's width (q / k norms), with the affine weights when the checkpoint has them.</summary>
    private Value HeadNorm(Value x, string prefix)
    {
        var normed = _b.Emit1("LayerNorm", [x], Attributes.From(("eps", HeadNormEps)));
        var weight = _b.TryWeight(prefix + ".weight");
        if (weight is not null)
        {
            normed = _b.Mul(normed, weight);
        }

        var bias = _b.TryWeight(prefix + ".bias");
        return bias is not null ? _b.Add(normed, bias) : normed;
    }

    /// <summary>LayerNorm over the model width with the module's affine weights.</summary>
    private Value LayerNorm(Value x, string prefix)
    {
        var normed = _b.Emit1("LayerNorm", [x], Attributes.From(("eps", _hp.NormEps)));
        var weight = _b.TryWeight(prefix + ".weight");
        if (weight is not null)
        {
            normed = _b.Mul(normed, weight);
        }

        var bias = _b.TryWeight(prefix + ".bias");
        return bias is not null ? _b.Add(normed, bias) : normed;
    }

    /// <summary>
    /// The 3-D RoPE tables cos / sin [tokens, 1, D_head/2, 1] of diffusers' <c>get_3d_rotary_pos_embed</c>: per head the pairs of the frame
    /// axis (D/4 wide), the row axis and the column axis (3D/8 each), frequencies θ^(−2i/dim) per axis, positions on the linspace grid of the
    /// size's crop of the base grid (frames 0 … T − 1); with temporal patches (CogVideoX 1.5, diffusers' grid type "slice") the integer
    /// positions 0 … n − 1 of each axis.
    /// </summary>
    private void DeclareRope()
    {
        int dim = _hp.HeadDim;
        int dimT = dim / 4;
        int dimH = dim / 8 * 3;
        int dimW = dim / 8 * 3;
        int pairs = dim / 2;
        float[] gridH;
        float[] gridW;
        float[] gridT;
        if (_hp.TemporalPatchSize > 1)
        {
            gridH = [.. Enumerable.Range(0, (int)_rows).Select(i => (float)i)];
            gridW = [.. Enumerable.Range(0, (int)_columns).Select(i => (float)i)];
            gridT = [.. Enumerable.Range(0, (int)_tokenFrames).Select(i => (float)i)];
        }
        else
        {
            var (start, stop) = CropRegion(_rows, _columns, _hp.SampleWidth / _hp.PatchSize, _hp.SampleHeight / _hp.PatchSize);
            gridH = Linspace(start.Top, stop.Bottom * (_rows - 1) / (double)_rows, (int)_rows);
            gridW = Linspace(start.Left, stop.Right * (_columns - 1) / (double)_columns, (int)_columns);
            gridT = Linspace(0, _frames * (_frames - 1) / (double)_frames, (int)_frames);
        }
        static float[] Frequencies(int axisDim)
        {
            var f = new float[axisDim / 2];
            for (int i = 0; i < f.Length; i++)
            {
                f[i] = (float)(1.0 / Math.Pow(10000, (float)(2 * i) / axisDim));
            }

            return f;
        }

        var fT = Frequencies(dimT);
        var fH = Frequencies(dimH);
        var fW = Frequencies(dimW);
        var cos = new float[_tokens * pairs];
        var sin = new float[_tokens * pairs];
        long perFrame = _rows * _columns;
        for (int t = 0; t < _tokens; t++)
        {
            long frame = t / perFrame;
            long row = t % perFrame / _columns;
            long column = t % _columns;
            int o = t * pairs;
            void Put(float position, float[] frequencies, int offset)
            {
                for (int i = 0; i < frequencies.Length; i++)
                {
                    float angle = position * frequencies[i];
                    cos[o + offset + i] = MathF.Cos(angle);
                    sin[o + offset + i] = MathF.Sin(angle);
                }
            }

            Put(gridT[frame], fT, 0);
            Put(gridH[row], fH, fT.Length);
            Put(gridW[column], fW, fT.Length + fH.Length);
        }

        _cos = _b.Constant("rope_cos", DataType.F32, new Shape(_tokens, 1, pairs, 1), MemoryMarshal.AsBytes(cos.AsSpan()).ToArray());
        _sin = _b.Constant("rope_sin", DataType.F32, new Shape(_tokens, 1, pairs, 1), MemoryMarshal.AsBytes(sin.AsSpan()).ToArray());
    }

    /// <summary>The pipeline's <c>get_resize_crop_region_for_grid</c>: the grid fitted into the base grid, centred.</summary>
    private static ((double Top, double Left) Start, (double Bottom, double Right) Stop) CropRegion(long height, long width, int baseWidth, int baseHeight)
    {
        double ratio = height / (double)width;
        long resizeHeight;
        long resizeWidth;
        if (ratio > baseHeight / (double)baseWidth)
        {
            resizeHeight = baseHeight;
            resizeWidth = (long)Math.Round(baseHeight / (double)height * width, MidpointRounding.ToEven);
        }
        else
        {
            resizeWidth = baseWidth;
            resizeHeight = (long)Math.Round(baseWidth / (double)width * height, MidpointRounding.ToEven);
        }

        long top = (long)Math.Round((baseHeight - resizeHeight) / 2.0, MidpointRounding.ToEven);
        long left = (long)Math.Round((baseWidth - resizeWidth) / 2.0, MidpointRounding.ToEven);
        return ((top, left), (top + resizeHeight, left + resizeWidth));
    }

    /// <summary>torch.linspace in float32: start + i · step, the upper half computed from the end as torch does.</summary>
    private static float[] Linspace(double start, double end, int count)
    {
        var values = new float[count];
        if (count == 1)
        {
            values[0] = (float)start;
            return values;
        }

        float s = (float)start;
        float e = (float)end;
        float step = (e - s) / (count - 1);
        int half = count / 2;
        for (int i = 0; i < count; i++)
        {
            values[i] = i < half ? s + step * i : e - step * (count - 1 - i);
        }

        return values;
    }

    /// <summary>Rotates the interleaved pairs of the video rows of heads [rows, H, d]; the text rows stay.</summary>
    private Value RotateVideoRows(Value x)
    {
        int pairs = _hp.HeadDim / 2;
        var textRows = _b.Slice(x, 0, 0, _textRows);
        var split = _b.Reshape(_b.Contiguous(_b.Slice(x, 0, _textRows, _tokens)), _tokens, _hp.HeadCount, pairs, 2);
        var real = _b.Slice(split, 3, 0, 1);
        var imaginary = _b.Slice(split, 3, 1, 1);
        var rotatedReal = _b.Sub(_b.Mul(real, _cos!), _b.Mul(imaginary, _sin!));
        var rotatedImaginary = _b.Add(_b.Mul(real, _sin!), _b.Mul(imaginary, _cos!));
        var rotated = _b.Reshape(_b.Concat(3, rotatedReal, rotatedImaginary), _tokens, _hp.HeadCount, _hp.HeadDim);
        return _b.Concat(0, textRows, rotated);
    }

    /// <summary>
    /// diffusers' <c>get_3d_sincos_pos_embed</c> for the video tokens [tokens, D]: per token the frame's sinusoids (D/4: sines then cosines)
    /// followed by the 2-D sinusoids of (column, row) (3D/8 each), positions divided by the interpolation scales, computed in double.
    /// </summary>
    private Value SinusoidalPositions()
    {
        int d = _hp.HiddenSize;
        int spatial = 3 * d / 4;
        int temporal = d / 4;
        var table = new float[_tokens * d];
        long perFrame = _rows * _columns;
        static void Embed(float[] destination, int offset, int dim, double position)
        {
            int half = dim / 2;
            for (int i = 0; i < half; i++)
            {
                double omega = 1.0 / Math.Pow(10000, i / (dim / 2.0));
                double angle = position * omega;
                destination[offset + i] = (float)Math.Sin(angle);
                destination[offset + half + i] = (float)Math.Cos(angle);
            }
        }

        for (int t = 0; t < _tokens; t++)
        {
            long frame = t / perFrame;
            long row = t % perFrame / _columns;
            long column = t % _columns;
            int o = t * d;
            // The positions are float32 in diffusers (arange / scale), the sinusoids float64.
            Embed(table, o, temporal, (float)(frame / _hp.TemporalInterpolationScale));
            Embed(table, o + temporal, spatial / 2, (float)(column / _hp.SpatialInterpolationScale));
            Embed(table, o + temporal + spatial / 2, spatial / 2, (float)(row / _hp.SpatialInterpolationScale));
        }

        return _b.Constant("positions", DataType.F32, new Shape(_tokens, d), MemoryMarshal.AsBytes(table.AsSpan()).ToArray());
    }

    private Value Heads(Value x, long rows) => _b.Reshape(_b.Contiguous(x), rows, _hp.HeadCount, _hp.HeadDim);

    private Value Linear(Value x, string module) => _b.Linear(x, module + ".weight", _b.HasWeight(module + ".bias") ? module + ".bias" : null);

    /// <summary>diffusers' <c>Timesteps(D, flip_sin_to_cos=True, 0)</c>: [1, D], cosines first (frequency table constant <paramref name="name"/>).</summary>
    private Value Sinusoids(Value timesteps, int channels, string name)
    {
        int half = channels / 2;
        var frequencies = new float[half];
        for (int i = 0; i < half; i++)
        {
            frequencies[i] = MathF.Exp(-MathF.Log(10000) * i / half);
        }

        var table = _b.Constant(name, DataType.F32, new Shape(1, half), MemoryMarshal.AsBytes(frequencies.AsSpan()).ToArray());
        var arguments = _b.Mul(_b.Reshape(timesteps, 1, 1), table);
        return _b.Concat(1, _b.Unary("Cos", arguments), _b.Unary("Sin", arguments));
    }
}
