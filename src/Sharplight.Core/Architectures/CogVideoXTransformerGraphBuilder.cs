using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>Hyper-parameters of a CogVideoX transformer, read from <c>cogvideox.transformer.*</c>.</summary>
internal sealed record CogVideoXHyperParameters
{
    /// <summary>Latent channels of the input and the prediction.</summary>
    public required int LatentChannels { get; init; }

    /// <summary>Model width.</summary>
    public required int HiddenSize { get; init; }

    /// <summary>Attention heads.</summary>
    public required int HeadCount { get; init; }

    /// <summary>Transformer blocks.</summary>
    public required int LayerCount { get; init; }

    /// <summary>Latent pixels per token along each spatial axis.</summary>
    public required int PatchSize { get; init; }

    /// <summary>Width of the text conditioning (the T5 hidden size).</summary>
    public required int TextDim { get; init; }

    /// <summary>Epsilon of the block norms.</summary>
    public required float NormEps { get; init; }

    /// <summary>3-D RoPE on the video tokens (CogVideoX-5B) instead of the added sinusoidal positions (2B).</summary>
    public required bool Rotary { get; init; }

    /// <summary>Latent width and height of the RoPE base grid.</summary>
    public required int SampleWidth { get; init; }

    /// <summary>Latent height of the RoPE base grid.</summary>
    public required int SampleHeight { get; init; }

    /// <summary>Spatial divisor of the sinusoidal positions.</summary>
    public required float SpatialInterpolationScale { get; init; }

    /// <summary>Temporal divisor of the sinusoidal positions.</summary>
    public required float TemporalInterpolationScale { get; init; }

    /// <summary>Width per head.</summary>
    public int HeadDim => HiddenSize / HeadCount;

    /// <summary>Reads the keys.</summary>
    /// <param name="source">The canonical source.</param>
    /// <param name="prefix">The architecture prefix (<c>cogvideox.</c>).</param>
    public static CogVideoXHyperParameters Read(ModelSource source, string prefix)
    {
        string p = prefix + "transformer.";
        return new CogVideoXHyperParameters
        {
            LatentChannels = source.Get<int>(p + "latent_channels"),
            HiddenSize = source.Get<int>(p + "hidden_size"),
            HeadCount = source.Get<int>(p + "head_count"),
            LayerCount = source.Get<int>(p + "layer_count"),
            PatchSize = source.Get(p + "patch_size", 2),
            TextDim = source.Get(p + "text_dim", 4096),
            NormEps = source.Get(p + "norm_eps", 1e-5f),
            Rotary = source.Get(p + "rotary", false),
            SampleWidth = source.Get(p + "sample_width", 90),
            SampleHeight = source.Get(p + "sample_height", 60),
            SpatialInterpolationScale = source.Get(p + "spatial_interpolation_scale", 1.875f),
            TemporalInterpolationScale = source.Get(p + "temporal_interpolation_scale", 1f),
        };
    }
}

/// <summary>
/// Builds the denoiser graph (<see cref="VideoDiffusionGraphs.Denoise"/>) of a CogVideoX transformer for one latent size: the projected
/// T5 tokens and the 2×2-patch video tokens form one sequence under full self-attention (an "expert" adaptive LayerNorm modulates the
/// text and the video tokens with separate shift / scale / gate from the timestep embedding), with per-head LayerNorm on queries and keys,
/// a GELU-tanh feed-forward, and either sinusoidal 3-D positions added to the video tokens (CogVideoX-2B) or a 3-D RoPE on the video
/// tokens' queries and keys (5B); the output is an adaptive LayerNorm and the unpatchifying projection (the v-prediction).
/// </summary>
/// <remarks>
/// Canonical weights (diffusers' <c>CogVideoXTransformer3DModel</c> names under <c>transformer.</c>): <c>patch_embed.proj</c> (2-D
/// convolution), <c>patch_embed.text_proj</c>, <c>time_embedding.linear_1|linear_2</c>; per block <c>transformer_blocks.{i}.</c>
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
    private readonly long _rows;
    private readonly long _columns;
    private readonly int _textRows;
    private readonly int _tokens;
    private Value? _cos;
    private Value? _sin;

    private CogVideoXTransformerGraphBuilder(Func<string, WeightInfo?> weights, CogVideoXHyperParameters hp, long frames, long latentHeight, long latentWidth, int textRows)
    {
        _b = new GraphBuilder(VideoDiffusionGraphs.Denoise, weights);
        _hp = hp;
        _frames = frames;
        _rows = latentHeight / hp.PatchSize;
        _columns = latentWidth / hp.PatchSize;
        _textRows = textRows;
        _tokens = (int)(frames * _rows * _columns);
    }

    /// <summary>Builds the graph.</summary>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="hp">The transformer hyper-parameters.</param>
    /// <param name="latentFrames">Latent frames.</param>
    /// <param name="latentHeight">Latent height (a multiple of the patch size).</param>
    /// <param name="latentWidth">Latent width (a multiple of the patch size).</param>
    /// <param name="textRows">Tokens of the text conditioning.</param>
    public static ComputeGraph Build(Func<string, WeightInfo?> weights, CogVideoXHyperParameters hp, long latentFrames, long latentHeight, long latentWidth, int textRows)
        => new CogVideoXTransformerGraphBuilder(weights, hp, latentFrames, latentHeight, latentWidth, textRows).Build();

    private ComputeGraph Build()
    {
        int d = _hp.HiddenSize;
        int c = _hp.LatentChannels;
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
            embedded = Linear(_b.Silu(Linear(Sinusoids(timestep, d), P + "time_embedding.linear_1")), P + "time_embedding.linear_2");
            text = Linear(context, P + "patch_embed.text_proj");
        }

        using (_b.Group("input"))
        {
            // Each frame through the 2×2 stride-2 convolution, tokens ordered (frame, row, column).
            var frames = _b.Contiguous(_b.Permute(latent, 1, 0, 2, 3));
            var attributes = Attributes.From(("strides", new[] { (long)p, p }), ("pads", new[] { 0L, 0L, 0L, 0L }));
            var bias = _b.TryWeight(P + "patch_embed.proj.bias");
            var weight = _b.Weight(P + "patch_embed.proj.weight");
            var patches = _b.Emit1("Conv", bias is null ? [frames, weight] : [frames, weight, bias], attributes);
            video = _b.Reshape(_b.Contiguous(_b.Permute(_b.Reshape(patches, _frames, d, _rows * _columns), 0, 2, 1)), _tokens, d);
            if (_hp.Rotary)
            {
                DeclareRope();
            }
            else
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
            // [T, h/p, w/p, C, p, p] → [C, T, h/p, p, w/p, p].
            var split = _b.Reshape(projected, _frames, _rows, _columns, c, p, p);
            var ordered = _b.Contiguous(_b.Permute(split, 3, 0, 1, 4, 2, 5));
            _b.Output(VideoDiffusionGraphs.Prediction, _b.Reshape(ordered, c, _frames, latentHeight, latentWidth));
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
    /// size's crop of the base grid (frames 0 … T − 1).
    /// </summary>
    private void DeclareRope()
    {
        int dim = _hp.HeadDim;
        int dimT = dim / 4;
        int dimH = dim / 8 * 3;
        int dimW = dim / 8 * 3;
        int pairs = dim / 2;
        var (start, stop) = CropRegion(_rows, _columns, _hp.SampleWidth / _hp.PatchSize, _hp.SampleHeight / _hp.PatchSize);
        var gridH = Linspace(start.Top, stop.Bottom * (_rows - 1) / (double)_rows, (int)_rows);
        var gridW = Linspace(start.Left, stop.Right * (_columns - 1) / (double)_columns, (int)_columns);
        var gridT = Linspace(0, _frames * (_frames - 1) / (double)_frames, (int)_frames);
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

    /// <summary>diffusers' <c>Timesteps(D, flip_sin_to_cos=True, 0)</c>: [1, D], cosines first.</summary>
    private Value Sinusoids(Value timesteps, int channels)
    {
        int half = channels / 2;
        var frequencies = new float[half];
        for (int i = 0; i < half; i++)
        {
            frequencies[i] = MathF.Exp(-MathF.Log(10000) * i / half);
        }

        var table = _b.Constant("time_frequencies", DataType.F32, new Shape(1, half), MemoryMarshal.AsBytes(frequencies.AsSpan()).ToArray());
        var arguments = _b.Mul(_b.Reshape(timesteps, 1, 1), table);
        return _b.Concat(1, _b.Unary("Cos", arguments), _b.Unary("Sin", arguments));
    }
}
