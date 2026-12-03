using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.ThreeD;

namespace Sharplight.Architectures;

/// <summary>
/// Hunyuan3D 2.0 / 2mini / 2mv / 2.1 shape generation (canonical arch <c>hunyuan3d</c>): a DINOv2 ViT (SwiGLU for 2.x, GELU for 2.1's ViT-L) encodes the
/// 518 px image into tokens, a flow-matching DiT denoises the ShapeVAE's latent tokens under that context, the VAE's transformer decodes them, and a
/// cross-attention block evaluates the field at Fourier-embedded points. The 2.0 denoiser (<c>dit.type</c> <c>dual_stream</c>) has FLUX-style dual- and
/// single-stream blocks without positions; 2.1's (<c>plain</c>, <c>HunYuanDiTPlain</c>) is a stack of self-attention, cross-attention to the image tokens and
/// MLP blocks with the time embedding as an extra first token, U-Net-style skips from the first half into the second, and top-k MoE MLPs (plus a shared expert)
/// in its last layers. Multi-view models (2mv, <c>view_count</c> &gt; 1) take the tokens of several views, each with its view embedding added by the client,
/// one after another: the denoiser is built for the view count in the adapter dimension <see cref="ShapeDiffusionGraphs.ViewsDimension"/> (default 1). Builds <see cref="ShapeDiffusionGraphs.Condition"/>,
/// <see cref="ShapeDiffusionGraphs.Denoise"/>, <see cref="ShapeDiffusionGraphs.Decode"/> and <see cref="ShapeDiffusionGraphs.Query"/>; the model kind is
/// <see cref="ModelKinds.ThreeDGeneration"/>, run by the shape diffusion mesh generator (grid loop and marching cubes on the host).
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>hunyuan3d.*</c>): <c>image_size</c>, <c>prepared_size</c>, <c>patch_size</c>, <c>foreground_ratio</c>, <c>view_count</c>,
/// <c>image.{layer_count,hidden_size,head_count,eps,mlp}</c> (<c>mlp</c> <c>swiglu</c> or <c>gelu</c>), <c>dit.{type,head_count,guidance_embed}</c>,
/// <c>dit.{double_layer_count,single_layer_count}</c> (<c>dual_stream</c>), <c>dit.{layer_count,expert_count,experts_used}</c> (<c>plain</c>),
/// <c>vae.{layer_count,head_count,latent_count,frequency_count,include_pi,scale_factor}</c>, <c>schedule</c>, <c>schedule.{train_steps,shift,consistency_steps}</c>,
/// <c>steps</c>, <c>guidance_scale</c>, <c>bounds</c>, <c>resolution</c>. Weights: <c>image.</c> <c>patch_embed.{weight [hidden, 3·patch²], bias}</c>,
/// <c>cls_token</c> [1, hidden], <c>position_embedding</c> [1 + grid², hidden], <c>layers.{i}.{ln1,ln2,attn.q,attn.k,attn.v,attn.o,mlp.in,mlp.out}</c>,
/// <c>layers.{i}.{ls1,ls2}</c>, <c>norm</c>; the DiT's under <c>dit.</c> and the VAE decoder's under <c>vae.</c> with the authors' names
/// (<c>qkv</c> / <c>c_qkv</c> / <c>c_kv</c> projections fused as released; 2.1's as the importer fuses them: <c>blocks.{i}.attn1.qkv</c>, <c>attn2.kv</c>, and its
/// experts as <c>blocks.{i}.moe.experts.{up,down}</c> [E, ...] with <c>moe.router</c> and <c>moe.shared_mlp.{fc1,fc2}</c>). The geometry decoder's cross-attention norms its queries and keys when
/// <c>ln_post</c> is there; <c>vae.geo_decoder.latents_proj</c> narrows the latents of the turbo VAEs.
/// </remarks>
internal sealed class Hunyuan3DAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "hunyuan3d";

    /// <summary>Points per pass of the point graph.</summary>
    public const int PointRows = 32768;

    private static readonly IMlpActivation s_gelu = MlpActivations.Create("gelu");

    // The authors call timestep_embedding(t, 256, time_factor), whose third parameter is the period: the time and guidance frequencies run over 1000, not 10000.
    private const double FrequencyPeriod = 1000;
    private const int FrequencyChannels = 256;
    private const float Eps = 1e-6f;
    private const float F16ProductBound = 50f;
    private const string PlainDenoiser = "plain";

    // 2.1's sinusoidal time embedding (diffusers-style Timesteps: max_period 10000, sin before cos) on t in [0, 1].
    private const double PlainFrequencyPeriod = 10000;

    /// <inheritdoc/>
    public string Name => "Hunyuan3D";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        int imageSize = src.Arch<int>("image_size");
        int patch = src.Arch<int>("patch_size");
        int grid = imageSize / patch;
        int viewCount = src.Arch("view_count", 1);
        int views = (int)options.Dimensions.GetValueOrDefault(ShapeDiffusionGraphs.ViewsDimension, 1);
        if (views < 1 || views > viewCount)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"Hunyuan3D: {views} views is outside 1 to {viewCount}.");
        }

        int contextRows = views * ((grid * grid) + 1);
        var graphs = new Dictionary<string, ComputeGraph>
        {
            [ShapeDiffusionGraphs.Condition] = BuildCondition(src, grid, patch),
            [ShapeDiffusionGraphs.Denoise] = src.Arch("dit.type", "dual_stream") == PlainDenoiser ? BuildPlainDenoise(src, contextRows) : BuildDenoise(src, contextRows),
            [ShapeDiffusionGraphs.Decode] = BuildDecode(src),
            [ShapeDiffusionGraphs.Query] = BuildQuery(src),
        };
        var description = new ModelDescription
        {
            Kind = ModelKinds.ThreeDGeneration,
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = ComponentConfig.Of((ShapeDiffusionGraphs.ImageSizeKey, imageSize), (ShapeDiffusionGraphs.PatchSizeKey, patch),
                        (ShapeDiffusionGraphs.PreparedSizeKey, src.Arch("prepared_size", 512)), (ShapeDiffusionGraphs.ForegroundRatioKey, src.Arch("foreground_ratio", 0.85f)),
                        (ShapeDiffusionGraphs.ViewCountKey, viewCount)),
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.VisionEncoder,
                    Graphs = [ShapeDiffusionGraphs.Condition],
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Denoiser,
                    Graphs = [ShapeDiffusionGraphs.Denoise],
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Vae,
                    Graphs = [ShapeDiffusionGraphs.Decode, ShapeDiffusionGraphs.Query],
                    Config = ComponentConfig.Of((ShapeDiffusionGraphs.BoundsKey, src.Arch("bounds", 1.01f)), (ShapeDiffusionGraphs.ResolutionKey, src.Arch("resolution", 256))),
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Scheduler,
                    Config = ComponentConfig.Of((ShapeDiffusionGraphs.ScheduleKey, src.Arch("schedule", ShapeDiffusionGraphs.EulerSchedule)),
                        (ShapeDiffusionGraphs.TrainStepsKey, src.Arch("schedule.train_steps", 1000)), (ShapeDiffusionGraphs.ShiftKey, src.Arch("schedule.shift", 1f)),
                        (ShapeDiffusionGraphs.ConsistencyStepsKey, src.Arch("schedule.consistency_steps", 50)),
                        (ShapeDiffusionGraphs.StepsKey, src.Arch("steps", 50)), (ShapeDiffusionGraphs.GuidanceScaleKey, src.Arch("guidance_scale", 5f))),
                },
            ],
        };
        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = graphs,
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Description = description,
        };
    }

    private static ComputeGraph BuildCondition(ModelSource src, int grid, int patch)
    {
        int layers = src.Arch<int>("image.layer_count");
        int hidden = src.Arch<int>("image.hidden_size");
        int heads = src.Arch<int>("image.head_count");
        float eps = src.Arch("image.eps", Eps);
        int headDim = hidden / heads;
        int rows = (grid * grid) + 1;
        bool swiglu = src.Arch("image.mlp", "swiglu") switch
        {
            "swiglu" => true,
            "gelu" => false,
            var other => throw new NotSupportedException($"Hunyuan3D: the image encoder MLP '{other}' is not supported."),
        };
        var b = new GraphBuilder(ShapeDiffusionGraphs.Condition, src.Weight);
        var patches = b.Input(ShapeDiffusionGraphs.PatchesInput, InputRole.Media, DataType.F32, new Shape(grid * grid, 3 * patch * patch));
        var x = b.Concat(0, b.Weight("image.cls_token"), Linear(b, patches, "image.patch_embed"));
        x = b.Add(x, b.Weight("image.position_embedding"));
        for (int i = 0; i < layers; i++)
        {
            string p = $"image.layers.{i}.";
            using var _ = b.Group(p.TrimEnd('.'));
            var h = LayerNorm(b, x, p + "ln1", eps);
            var q = b.Reshape(Linear(b, h, p + "attn.q"), rows, heads, headDim);
            var k = b.Reshape(Linear(b, h, p + "attn.k"), rows, heads, headDim);
            var v = b.Reshape(Linear(b, h, p + "attn.v"), rows, heads, headDim);
            var a = Linear(b, b.Reshape(Attend(b, q, k, v, headDim, f16Products: false), rows, hidden), p + "attn.o");
            x = b.Add(x, b.Mul(a, b.Weight(p + "ls1")));
            var projected = Linear(b, LayerNorm(b, x, p + "ln2", eps), p + "mlp.in");
            long half = projected.Shape[1].Fixed / 2;
            var m = Linear(b, swiglu ? b.Mul(b.Silu(b.Slice(projected, 1, 0, half)), b.Slice(projected, 1, half, half)) : b.Unary("Gelu", projected), p + "mlp.out");
            x = b.Add(x, b.Mul(m, b.Weight(p + "ls2")));
        }

        b.Output(ShapeDiffusionGraphs.Context, LayerNorm(b, x, "image.norm", eps));
        return b.Build();
    }

    private static ComputeGraph BuildDenoise(ModelSource src, int contextRows)
    {
        int heads = src.Arch<int>("dit.head_count");
        int doubleLayers = src.Arch<int>("dit.double_layer_count");
        int singleLayers = src.Arch<int>("dit.single_layer_count");
        int latents = src.Arch<int>("vae.latent_count");
        var b = new GraphBuilder(ShapeDiffusionGraphs.Denoise, src.Weight);
        var latentIn = b.Weight("dit.latent_in.weight");
        int d = (int)latentIn.Shape[0].Fixed;
        int channels = (int)latentIn.Shape[1].Fixed;
        int contextDim = (int)b.Weight("dit.cond_in.weight").Shape[1].Fixed;
        int headDim = d / heads;
        int rows = contextRows + latents;
        var latent = b.Input(ShapeDiffusionGraphs.Latent, InputRole.Other, DataType.F32, new Shape(latents, channels));
        var timestep = b.Input(ShapeDiffusionGraphs.Timestep, InputRole.Other, DataType.F32, new Shape(1));
        var context = b.Input(ShapeDiffusionGraphs.Context, InputRole.Other, DataType.F32, new Shape(contextRows, contextDim));
        Value vector;
        using (b.Group("conditioning"))
        {
            vector = Embedder(b, timestep, "time", "dit.time_in");
            if (src.Arch("dit.guidance_embed", false))
            {
                var guidance = b.Input(ShapeDiffusionGraphs.Guidance, InputRole.Other, DataType.F32, new Shape(1));
                vector = b.Add(vector, Embedder(b, guidance, "guidance", "dit.guidance_in"));
            }

            vector = b.Silu(vector);
        }

        var image = Linear(b, latent, "dit.latent_in");
        var text = Linear(b, context, "dit.cond_in");
        for (int i = 0; i < doubleLayers; i++)
        {
            string p = $"dit.double_blocks.{i}.";
            using var _ = b.Group(p.TrimEnd('.'));
            var imageMod = Linear(b, vector, p + "img_mod.lin");
            var textMod = Linear(b, vector, p + "txt_mod.lin");
            var (iq, ik, iv) = Heads(b, Linear(b, Modulate(b, image, imageMod, 0, d), p + "img_attn.qkv"), latents, heads, headDim, p + "img_attn.norm.");
            var (tq, tk, tv) = Heads(b, Linear(b, Modulate(b, text, textMod, 0, d), p + "txt_attn.qkv"), contextRows, heads, headDim, p + "txt_attn.norm.");
            var attended = b.Reshape(Attend(b, b.Concat(0, tq, iq), b.Concat(0, tk, ik), b.Concat(0, tv, iv), headDim,
                F16Safe(src, p + "img_attn.norm.query_norm.scale", p + "img_attn.norm.key_norm.scale")
                && F16Safe(src, p + "txt_attn.norm.query_norm.scale", p + "txt_attn.norm.key_norm.scale")), rows, d);
            image = Residual(b, image, b.Slice(attended, 0, contextRows, latents), imageMod, p + "img_", d);
            text = Residual(b, text, b.Slice(attended, 0, 0, contextRows), textMod, p + "txt_", d);
        }

        var x = b.Concat(0, text, image);
        for (int i = 0; i < singleLayers; i++)
        {
            string p = $"dit.single_blocks.{i}.";
            using var _ = b.Group(p.TrimEnd('.'));
            var mod = Linear(b, vector, p + "modulation.lin");
            var projected = Linear(b, Modulate(b, x, mod, 0, d), p + "linear1");
            long mlp = projected.Shape[1].Fixed - (3 * d);
            var (q, k, v) = Heads(b, projected, rows, heads, headDim, p + "norm.");
            var attended = b.Reshape(Attend(b, q, k, v, headDim, F16Safe(src, p + "norm.query_norm.scale", p + "norm.key_norm.scale")), rows, d);
            var joined = b.Concat(1, attended, b.Unary("GeluTanh", b.Slice(projected, 1, 3L * d, mlp)));
            x = b.Add(x, b.Mul(Chunk(b, mod, 2, d), Linear(b, joined, p + "linear2")));
        }

        using (b.Group("output"))
        {
            var final = Linear(b, vector, "dit.final_layer.adaLN_modulation.1");
            b.Output(ShapeDiffusionGraphs.Velocity, Linear(b, Modulate(b, b.Slice(x, 0, contextRows, latents), final, 0, d), "dit.final_layer.linear"));
        }

        return b.Build();
    }

    // 2.1's HunYuanDiTPlain: the time embedding is a first token beside the latents; every block runs self-attention, cross-attention to the image tokens and
    // an MLP (top-k MoE plus a shared expert in the last layers), each pre-normed with an affine LayerNorm; blocks of the second half first fuse the output of
    // their mirror block in the first half (skip_linear over [skip, x], then skip_norm). The final norm runs over all rows, the time token is dropped after it.
    private static ComputeGraph BuildPlainDenoise(ModelSource src, int contextRows)
    {
        int heads = src.Arch<int>("dit.head_count");
        int layers = src.Arch<int>("dit.layer_count");
        int latents = src.Arch<int>("vae.latent_count");
        var b = new GraphBuilder(ShapeDiffusionGraphs.Denoise, src.Weight);
        var embedder = b.Weight("dit.x_embedder.weight");
        int d = (int)embedder.Shape[0].Fixed;
        int channels = (int)embedder.Shape[1].Fixed;
        int contextDim = (int)b.Weight("dit.blocks.0.attn2.kv.weight").Shape[1].Fixed;
        int headDim = d / heads;
        int rows = latents + 1;
        var latent = b.Input(ShapeDiffusionGraphs.Latent, InputRole.Other, DataType.F32, new Shape(latents, channels));
        var timestep = b.Input(ShapeDiffusionGraphs.Timestep, InputRole.Other, DataType.F32, new Shape(1));
        var context = b.Input(ShapeDiffusionGraphs.Context, InputRole.Other, DataType.F32, new Shape(contextRows, contextDim));
        Value time;
        using (b.Group("conditioning"))
        {
            int frequencyChannels = (int)b.Weight("dit.t_embedder.mlp.0.weight").Shape[1].Fixed;
            int half = frequencyChannels / 2;
            var frequencies = new float[half];
            for (int i = 0; i < half; i++)
            {
                frequencies[i] = (float)Math.Exp(-Math.Log(PlainFrequencyPeriod) * i / half);
            }

            // The pipeline divides the timestep by the training steps (t in [0, 1]); the embedding runs on that without a time factor.
            var t = b.Reshape(b.Scale(timestep, 1f / 1000f), 1, 1);
            var arguments = b.Mul(t, b.Constant("time_frequencies", DataType.F32, new Shape(1, half), MemoryMarshal.AsBytes(frequencies.AsSpan()).ToArray()));
            var embedded = b.Concat(1, b.Unary("Sin", arguments), b.Unary("Cos", arguments));
            time = Linear(b, b.Unary("Gelu", Linear(b, embedded, "dit.t_embedder.mlp.0")), "dit.t_embedder.mlp.2");
        }

        var x = b.Concat(0, time, Linear(b, latent, "dit.x_embedder"));
        var skips = new Stack<Value>();
        for (int i = 0; i < layers; i++)
        {
            string p = $"dit.blocks.{i}.";
            using var _ = b.Group(p.TrimEnd('.'));
            if (b.HasWeight(p + "skip_linear.weight"))
            {
                var skip = skips.Count > 0 ? skips.Pop() : throw new InvalidDataException($"Hunyuan3D: block {i} has a skip connection but no earlier block feeds it.");
                x = LayerNorm(b, Linear(b, b.Concat(1, skip, x), p + "skip_linear"), p + "skip_norm", Eps);
            }

            // Self-attention: q, k and v are concatenated and split per head (head h's query, key and value are the h-th third of every 3·head-dim columns).
            var qkv = b.Reshape(Linear(b, LayerNorm(b, x, p + "norm1", Eps), p + "attn1.qkv"), rows, heads, 3 * headDim);
            var q = b.RmsNorm(b.Contiguous(b.Slice(qkv, 2, 0, headDim)), b.Weight(p + "attn1.q_norm.weight"), Eps);
            var k = b.RmsNorm(b.Contiguous(b.Slice(qkv, 2, headDim, headDim)), b.Weight(p + "attn1.k_norm.weight"), Eps);
            var v = b.Contiguous(b.Slice(qkv, 2, 2L * headDim, headDim));
            bool f16 = F16Safe(src, p + "attn1.q_norm.weight", p + "attn1.k_norm.weight");
            x = b.Add(x, Linear(b, b.Reshape(Attend(b, q, k, v, headDim, f16), rows, d), p + "attn1.out_proj"));

            // Cross-attention to the image tokens; keys and values likewise split per head from their concatenation.
            var cq = b.RmsNorm(b.Reshape(Linear(b, LayerNorm(b, x, p + "norm2", Eps), p + "attn2.to_q"), rows, heads, headDim), b.Weight(p + "attn2.q_norm.weight"), Eps);
            var kv = b.Reshape(Linear(b, context, p + "attn2.kv"), contextRows, heads, 2 * headDim);
            var ck = b.RmsNorm(b.Contiguous(b.Slice(kv, 2, 0, headDim)), b.Weight(p + "attn2.k_norm.weight"), Eps);
            var cv = b.Contiguous(b.Slice(kv, 2, headDim, headDim));
            f16 = F16Safe(src, p + "attn2.q_norm.weight", p + "attn2.k_norm.weight");
            x = b.Add(x, Linear(b, b.Reshape(Attend(b, cq, ck, cv, headDim, f16), rows, d), p + "attn2.out_proj"));

            var h = LayerNorm(b, x, p + "norm3", Eps);
            Value m;
            if (b.HasWeight(p + "moe.router.weight"))
            {
                var options = new MoeOptions(src.Arch("dit.expert_count", 8), src.Arch("dit.experts_used", 2), MoeScoreFunction.Softmax, NormalizeWeights: false, WeightsScale: 1f);
                var routed = MoeBlock.Build(b, h, p, "moe.", options, d, s_gelu);
                m = b.Add(routed, Mlp2(b, h, p + "moe.shared_mlp"));
            }
            else
            {
                m = Mlp2(b, h, p + "mlp");
            }

            x = b.Add(x, m);
            if (i < layers / 2)
            {
                skips.Push(x);
            }
        }

        using (b.Group("output"))
        {
            var normed = LayerNorm(b, x, "dit.final_layer.norm_final", Eps);
            b.Output(ShapeDiffusionGraphs.Velocity, Linear(b, b.Slice(normed, 0, 1, latents), "dit.final_layer.linear"));
        }

        return b.Build();
    }

    private static Value Mlp2(GraphBuilder b, Value x, string p) => Linear(b, b.Unary("Gelu", Linear(b, x, p + ".fc1")), p + ".fc2");

    // A dual-stream block's attention and MLP residuals of one stream (modulation chunks: shift, scale, gate of the attention, then of the MLP).
    private static Value Residual(GraphBuilder b, Value x, Value attended, Value mod, string p, int d)
    {
        x = b.Add(x, b.Mul(Chunk(b, mod, 2, d), Linear(b, attended, p + "attn.proj")));
        var h = Linear(b, b.Unary("GeluTanh", Linear(b, Modulate(b, x, mod, 3, d), p + "mlp.0")), p + "mlp.2");
        return b.Add(x, b.Mul(Chunk(b, mod, 5, d), h));
    }

    private static ComputeGraph BuildDecode(ModelSource src)
    {
        int layers = src.Arch<int>("vae.layer_count");
        int heads = src.Arch<int>("vae.head_count");
        int latents = src.Arch<int>("vae.latent_count");
        var b = new GraphBuilder(ShapeDiffusionGraphs.Decode, src.Weight);
        var postKl = b.Weight("vae.post_kl.weight");
        int width = (int)postKl.Shape[0].Fixed;
        int headDim = width / heads;
        var latent = b.Input(ShapeDiffusionGraphs.Latent, InputRole.Other, DataType.F32, new Shape(latents, postKl.Shape[1].Fixed));
        var x = Linear(b, b.Scale(latent, 1f / src.Arch<float>("vae.scale_factor")), "vae.post_kl");
        for (int i = 0; i < layers; i++)
        {
            string p = $"vae.transformer.resblocks.{i}.";
            using var _ = b.Group(p.TrimEnd('.'));
            // c_qkv's outputs are ordered per head: q, k, v of head 0, then of head 1, ...
            var qkv = b.Reshape(Linear(b, LayerNorm(b, x, p + "ln_1", Eps), p + "attn.c_qkv"), latents, heads, 3 * headDim);
            var q = QkNorm(b, b.Contiguous(b.Slice(qkv, 2, 0, headDim)), p + "attn.attention.q_norm");
            var k = QkNorm(b, b.Contiguous(b.Slice(qkv, 2, headDim, headDim)), p + "attn.attention.k_norm");
            var v = b.Contiguous(b.Slice(qkv, 2, 2L * headDim, headDim));
            x = b.Add(x, Linear(b, b.Reshape(Attend(b, q, k, v, headDim, f16Products: false), latents, width), p + "attn.c_proj"));
            x = b.Add(x, Mlp(b, LayerNorm(b, x, p + "ln_2", Eps), p + "mlp"));
        }

        using (b.Group("geometry"))
        {
            const string P = "vae.geo_decoder.cross_attn_decoder.";
            if (b.HasWeight("vae.geo_decoder.latents_proj.weight"))
            {
                x = Linear(b, x, "vae.geo_decoder.latents_proj");
            }

            int geoWidth = (int)x.Shape[1].Fixed;
            int geoHeads = heads * geoWidth / width;
            int geoHeadDim = geoWidth / geoHeads;
            var kv = b.Reshape(Linear(b, LayerNorm(b, x, P + "ln_2", Eps), P + "attn.c_kv"), latents, geoHeads, 2 * geoHeadDim);
            b.Output(ShapeDiffusionGraphs.Keys, QkNorm(b, b.Contiguous(b.Slice(kv, 2, 0, geoHeadDim)), P + "attn.attention.k_norm"));
            b.Output(ShapeDiffusionGraphs.Values, b.Contiguous(b.Slice(kv, 2, geoHeadDim, geoHeadDim)));
        }

        return b.Build();
    }

    private static ComputeGraph BuildQuery(ModelSource src)
    {
        const string P = "vae.geo_decoder.cross_attn_decoder.";
        int latents = src.Arch<int>("vae.latent_count");
        int frequencies = src.Arch<int>("vae.frequency_count");
        var b = new GraphBuilder(ShapeDiffusionGraphs.Query, src.Weight);
        int width = (int)b.Weight("vae.geo_decoder.query_proj.weight").Shape[0].Fixed;
        int vaeWidth = (int)b.Weight("vae.post_kl.weight").Shape[0].Fixed;
        int heads = src.Arch<int>("vae.head_count") * width / vaeWidth;
        int headDim = width / heads;
        var points = b.Input(ShapeDiffusionGraphs.Points, InputRole.Other, DataType.F32, new Shape(PointRows, 3));
        var keys = b.Input(ShapeDiffusionGraphs.Keys, InputRole.Other, DataType.F32, new Shape(latents, heads, headDim));
        var values = b.Input(ShapeDiffusionGraphs.Values, InputRole.Other, DataType.F32, new Shape(latents, heads, headDim));

        // Fourier embedding: the coordinates, then sin and cos of every coordinate times 2^f (·π), ordered coordinate-major.
        var table = new float[frequencies];
        for (int i = 0; i < frequencies; i++)
        {
            table[i] = MathF.ScaleB(src.Arch("vae.include_pi", false) ? MathF.PI : 1f, i);
        }

        var arguments = b.Mul(b.Reshape(points, PointRows, 3, 1),
            b.Constant("frequencies", DataType.F32, new Shape(1, 1, frequencies), MemoryMarshal.AsBytes(table.AsSpan()).ToArray()));
        arguments = b.Reshape(arguments, PointRows, 3L * frequencies);
        var embedded = b.Concat(1, points, b.Unary("Sin", arguments), b.Unary("Cos", arguments));
        var x = Linear(b, embedded, "vae.geo_decoder.query_proj");
        var q = QkNorm(b, b.Reshape(Linear(b, LayerNorm(b, x, P + "ln_1", Eps), P + "attn.c_q"), PointRows, heads, headDim), P + "attn.attention.q_norm");
        x = b.Add(x, Linear(b, b.Reshape(Attend(b, q, keys, values, headDim, f16Products: false), PointRows, width), P + "attn.c_proj"));
        x = b.Add(x, Mlp(b, LayerNorm(b, x, P + "ln_3", Eps), P + "mlp"));
        if (b.HasWeight("vae.geo_decoder.ln_post.weight"))
        {
            x = LayerNorm(b, x, "vae.geo_decoder.ln_post", 1e-5f);
        }

        b.Output(ShapeDiffusionGraphs.Field, Linear(b, x, "vae.geo_decoder.output_proj"));
        return b.Build();
    }

    // The query, key and value heads of a fused [rows, 3·D (+ rest)] projection, queries and keys RMS-normed.
    private static (Value Q, Value K, Value V) Heads(GraphBuilder b, Value qkv, int rows, int heads, int headDim, string norm)
    {
        long d = (long)heads * headDim;
        Value Part(int index) => b.Reshape(b.Contiguous(b.Slice(qkv, 1, index * d, d)), rows, heads, headDim);
        return (b.RmsNorm(Part(0), b.Weight(norm + "query_norm.scale"), Eps), b.RmsNorm(Part(1), b.Weight(norm + "key_norm.scale"), Eps), Part(2));
    }

    // RMS-normed queries and keys are bounded by their scales; f16 products keep the scores accurate while those stay moderate.
    private static bool F16Safe(ModelSource src, string queryNorm, string keyNorm)
    {
        var q = src.Weight(queryNorm);
        var k = src.Weight(keyNorm);
        if (q is null || k is null || !WeightConversions.IsFloat(q.Type) || !WeightConversions.IsFloat(k.Type))
        {
            return false;
        }

        return WeightConversions.ReadFloats(q).Max(MathF.Abs) * WeightConversions.ReadFloats(k).Max(MathF.Abs) <= F16ProductBound;
    }

    private static Value Attend(GraphBuilder b, Value q, Value k, Value v, int headDim, bool f16Products)
        => b.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(headDim)), ("causal", false), (StandardOps.F16ProductsAttribute, f16Products)));

    // LayerNorm without parameters, then x · (1 + scale) + shift with the modulation's chunks `first` (shift) and `first` + 1 (scale).
    private static Value Modulate(GraphBuilder b, Value x, Value mod, int first, int d)
    {
        var normed = b.Emit1("LayerNorm", [x], Attributes.From(("eps", Eps)));
        return b.Add(b.Mul(normed, b.Scale(Chunk(b, mod, first + 1, d), 1f, 1f)), Chunk(b, mod, first, d));
    }

    private static Value Chunk(GraphBuilder b, Value mod, int index, int d) => b.Slice(mod, 1, (long)index * d, d);

    private static Value Mlp(GraphBuilder b, Value x, string p) => Linear(b, b.Unary("Gelu", Linear(b, x, p + ".c_fc")), p + ".c_proj");

    private static Value QkNorm(GraphBuilder b, Value x, string name) => b.HasWeight(name + ".weight") ? LayerNorm(b, x, name, Eps) : x;

    private static Value Embedder(GraphBuilder b, Value value, string name, string p)
    {
        const int Half = FrequencyChannels / 2;
        var frequencies = new float[Half];
        for (int i = 0; i < Half; i++)
        {
            frequencies[i] = (float)Math.Exp(-Math.Log(FrequencyPeriod) * i / Half);
        }

        var table = b.Constant(name + "_frequencies", DataType.F32, new Shape(1, Half), MemoryMarshal.AsBytes(frequencies.AsSpan()).ToArray());
        var arguments = b.Mul(b.Reshape(value, 1, 1), table);
        var embedded = b.Concat(1, b.Unary("Cos", arguments), b.Unary("Sin", arguments));
        return Linear(b, b.Silu(Linear(b, embedded, p + ".in_layer")), p + ".out_layer");
    }

    private static Value Linear(GraphBuilder b, Value x, string module) => b.Linear(x, module + ".weight", module + ".bias");

    private static Value LayerNorm(GraphBuilder b, Value x, string name, float eps)
        => b.Emit1("LayerNorm", [x, b.Weight(name + ".weight"), b.Weight(name + ".bias")], Attributes.From(("eps", eps)));
}
