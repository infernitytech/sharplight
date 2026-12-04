using Sharplight.Architectures;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.ThreeD;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// Hunyuan3D checkpoints in miniature (random weights, the released tensor names and layouts): the paths the importer opens, what it maps, and that the
/// adapter builds every graph from it, the turbo models' narrow geometry decoder and guidance embedding, the multi-view encoder (2mv) and 2.1's denoiser
/// (HunYuanDiTPlain with skips and MoE layers, a GELU DINOv2) included.
/// </summary>
public sealed class Hunyuan3DImportTests : IDisposable
{
    private const int Dit = 32;
    private const int Vae = 64;
    private const int Image = 24;
    private const int Latents = 6;

    private readonly string _root = Directory.CreateTempSubdirectory("sl-hunyuan3d-import-").FullName;

    public void Dispose() => Directory.Delete(_root, true);

    [Fact]
    public void OpensTheFolder_TheCheckpoint_AndTheRepository()
    {
        string folder = Write("hunyuan3d-dit-v2-mini", Config(turbo: false), turbo: false);
        string checkpoint = Path.Combine(folder, "model.fp16.safetensors");
        var importer = new Hunyuan3DImporter();
        foreach (string path in new[] { folder, checkpoint, _root })
        {
            Assert.True(importer.CanOpen(path), path);
            using var file = Opened(importer.Open(path));
            Assert.Equal("hunyuan3d-dit-v2-mini", file.Source.Get<string>(CanonicalKeys.Name, ""));
        }

        // A second model in the repository folder makes it ambiguous.
        Write("hunyuan3d-dit-v2-mini-turbo", Config(turbo: true), turbo: true);
        Assert.False(importer.CanOpen(_root));
        Assert.False(importer.CanOpen(Path.Combine(_root, "absent")));
    }

    [Fact]
    public void LeavesOtherModelsAlone()
    {
        var importer = new Hunyuan3DImporter();
        Assert.False(importer.CanOpen(Write("other", Config(turbo: false).Replace("Hunyuan3DDiT", "OtherDiT", StringComparison.Ordinal), turbo: false)));
        string clip = Write("clip", Config(turbo: false).Replace("DinoImageEncoder", "CLIPImageEncoder", StringComparison.Ordinal), turbo: false);
        Assert.Throws<NotSupportedException>(() => importer.Open(clip));
        // A 2.1 configuration over a 2.0 checkpoint has no denoiser blocks.
        string mixed = Write("mixed", PlainConfig().Replace("use_attention_pooling: false", "", StringComparison.Ordinal), turbo: false);
        Assert.Throws<NotSupportedException>(() => importer.Open(mixed));
    }

    [Fact]
    public void MultiViewModels_TakeUpToFourViews_AndTheDenoiserIsBuiltPerViewCount()
    {
        string folder = Write("hunyuan3d-dit-v2-mv", Config(turbo: false).Replace("type: DinoImageEncoder", "type: DinoImageEncoderMV", StringComparison.Ordinal), turbo: false);
        using var file = Opened(new Hunyuan3DImporter().Open(folder));
        Assert.Equal(4, file.Source.Arch<int>("view_count"));
        var adapter = new Hunyuan3DAdapter();
        var sources = new ModelSourceSet { Primary = file.Source };
        var one = adapter.Build(sources, new AdapterOptions());
        Assert.Equal(4, one.Description!.Component(ModelComponentRoles.FeatureExtractor).Config[ShapeDiffusionGraphs.ViewCountKey].GetInt32());
        Assert.Equal(new Shape(5, Image), one.Graphs[ShapeDiffusionGraphs.Condition].Outputs[ShapeDiffusionGraphs.Context].Shape);
        Assert.Equal(new Shape(5, Image), Context(one));
        var three = adapter.Build(sources, new AdapterOptions { Dimensions = new Dictionary<string, long> { [ShapeDiffusionGraphs.ViewsDimension] = 3 } });
        Assert.Equal(new Shape(15, Image), Context(three));
        Assert.Throws<ArgumentOutOfRangeException>(() => adapter.Build(sources, new AdapterOptions { Dimensions = new Dictionary<string, long> { [ShapeDiffusionGraphs.ViewsDimension] = 5 } }));

        // Single-image models take one view.
        using var single = Opened(new Hunyuan3DImporter().Open(Write("single", Config(turbo: false), turbo: false)));
        Assert.Equal(1, single.Source.Arch<int>("view_count"));
        Assert.Throws<ArgumentOutOfRangeException>(() => adapter.Build(new ModelSourceSet { Primary = single.Source },
            new AdapterOptions { Dimensions = new Dictionary<string, long> { [ShapeDiffusionGraphs.ViewsDimension] = 2 } }));
    }

    [Fact]
    public void Plain21_FusesTheProjections_StacksTheExperts_AndBuildsTheGraphs()
    {
        string folder = WritePlain("hunyuan3d-dit-v2-1");
        using var file = Opened(new Hunyuan3DImporter().Open(folder));
        var source = file.Source;
        Assert.Equal("plain", source.Arch<string>("dit.type"));
        Assert.Equal(5, source.Arch<int>("dit.layer_count"));
        Assert.Equal(4, source.Arch<int>("dit.expert_count"));
        Assert.Equal(2, source.Arch<int>("dit.experts_used"));
        Assert.Equal("gelu", source.Arch<string>("image.mlp"));
        // The YAML alias *num_latents resolves to the anchored value.
        Assert.Equal(Latents, source.Arch<int>("vae.latent_count"));
        Assert.Equal(new Shape(3 * Dit, Dit), source.Weights["dit.blocks.0.attn1.qkv.weight"].Shape);
        Assert.Equal(new Shape(2 * Dit, Image), source.Weights["dit.blocks.0.attn2.kv.weight"].Shape);
        Assert.Equal(new Shape(Dit, Dit), source.Weights["dit.blocks.0.attn2.to_q.weight"].Shape);
        Assert.Equal(new Shape(4, 4 * Dit, Dit), source.Weights["dit.blocks.3.moe.experts.up.weight"].Shape);
        Assert.Equal(new Shape(4, Dit, 4 * Dit), source.Weights["dit.blocks.4.moe.experts.down.weight"].Shape);
        Assert.Equal(new Shape(4, 4 * Dit), source.Weights["dit.blocks.4.moe.experts.up.bias"].Shape);
        Assert.Equal(new Shape(4, Dit), source.Weights["dit.blocks.4.moe.router.weight"].Shape);
        Assert.True(source.Weights.ContainsKey("dit.blocks.3.moe.shared_mlp.fc2.bias"));
        Assert.DoesNotContain(source.Weights.Keys, k => k.Contains(".to_k.", StringComparison.Ordinal) || k.Contains("experts.0", StringComparison.Ordinal));
        Assert.True(source.Weights.ContainsKey("image.layers.0.mlp.in.weight"));

        // The fused rows are the parts in order: q, k, v.
        var raw = SafetensorsFile.Open(Path.Combine(folder, "model.fp16.safetensors"));
        using (raw)
        {
            var qkv = source.Weights["dit.blocks.1.attn1.qkv.weight"].ReadArray();
            int part = Dit * Dit * 2;
            foreach (var (name, index) in new[] { ("to_q", 0), ("to_k", 1), ("to_v", 2) })
            {
                var expected = raw.Tensors[$"model.blocks.1.attn1.{name}.weight"].ToWeightInfo().ReadArray();
                Assert.True(qkv.AsSpan(index * part, part).SequenceEqual(expected), name);
            }

            var up = source.Weights["dit.blocks.4.moe.experts.up.weight"].ReadArray();
            var third = raw.Tensors["model.blocks.4.moe.experts.2.net.0.proj.weight"].ToWeightInfo().ReadArray();
            Assert.True(up.AsSpan(2 * third.Length, third.Length).SequenceEqual(third));
        }

        var definition = new Hunyuan3DAdapter().Build(new ModelSourceSet { Primary = source }, new AdapterOptions());
        var denoise = definition.Graphs[ShapeDiffusionGraphs.Denoise];
        Assert.Equal(new Shape(Latents, 8), denoise.Outputs[ShapeDiffusionGraphs.Velocity].Shape);
        Assert.Equal(new Shape(5, Image), Context(definition));
        Assert.DoesNotContain(denoise.Inputs, v => v.Input!.Name == ShapeDiffusionGraphs.Guidance);
        Assert.Contains(denoise.Nodes, n => n.Op.Name == "MatMulId");
    }

    private static Shape Context(ModelDefinition definition)
        => definition.Graphs[ShapeDiffusionGraphs.Denoise].Inputs.First(v => v.Input!.Name == ShapeDiffusionGraphs.Context).Shape;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MapsTheWeights_AndTheAdapterBuildsTheGraphs(bool turbo)
    {
        string folder = Write("model", Config(turbo), turbo);
        using var file = Opened(new Hunyuan3DImporter().Open(folder));
        var source = file.Source;
        Assert.Equal("hunyuan3d", source.Architecture);
        Assert.Equal(new Shape(Image, 3 * 14 * 14), source.Weights["image.patch_embed.weight"].Shape);
        // The turbo models run the encoder above its position table's size.
        var positions = source.Weights["image.position_embedding"];
        Assert.Equal(new Shape(turbo ? 10 : 5, Image), positions.Shape);
        Assert.Equal(positions.ByteSize, positions.ReadArray().Length);
        Assert.Equal(turbo ? 42 : 28, source.Arch<int>("image_size"));
        Assert.Equal(DataType.F16, source.Weights["dit.latent_in.weight"].Type);
        Assert.Equal(DataType.F32, source.Weights["dit.latent_in.bias"].Type);
        Assert.Equal(DataType.F32, source.Weights["image.cls_token"].Type);
        Assert.DoesNotContain(source.Weights.Keys, k => k.StartsWith("vae.encoder", StringComparison.Ordinal) || k.StartsWith("vae.pre_kl", StringComparison.Ordinal));
        Assert.Equal(turbo ? 5 : 50, source.Arch<int>("steps"));
        Assert.Equal(1e-6f, source.Arch<float>("image.eps"));
        Assert.Equal(0.85f, source.Arch<float>("foreground_ratio"));
        Assert.False(source.Arch("vae.include_pi", true));

        var definition = new Hunyuan3DAdapter().Build(new ModelSourceSet { Primary = source }, new AdapterOptions());
        Assert.Equal(ModelKinds.ThreeDGeneration, definition.Description!.Kind);
        var denoise = definition.Graphs[ShapeDiffusionGraphs.Denoise];
        Assert.Equal(new Shape(Latents, 8), denoise.Outputs[ShapeDiffusionGraphs.Velocity].Shape);
        Assert.Equal(turbo, denoise.Inputs.Any(v => v.Input!.Name == ShapeDiffusionGraphs.Guidance));
        int geometryWidth = turbo ? Vae / 4 : Vae;
        Assert.Equal(new Shape(Latents, geometryWidth / 16, 16), definition.Graphs[ShapeDiffusionGraphs.Decode].Outputs[ShapeDiffusionGraphs.Keys].Shape);
        Assert.Equal(new Shape(Hunyuan3DAdapter.PointRows, 1), definition.Graphs[ShapeDiffusionGraphs.Query].Outputs[ShapeDiffusionGraphs.Field].Shape);
    }

    /// <summary>The released pickle checkpoint imports to the same weights as the safetensors file beside it (skipped without both files).</summary>
    [Fact]
    public void PickleCheckpointImportsLikeSafetensors()
    {
        string folder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/3d/Hunyuan3D-2mini/hunyuan3d-dit-v2-mini");
        string pickle = Path.Combine(folder, "model.fp16.ckpt");
        string safetensors = Path.Combine(folder, "model.fp16.safetensors");
        if (!File.Exists(pickle) || !File.Exists(safetensors))
        {
            return;
        }

        var importer = new Hunyuan3DImporter();
        using var expected = Opened(importer.Open(safetensors));
        using var actual = Opened(importer.Open(pickle));
        Assert.Equal(expected.Source.Weights.Keys.Order(StringComparer.Ordinal), actual.Source.Weights.Keys.Order(StringComparer.Ordinal));
        foreach (var (name, weight) in expected.Source.Weights)
        {
            var other = actual.Source.Weights[name];
            Assert.Equal((weight.Type, weight.Shape), (other.Type, other.Shape));
            Assert.True(weight.ReadArray().AsSpan().SequenceEqual(other.ReadArray()), name);
        }
    }

    private static OpenedSource Opened(ModelSource source) => new(source);

    // A 2.1 checkpoint in miniature: 5 blocks (skips into blocks 3 and 4, MoE in blocks 3 and 4 with 4 experts), no biases on q / k / v, a GELU DINOv2.
    private string WritePlain(string name)
    {
        string folder = Path.Combine(_root, name);
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "config.yaml"), PlainConfig());
        var writer = new SafetensorsWriter();
        var random = new Random(2);
        var (add, linear, norm) = Writers(writer, random);
        linear("model.x_embedder", Dit, 8, true);
        linear("model.t_embedder.mlp.0", 4 * Dit, Dit, true);
        linear("model.t_embedder.mlp.2", Dit, 4 * Dit, true);
        for (int i = 0; i < 5; i++)
        {
            string p = $"model.blocks.{i}.";
            norm(p + "norm1", Dit);
            norm(p + "norm2", Dit);
            norm(p + "norm3", Dit);
            foreach (string part in new[] { "to_q", "to_k", "to_v" })
            {
                linear(p + "attn1." + part, Dit, Dit, false);
                linear(p + "attn2." + part, Dit, part == "to_q" ? Dit : Image, false);
            }

            foreach (string attention in new[] { "attn1", "attn2" })
            {
                add(p + attention + ".q_norm.weight", [Dit / 2]);
                add(p + attention + ".k_norm.weight", [Dit / 2]);
                linear(p + attention + ".out_proj", Dit, Dit, true);
            }

            if (i > 2)
            {
                norm(p + "skip_norm", Dit);
                linear(p + "skip_linear", Dit, 2 * Dit, true);
                add(p + "moe.gate.weight", [4, Dit]);
                for (int e = 0; e < 4; e++)
                {
                    linear($"{p}moe.experts.{e}.net.0.proj", 4 * Dit, Dit, true);
                    linear($"{p}moe.experts.{e}.net.2", Dit, 4 * Dit, true);
                }

                linear(p + "moe.shared_experts.net.0.proj", 4 * Dit, Dit, true);
                linear(p + "moe.shared_experts.net.2", Dit, 4 * Dit, true);
            }
            else
            {
                linear(p + "mlp.fc1", 4 * Dit, Dit, true);
                linear(p + "mlp.fc2", Dit, 4 * Dit, true);
            }
        }

        norm("model.final_layer.norm_final", Dit);
        linear("model.final_layer.linear", 8, Dit, true);
        AddVaeAndImageEncoder(add, linear, norm, turbo: false, swiglu: false);
        writer.Write(Path.Combine(folder, "model.fp16.safetensors"));
        return folder;
    }

    private static (Action<string, long[]> Add, Action<string, long, long, bool> Linear, Action<string, long> Norm) Writers(SafetensorsWriter writer, Random random)
    {
        void Add(string key, long[] shape)
        {
            long count = shape.Aggregate(1L, (a, b) => a * b);
            writer.Add(key, "F16", shape, [.. Enumerable.Range(0, (int)count).SelectMany(_ => BitConverter.GetBytes((Half)(random.NextSingle() - 0.5f)))]);
        }

        void Linear(string key, long outputs, long inputs, bool bias)
        {
            Add(key + ".weight", [outputs, inputs]);
            if (bias)
            {
                Add(key + ".bias", [outputs]);
            }
        }

        void Norm(string key, long width)
        {
            Add(key + ".weight", [width]);
            Add(key + ".bias", [width]);
        }

        return (Add, Linear, Norm);
    }

    private string Write(string name, string config, bool turbo)
    {
        string folder = Path.Combine(_root, name);
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "config.yaml"), config);
        var writer = new SafetensorsWriter();
        var (add, linear, norm) = Writers(writer, new Random(1));
        void Add(string key, params long[] shape) => add(key, shape);
        void Linear(string key, long outputs, long inputs, bool bias = true) => linear(key, outputs, inputs, bias);

        Linear("model.latent_in", Dit, 8);
        Linear("model.cond_in", Dit, Image);
        foreach (string embedder in turbo ? new[] { "time_in", "guidance_in" } : ["time_in"])
        {
            Linear($"model.{embedder}.in_layer", Dit, 256);
            Linear($"model.{embedder}.out_layer", Dit, Dit);
        }

        foreach (string stream in new[] { "img", "txt" })
        {
            string p = $"model.double_blocks.0.{stream}_";
            Linear(p + "mod.lin", 6 * Dit, Dit);
            Linear(p + "attn.qkv", 3 * Dit, Dit);
            Linear(p + "attn.proj", Dit, Dit);
            Add(p + "attn.norm.query_norm.scale", Dit / 2);
            Add(p + "attn.norm.key_norm.scale", Dit / 2);
            Linear(p + "mlp.0", 4 * Dit, Dit);
            Linear(p + "mlp.2", Dit, 4 * Dit);
        }

        for (int i = 0; i < 2; i++)
        {
            string p = $"model.single_blocks.{i}.";
            Linear(p + "linear1", 7 * Dit, Dit);
            Linear(p + "linear2", Dit, 5 * Dit);
            Add(p + "norm.query_norm.scale", Dit / 2);
            Add(p + "norm.key_norm.scale", Dit / 2);
            Linear(p + "modulation.lin", 3 * Dit, Dit);
        }

        Linear("model.final_layer.linear", 8, Dit);
        Linear("model.final_layer.adaLN_modulation.1", 2 * Dit, Dit);
        AddVaeAndImageEncoder(add, linear, norm, turbo, swiglu: true);
        writer.Write(Path.Combine(folder, "model.fp16.safetensors"));
        return folder;
    }

    private static void AddVaeAndImageEncoder(Action<string, long[]> add, Action<string, long, long, bool> linear, Action<string, long> norm, bool turbo, bool swiglu)
    {
        void Add(string key, params long[] shape) => add(key, shape);
        void Linear(string key, long outputs, long inputs, bool bias = true) => linear(key, outputs, inputs, bias);
        void Norm(string key, long width) => norm(key, width);

        Linear("vae.pre_kl", 16, Vae);
        Linear("vae.encoder.input_proj", Vae, 54);
        Linear("vae.post_kl", Vae, 8);
        const string B = "vae.transformer.resblocks.0.";
        Linear(B + "attn.c_qkv", 3 * Vae, Vae, bias: false);
        Linear(B + "attn.c_proj", Vae, Vae);
        Norm(B + "attn.attention.q_norm", 16);
        Norm(B + "attn.attention.k_norm", 16);
        Norm(B + "ln_1", Vae);
        Norm(B + "ln_2", Vae);
        Linear(B + "mlp.c_fc", 4 * Vae, Vae);
        Linear(B + "mlp.c_proj", Vae, 4 * Vae);

        // The turbo VAEs' geometry decoder: a quarter of the width, no closing norm and hence no query / key norms.
        int g = turbo ? Vae / 4 : Vae;
        const string G = "vae.geo_decoder.";
        const string X = G + "cross_attn_decoder.";
        Linear(G + "query_proj", g, 51);
        if (turbo)
        {
            Linear(G + "latents_proj", g, Vae);
        }
        else
        {
            Norm(G + "ln_post", g);
            Norm(X + "attn.attention.q_norm", 16);
            Norm(X + "attn.attention.k_norm", 16);
        }

        Linear(X + "attn.c_q", g, g, bias: false);
        Linear(X + "attn.c_kv", 2 * g, g, bias: false);
        Linear(X + "attn.c_proj", g, g);
        Norm(X + "ln_1", g);
        Norm(X + "ln_2", g);
        Norm(X + "ln_3", g);
        Linear(X + "mlp.c_fc", 4 * g, g);
        Linear(X + "mlp.c_proj", g, 4 * g);
        Linear(G + "output_proj", 1, g);

        const string C = "conditioner.main_image_encoder.model.";
        Add(C + "embeddings.cls_token", 1, 1, Image);
        Add(C + "embeddings.mask_token", 1, Image);
        Add(C + "embeddings.position_embeddings", 1, 5, Image);
        Add(C + "embeddings.patch_embeddings.projection.weight", Image, 3, 14, 14);
        Add(C + "embeddings.patch_embeddings.projection.bias", Image);
        const string L = C + "encoder.layer.0.";
        Norm(L + "norm1", Image);
        Norm(L + "norm2", Image);
        foreach (string part in new[] { "attention.attention.query", "attention.attention.key", "attention.attention.value", "attention.output.dense" })
        {
            Linear(L + part, Image, Image);
        }

        Add(L + "layer_scale1.lambda1", Image);
        Add(L + "layer_scale2.lambda1", Image);
        if (swiglu)
        {
            Linear(L + "mlp.weights_in", 128, Image);
            Linear(L + "mlp.weights_out", Image, 64);
        }
        else
        {
            Linear(L + "mlp.fc1", 4 * Image, Image);
            Linear(L + "mlp.fc2", Image, 4 * Image);
        }

        Norm(C + "layernorm", Image);
    }

    // 2.1's configuration (anchors and aliases as released).
    private static string PlainConfig() => $"""
        model:
          target: hy3dshape.models.denoisers.hunyuandit.HunYuanDiTPlain
          params:
            input_size: &num_latents {Latents}
            in_channels: 8
            hidden_size: {Dit}
            context_dim: {Image}
            depth: 5
            num_heads: 2
            qk_norm: true
            text_len: 5
            with_decoupled_ca: false
            use_attention_pooling: false
            qk_norm_type: 'rms'
            qkv_bias: false
            use_pos_emb: false
            num_moe_layers: 2
            num_experts: 4
            moe_top_k: 2

        vae:
          target: hy3dshape.models.autoencoders.ShapeVAE
          params:
            num_latents: *num_latents
            embed_dim: 8
            num_freqs: 8
            include_pi: false
            heads: 4
            scale_factor: 1.0039506158752403
            geo_decoder_ln_post: true

        conditioner:
          target: hy3dshape.models.conditioner.SingleImageEncoder
          params:
            main_image_encoder:
                type: DinoImageEncoder # dino large
                kwargs:
                    config:
                      hidden_act: gelu
                      image_size: 28
                      layer_norm_eps: 1.e-6
                      num_attention_heads: 2
                      use_swiglu_ffn: false
                    image_size: 28
                    use_cls_token: true

        scheduler:
          target: hy3dshape.schedulers.FlowMatchEulerDiscreteScheduler
          params:
            num_train_timesteps: 1000

        image_processor:
          target: hy3dshape.preprocessors.ImageProcessorV2
          params:
            size: 512
            border_ratio: 0.15
        """;

    private static string Config(bool turbo) => $"""
        model:
          target: hy3dgen.shapegen.models.Hunyuan3DDiT
          params:
            in_channels: 8
            num_heads: 2
            guidance_embed: {(turbo ? "true" : "false")}

        vae:
          target: hy3dgen.shapegen.models.ShapeVAE
          params:
            num_latents: {Latents}
            num_freqs: 8
            include_pi: false
            heads: 4
            scale_factor: 1.0188137142395404

        conditioner:
          target: hy3dgen.shapegen.models.SingleImageEncoder
          params:
            main_image_encoder:
              type: DinoImageEncoder # dino giant
              kwargs:
                config:
                  image_size: 28
                  layer_norm_eps: 1.e-6
                  num_attention_heads: 2
                image_size: {(turbo ? 42 : 28)}

        scheduler:
          target: hy3dgen.shapegen.schedulers.{(turbo ? "ConsistencyFlowMatchEulerDiscreteScheduler" : "FlowMatchEulerDiscreteScheduler")}
          params:
            num_train_timesteps: 1000
            pcm_timesteps: 100

        image_processor:
          target: hy3dgen.shapegen.preprocessors.ImageProcessorV2
          params:
            size: 512
            border_ratio: 0.15
        """;

    private sealed class OpenedSource(ModelSource source) : IDisposable
    {
        public ModelSource Source { get; } = source;

        public void Dispose()
        {
            foreach (var resource in Source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }
}
