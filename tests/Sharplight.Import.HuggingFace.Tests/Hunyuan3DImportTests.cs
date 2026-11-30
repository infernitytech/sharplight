using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.ThreeD;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// Hunyuan3D checkpoints in miniature (random weights, the released tensor names and layouts): the paths the importer opens, what it maps, and that the
/// adapter builds every graph from it, the turbo models' narrow geometry decoder and guidance embedding included.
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
        Assert.False(importer.CanOpen(Write("plain", Config(turbo: false).Replace("Hunyuan3DDiT", "HunYuanDiTPlain", StringComparison.Ordinal), turbo: false)));
        string views = Write("views", Config(turbo: false).Replace("DinoImageEncoder", "DinoImageEncoderMV", StringComparison.Ordinal), turbo: false);
        Assert.Throws<NotSupportedException>(() => importer.Open(views));
    }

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
        Assert.Equal(positions.ByteSize, positions.ReadAll().Length);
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
            Assert.True(weight.ReadAll().AsSpan().SequenceEqual(other.ReadAll()), name);
        }
    }

    private static OpenedSource Opened(ModelSource source) => new(source);

    private string Write(string name, string config, bool turbo)
    {
        string folder = Path.Combine(_root, name);
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "config.yaml"), config);
        var writer = new SafetensorsWriter();
        var random = new Random(1);
        void Add(string key, params long[] shape)
        {
            long count = shape.Aggregate(1L, (a, b) => a * b);
            writer.Add(key, "F16", shape, [.. Enumerable.Range(0, (int)count).SelectMany(_ => BitConverter.GetBytes((Half)(random.NextSingle() - 0.5f)))]);
        }

        void Linear(string key, long outputs, long inputs, bool bias = true)
        {
            Add(key + ".weight", outputs, inputs);
            if (bias)
            {
                Add(key + ".bias", outputs);
            }
        }

        void Norm(string key, long width)
        {
            Add(key + ".weight", width);
            Add(key + ".bias", width);
        }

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
        Linear(L + "mlp.weights_in", 128, Image);
        Linear(L + "mlp.weights_out", Image, 64);
        Norm(C + "layernorm", Image);
        writer.Write(Path.Combine(folder, "model.fp16.safetensors"));
        return folder;
    }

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
