using System.Collections;
using Sharplight.Import.Gguf;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// Mistral Large 4's DSpark drafter in Mistral's native form (#814): <c>params.json</c> with <c>mtp.dspark</c> and the <c>mtp_dspark.*</c> tensors of
/// <c>consolidated*.safetensors</c>, read by <see cref="HuggingFaceImporter"/> into the canonical <c>dflash</c> description of llama.cpp's
/// <c>--dspark</c> GGUF.
/// </summary>
public sealed class MistralDsparkDrafterImportTests : IDisposable
{
    private const int Hidden = 32;
    private const int Heads = 2;
    private const int Latent = 8;
    private const int Nope = 4;
    private const int Rope = 4;
    private const int Value = 6;
    private const int Ffn = 40;
    private const int Vocab = 48;
    private const int Rank = 4;
    private const int Taps = 3;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "sharplight-mistral-dspark-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    private static string Params(string headType = "rnn", bool applyScale = false) => $$"""
        {
          "dim": {{Hidden}}, "n_layers": 6, "head_dim": 8, "hidden_dim": {{Ffn}}, "n_heads": {{Heads}}, "n_kv_heads": {{Heads}}, "rope_theta": 10000.0,
          "norm_eps": 1e-05, "vocab_size": {{Vocab}}, "tied_embeddings": false, "max_position_embeddings": 1048576, "ragged_attention": null,
          "nope": "rope,rope,rope,nope", "softmax_tanh_gating": 30.0, "llama_4_scaling": null, "q_lora_rank": null, "qk_rope_head_dim": {{Rope}},
          "qk_nope_head_dim": {{Nope}}, "kv_lora_rank": {{Latent}}, "v_head_dim": {{Value}}, "lerope": true,
          "quantization": { "qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qscheme_weight": "BLOCK", "block_size_out": 128, "block_size_in": 128 },
          "yarn": { "original_max_position_embeddings": 512, "factor": 2048, "apply_scale": {{(applyScale ? "true" : "false")}}, "beta": 32, "alpha": 1 },
          "mtp": {
            "n_layers": 2, "depth": 3, "ragged_attention": "2048,2048", "target_activation_layers": "1,3,5", "norm_strategy": "eagle",
            "dspark": { "markov_rank": {{Rank}}, "head_type": "{{headType}}", "draft_input": "position_specific" }
          }
        }
        """;

    private static float[] Ramp(int n, float scale = 1f / 64) => [.. Enumerable.Range(0, n).Select(i => (i % 97 - 48) * scale)];

    /// <summary>
    /// A Mistral release folder: config.json (the target's), params.json, the target's consolidated shard (absent here, as when only the drafter's
    /// shard was downloaded) and the drafter's shard (with one target tensor beside it), indexed by consolidated.safetensors.index.json.
    /// </summary>
    private void WriteRelease(string headType = "rnn", bool withConfig = true, bool applyScale = false)
    {
        Directory.CreateDirectory(_dir);
        File.WriteAllText(Path.Combine(_dir, "params.json"), Params(headType, applyScale));
        if (withConfig)
        {
            File.WriteAllText(Path.Combine(_dir, "config.json"), """{ "architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4" }""");
        }

        const string P = "mtp_dspark.";
        var w = new SafetensorsWriter()
            .AddBF16("norm.weight", [Hidden], Ramp(Hidden))
            .AddBF16(P + "backbone.target_projection.weight", [Hidden, Taps * Hidden], Ramp(Taps * Hidden * Hidden))
            .AddBF16(P + "backbone.target_norm.weight", [Hidden], Ramp(Hidden))
            .AddBF16(P + "backbone.final_norm.weight", [Hidden], Ramp(Hidden))
            .AddBF16(P + "backbone.mask_embedding", [2, Hidden], Ramp(2 * Hidden))
            .AddBF16(P + "autoregressive_head.embedding.weight", [Vocab, Rank], Ramp(Vocab * Rank))
            .AddBF16(P + "autoregressive_head.output.weight", [Vocab, Rank], Ramp(Vocab * Rank))
            .AddBF16(P + "autoregressive_head.joint_proj.weight", [3 * Rank, Hidden + 2 * Rank], Ramp(3 * Rank * (Hidden + 2 * Rank)))
            .AddBF16(P + "autoregressive_head.joint_proj.bias", [3 * Rank], Ramp(3 * Rank));
        for (int il = 0; il < 2; il++)
        {
            string p = $"{P}backbone.layers.{il}.";
            w.AddBF16(p + "attention_norm.weight", [Hidden], Ramp(Hidden))
                .AddBF16(p + "attention.wq.weight", [Heads * (Nope + Rope), Hidden], Ramp(Heads * (Nope + Rope) * Hidden))
                .AddBF16(p + "attention.wkv_a_with_mqa.weight", [Latent + Rope, Hidden], Ramp((Latent + Rope) * Hidden))
                .AddBF16(p + "attention.kv_a_norm.weight", [Latent], Ramp(Latent))
                // wkv_b holds its flat index (exact in bf16 below 256).
                .AddBF16(p + "attention.wkv_b.weight", [Heads * (Nope + Value), Latent],
                    [.. Enumerable.Range(0, Heads * (Nope + Value) * Latent).Select(i => (float)i)])
                .AddBF16(p + "attention.wo.weight", [Hidden, Heads * Value], Ramp(Heads * Value * Hidden))
                .AddBF16(p + "ffn_norm.weight", [Hidden], Ramp(Hidden))
                .AddBF16(p + "feed_forward.w1.weight", [Ffn, Hidden], Ramp(Ffn * Hidden))
                .AddBF16(p + "feed_forward.w2.weight", [Hidden, Ffn], Ramp(Ffn * Hidden))
                .AddBF16(p + "feed_forward.w3.weight", [Ffn, Hidden], Ramp(Ffn * Hidden));
        }

        w.Write(Path.Combine(_dir, "consolidated-00002-of-00002.safetensors"));
        var map = new Dictionary<string, string> { ["layers.0.attention.wq.weight"] = "consolidated-00001-of-00002.safetensors", ["norm.weight"] = "consolidated-00002-of-00002.safetensors" };
        foreach (var name in TensorNames())
        {
            map[name] = "consolidated-00002-of-00002.safetensors";
        }

        File.WriteAllText(Path.Combine(_dir, "consolidated.safetensors.index.json"), System.Text.Json.JsonSerializer.Serialize(new { metadata = new { }, weight_map = map }));
    }

    private static IEnumerable<string> TensorNames()
    {
        yield return "mtp_dspark.backbone.target_projection.weight";
        for (int il = 0; il < 2; il++)
        {
            yield return $"mtp_dspark.backbone.layers.{il}.attention.wkv_b.weight";
        }
    }

    /// <summary>The params.json file of a release folder opens as the drafter; the folder itself stays the target.</summary>
    [Fact]
    public void ParamsFile_OfReleaseFolder_ImportsTheDrafter()
    {
        WriteRelease();
        string paramsFile = Path.Combine(_dir, "params.json");
        Assert.True(new HuggingFaceImporter().CanOpen(paramsFile));
        var src = HuggingFaceImporter.Open(paramsFile);
        using var _src = new Owned(src);
        Assert.Equal("dflash", src.Architecture);
        Assert.Equal(Hidden, src.Arch<int>("hidden_size"));
        Assert.Equal(2, src.Arch<int>("layer_count"));
        Assert.Equal(1, src.Arch<int>("kv_head_count"));
        Assert.Equal(Latent + Rope, src.Arch<int>("head_dim"));
        Assert.Equal(Latent, src.Arch<int>("mla.kv_rank"));
        Assert.Equal(Nope + Rope, src.Arch<int>("mla.key_dim"));
        Assert.Equal(Value, src.Arch<int>("mla.value_dim"));
        Assert.Equal("gptj", src.Arch<string>("rope.style"));
        Assert.Equal(Rope, src.Arch<int>("rope.dims"));
        Assert.Equal(2049, src.Arch<int>("sliding_window"));
        Assert.Equal([1, 1], src.Arch<int[]>("sliding_layers"));
        Assert.Equal([2, 4, 6], src.Arch<int[]>("target_layers"));
        Assert.Equal(3, src.Arch<int>("block_size"));
        Assert.Equal(0, src.Arch<int>("mask_token_id"));
        Assert.True(src.Arch("sample_from_anchor", false));
        Assert.Equal(30f, src.Arch<float>("final_logit_softcap"));
        Assert.Equal(1f, src.Arch<float>("rope.attention_scale"));   // apply_scale false: no YaRN magnitude
        Assert.Equal(Rope / 2, src.Weight("rope.freq_factors")!.Shape[0].Fixed);
        Assert.Null(src.Weight("token_embedding.weight"));
        Assert.Null(src.Weight("lm_head.weight"));
        Assert.Equal(DataType.F32, src.Weight("output_norm.weight")!.Type);
        Assert.Equal(DataType.BF16, src.Weight("mask_embedding.weight")!.Type);
        Assert.NotNull(src.Weight("markov.joint.bias"));
        Assert.NotNull(src.Weight("layers.1.mlp.down.weight"));
        Assert.DoesNotContain("norm.weight", src.Weights.Keys);   // the target's tensor beside the drafter's

        // wkv_b holds i at flat index i: head h, key row n, latent column l is (h (nope + v) + n) latent + l.
        var keyUp = src.Weight("layers.0.attention.k_up.weight")!;
        var valueUp = src.Weight("layers.0.attention.v_up.weight")!;
        Assert.Equal(DataType.BF16, keyUp.Type);
        Assert.Equal([(long)Heads, Latent, Nope], keyUp.Shape.Dims.Select(d => d.Fixed));
        Assert.Equal([(long)Heads, Value, Latent], valueUp.Shape.Dims.Select(d => d.Fixed));
        var k = WeightValues.ReadFloats(keyUp);
        var v = WeightValues.ReadFloats(valueUp);
        for (int h = 0; h < Heads; h++)
        {
            for (int l = 0; l < Latent; l++)
            {
                for (int n = 0; n < Nope; n++)
                {
                    Assert.Equal((float)(((h * (Nope + Value)) + n) * Latent) + l, k[(((h * Latent) + l) * Nope) + n]);
                }

                for (int r = 0; r < Value; r++)
                {
                    Assert.Equal((float)(((h * (Nope + Value)) + Nope + r) * Latent) + l, v[(((h * Value) + r) * Latent) + l]);
                }
            }
        }
    }

    /// <summary>A folder with params.json and the drafter's shard but no config.json is the drafter; apply_scale true gives YaRN's magnitude.</summary>
    [Fact]
    public void FolderWithoutConfig_ImportsTheDrafter()
    {
        WriteRelease(withConfig: false, applyScale: true);
        Assert.True(new HuggingFaceImporter().CanOpen(_dir));
        var src = HuggingFaceImporter.Open(_dir);
        using var _src = new Owned(src);
        Assert.Equal("dflash", src.Architecture);
        Assert.Equal((float)(0.1 * Math.Log(2048) + 1), src.Arch<float>("rope.attention_scale"));
    }

    /// <summary>
    /// The release folder itself is its config.json checkpoint, the target (#877: <c>mistral_large4</c>), not the drafter: here it asks for the target's
    /// shard, which is absent.
    /// </summary>
    [Fact]
    public void ReleaseFolder_IsTheTarget()
    {
        WriteRelease();
        var e = Assert.Throws<FileNotFoundException>(() => new Owned(HuggingFaceImporter.Open(_dir)).Dispose());
        Assert.Contains("consolidated-00001-of-00002.safetensors", e.Message);
    }

    /// <summary>Head types llama.cpp does not run are rejected.</summary>
    [Fact]
    public void GatedHead_IsRejected()
    {
        WriteRelease(headType: "gated");
        var e = Assert.Throws<NotSupportedException>(() => new Owned(HuggingFaceImporter.Open(Path.Combine(_dir, "params.json"))).Dispose());
        Assert.Contains("gated", e.Message);
    }

    /// <summary>
    /// A Mistral repository with both exports (model-*.safetensors + model.safetensors.index.json, consolidated-*.safetensors + its own index, which
    /// sorts first) is read as its transformers checkpoint.
    /// </summary>
    [Fact]
    public void TransformersShards_WinOverConsolidated()
    {
        Directory.CreateDirectory(_dir);
        new SafetensorsWriter().AddF32("model.norm.weight", [2], [1f, 2f]).Write(Path.Combine(_dir, "model-00001-of-00001.safetensors"));
        new SafetensorsWriter().AddF32("norm.weight", [2], [1f, 2f]).Write(Path.Combine(_dir, "consolidated-00001-of-00001.safetensors"));
        File.WriteAllText(Path.Combine(_dir, "model.safetensors.index.json"), """{ "weight_map": { "model.norm.weight": "model-00001-of-00001.safetensors" } }""");
        File.WriteAllText(Path.Combine(_dir, "consolidated.safetensors.index.json"), """{ "weight_map": { "norm.weight": "consolidated-00001-of-00001.safetensors" } }""");
        using var checkpoint = SafetensorsCheckpoint.Open(_dir);
        Assert.Equal(["model.norm.weight"], checkpoint.Tensors.Keys);
        using var consolidated = SafetensorsCheckpoint.OpenConsolidated(_dir, _ => true);
        Assert.Equal(["norm.weight"], consolidated.Tensors.Keys);
    }

    /// <summary>
    /// The tiny drafter of <c>mk_tiny_dspark_mistral_format.py</c> imports into the canonical description of llama.cpp's own conversion of the same
    /// folder (<c>convert_hf_to_gguf.py --mistral-format --dspark</c>, yarn.apply_scale false), and the apply_scale-true copy into that of the
    /// hand-written GGUF of <c>DSPARK_VARIANT=mistral4 mk_tiny_dspark.py</c> (#740): the same <c>dflash.*</c> hyper-parameters and the same weights,
    /// bit for bit. The third row is speculators' YaRN drafter for Mistral Small 4 (shanjiaz/dspark-mistral-small-119b, #878: <c>DSparkDraftModel</c>,
    /// qwen3 <c>transformer_layer_config</c> with five sliding layers and YaRN factor 128, full vocabulary) from
    /// <c>mk_tiny_dspark_speculators_yarn.py</c> and llama.cpp's <c>DSparkModel</c> conversion of it.
    /// </summary>
    [Theory]
    [InlineData("tiny-random-dspark-mistral4-native-noscale", "tiny-random-dspark-mistral4-native-noscale-f32.gguf")]
    [InlineData("tiny-random-dspark-mistral4-native", "tiny-random-dspark-mistral4-f32.gguf")]
    [InlineData("tiny-random-dspark-speculators-yarn", "tiny-random-dspark-speculators-yarn-f32.gguf")]
    public void TinyDrafter_MatchesItsGguf(string folder, string ggufFile)
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string dir = Path.Combine(home, "models/hf", folder);
        string gguf = Path.Combine(home, "models/gguf", ggufFile);
        Assert.SkipUnless((File.Exists(Path.Combine(dir, "params.json")) || File.Exists(Path.Combine(dir, "config.json"))) && File.Exists(gguf),
            $"{dir} or {gguf} not present (tools/mk_tiny_dspark_mistral_format.py, tools/mk_tiny_dspark_speculators_yarn.py)");
        var hf = HuggingFaceImporter.Open(dir);
        using var _hf = new Owned(hf);
        var gg = GgufImporter.Open(gguf);
        using var _gg = new Owned(gg);
        Assert.Equal(gg.Architecture, hf.Architecture);
        var hm = hf.Metadata.Where(e => e.Key.StartsWith("dflash.", StringComparison.Ordinal)).ToDictionary();
        var gm = gg.Metadata.Where(e => e.Key.StartsWith("dflash.", StringComparison.Ordinal)).ToDictionary();
        Assert.Equal(gm.Keys.Order(), hm.Keys.Order());
        foreach (var (key, value) in gm)
        {
            Assert.True(value is IEnumerable a && hm[key] is IEnumerable b and not string ? a.Cast<object>().SequenceEqual(b.Cast<object>()) : Equals(value, hm[key]),
                $"{key}: gguf {value}, hf {hm[key]}");
        }

        Assert.Equal(gg.Weights.Keys.Order(), hf.Weights.Keys.Order());
        foreach (var (name, g) in gg.Weights)
        {
            var h = hf.Weights[name];
            Assert.Equal(g.Shape.ToString(), h.Shape.ToString());
            Assert.True(WeightValues.ReadFloats(g).AsSpan().SequenceEqual(WeightValues.ReadFloats(h)), $"{name} differs");
        }
    }

    private sealed class Owned(ModelSource source) : IDisposable
    {
        public void Dispose()
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }
}
