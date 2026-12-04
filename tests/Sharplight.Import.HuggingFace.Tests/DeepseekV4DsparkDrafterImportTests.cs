using System.Collections;
using Sharplight.Import.Gguf;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// DeepSeek-V4 / V4.1 DSpark drafters as deepseek-ai releases them (#890): the <c>mtp.N.*</c> stages bundled into the target's checkpoint
/// (DeepSeek-V4-Flash-DSpark, DeepSeek-V4.1-Flash-1017), opened as <c>&lt;target&gt;/mtp.safetensors</c> into the canonical <c>dflash</c>
/// description of llama.cpp's <c>DeepseekV4DSparkModel</c> / <c>DeepseekV41DSparkModel</c> GGUF.
/// </summary>
public sealed class DeepseekV4DsparkDrafterImportTests : IDisposable
{
    private const int Hidden = 32;
    private const int Heads = 2;
    private const int HeadDim = 32;
    private const int QRank = 32;
    private const int Groups = 2;
    private const int ORank = 32;
    private const int Experts = 4;
    private const int Ffe = 32;
    private const int Vocab = 48;
    private const int Rank = 4;
    private const int Streams = 4;
    private const int Mix = (2 + Streams) * Streams;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "sharplight-dsv4-dspark-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    private static float[] Ramp(int n, float scale = 1f / 64) => [.. Enumerable.Range(0, n).Select(i => (i % 97 - 48) * scale)];

    // DeepSeek's own layout: E4M3 matrices with an F8_E8M0 scale per 128 x 128 block, FP4 experts as I8 [N, K/2] with an E8M0 scale per 32 values.
    private static SafetensorsWriter Fp8(SafetensorsWriter w, string stem, int rows, int columns)
        => w.Add(stem + ".weight", "F8_E4M3", [rows, columns], [.. Enumerable.Range(0, rows * columns).Select(i => (byte)(0x30 + i % 16))])
            .Add(stem + ".scale", SafetensorsTensor.E8m0DType, [(rows + 127) / 128, (columns + 127) / 128], [.. Enumerable.Repeat((byte)127, ((rows + 127) / 128) * ((columns + 127) / 128))]);

    private static SafetensorsWriter Fp4(SafetensorsWriter w, string stem, int rows, int columns)
        => w.Add(stem + ".weight", "I8", [rows, columns / 2], [.. Enumerable.Range(0, rows * columns / 2).Select(i => (byte)(i * 37))])
            .Add(stem + ".scale", SafetensorsTensor.E8m0DType, [rows, columns / 32], [.. Enumerable.Repeat((byte)127, rows * columns / 32)]);

    /// <summary>A DeepSeek-V4-Flash-DSpark-shaped release (three stages, FP8 / FP4, one target tensor beside them), V4 or V4.1.</summary>
    private void WriteRelease(bool v41)
    {
        Directory.CreateDirectory(_dir);
        string keys = $$"""
            "hidden_size": {{Hidden}}, "num_attention_heads": {{Heads}}, "num_key_value_heads": 1, "head_dim": {{HeadDim}}, "qk_rope_head_dim": 16,
            "q_lora_rank": {{QRank}}, "o_lora_rank": {{ORank}}, "o_groups": {{Groups}}, "moe_intermediate_size": {{Ffe}}, "num_hidden_layers": 4,
            "n_shared_experts": 1, "norm_topk_prob": true, "routed_scaling_factor": 1.5, "scoring_func": "sqrtsoftplus", "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-06, "rope_theta": 10000, "max_position_embeddings": 4096, "sliding_window": 128, "vocab_size": {{Vocab}},
            "rope_scaling": { "type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 64 },
            "hc_mult": {{Streams}}, "hc_sinkhorn_iters": 20, "hc_eps": 1e-06, "compress_ratios": [0, 0, 4, 128, 0, 0, 0],
            "dspark_block_size": 5, "dspark_noise_token_id": 40, "dspark_markov_rank": {{Rank}}, "dspark_target_layer_ids": [1, 2, 3],
            """;
        string quantization = """ "quantization_config": { "quant_method": "fp8", "fmt": "e4m3", "scale_fmt": "ue8m0", "weight_block_size": [128, 128] } """;
        string config = v41
            ? $$"""
                { "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", {{quantization}},
                  "text_config": { "model_type": "deepseek_v41_text", {{keys}} "n_routed_experts": 16, "num_experts_per_tok": 6,
                  "num_nextn_predict_layers": 3, "dspark_n_routed_experts": {{Experts}}, "dspark_num_experts_per_tok": 2 } }
                """
            : $$"""
                { "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4", "expert_dtype": "fp4", {{quantization}}, {{keys}}
                  "n_routed_experts": {{Experts}}, "num_experts_per_tok": 2, "num_nextn_predict_layers": 1 }
                """;
        File.WriteAllText(Path.Combine(_dir, "config.json"), config);
        var w = new SafetensorsWriter().AddBF16("norm.weight", [Hidden], Ramp(Hidden));
        Fp8(w, "mtp.0.main_proj", Hidden, 3 * Hidden).AddBF16("mtp.0.main_norm.weight", [Hidden], Ramp(Hidden));
        for (int s = 0; s < 3; s++)
        {
            string p = $"mtp.{s}.";
            w.AddBF16(p + "attn_norm.weight", [Hidden], Ramp(Hidden)).AddBF16(p + "ffn_norm.weight", [Hidden], Ramp(Hidden))
                .AddF32(p + "attn.attn_sink", [Heads], Ramp(Heads)).AddBF16(p + "attn.q_norm.weight", [QRank], Ramp(QRank))
                .AddBF16(p + "attn.kv_norm.weight", [HeadDim], Ramp(HeadDim))
                .AddF32(p + "hc_attn_fn", [Mix, Streams * Hidden], Ramp(Mix * Streams * Hidden)).AddF32(p + "hc_attn_base", [Mix], Ramp(Mix))
                .AddF32(p + "hc_attn_scale", [3], Ramp(3)).AddF32(p + "hc_ffn_fn", [Mix, Streams * Hidden], Ramp(Mix * Streams * Hidden))
                .AddF32(p + "hc_ffn_base", [Mix], Ramp(Mix)).AddF32(p + "hc_ffn_scale", [3], Ramp(3))
                .AddBF16(p + "ffn.gate.weight", [Experts, Hidden], Ramp(Experts * Hidden)).AddF32(p + "ffn.gate.bias", [Experts], Ramp(Experts));
            Fp8(w, p + "attn.wq_a", QRank, Hidden);
            Fp8(w, p + "attn.wq_b", Heads * HeadDim, QRank);
            Fp8(w, p + "attn.wkv", HeadDim, Hidden);
            Fp8(w, p + "attn.wo_a", Groups * ORank, Heads * HeadDim / Groups);
            Fp8(w, p + "attn.wo_b", Hidden, Groups * ORank);
            Fp8(w, p + "ffn.shared_experts.w1", Ffe, Hidden);
            Fp8(w, p + "ffn.shared_experts.w2", Hidden, Ffe);
            Fp8(w, p + "ffn.shared_experts.w3", Ffe, Hidden);
            for (int e = 0; e < Experts; e++)
            {
                Fp4(w, $"{p}ffn.experts.{e}.w1", Ffe, Hidden);
                Fp4(w, $"{p}ffn.experts.{e}.w2", Hidden, Ffe);
                Fp4(w, $"{p}ffn.experts.{e}.w3", Ffe, Hidden);
            }

            if (v41)
            {
                w.AddF32(p + "ffn.gate.bias_vl", [Experts], Ramp(Experts));
            }
        }

        w.AddBF16("mtp.2.norm.weight", [Hidden], Ramp(Hidden))
            .AddBF16("mtp.2.markov_head." + (v41 ? "embed" : "markov_w1") + ".weight", [Vocab, Rank], Ramp(Vocab * Rank))
            .AddBF16("mtp.2.markov_head." + (v41 ? "head" : "markov_w2") + ".weight", [Vocab, Rank], Ramp(Vocab * Rank))
            .AddF32("mtp.2.confidence_head.proj.weight", [1, Hidden + Rank], Ramp(Hidden + Rank));
        if (!v41)
        {
            w.AddF32("mtp.2.hc_head_fn", [Streams, Streams * Hidden], Ramp(Streams * Streams * Hidden))
                .AddF32("mtp.2.hc_head_base", [Streams], Ramp(Streams)).AddF32("mtp.2.hc_head_scale", [1], [0.5f]);
        }

        w.Write(Path.Combine(_dir, "model.safetensors"));
    }

    /// <summary>
    /// <c>&lt;release&gt;/mtp.safetensors</c> (no such file) opens the bundled drafter: three stages (V4 counts them from the shards, its
    /// num_nextn_predict_layers is 1), FP8 matrices and MXFP4 expert stacks, grouped output, f32 norms and mixes; the target's tensors are skipped.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BundledRelease_ImportsTheDrafter(bool v41)
    {
        WriteRelease(v41);
        string path = Path.Combine(_dir, "mtp.safetensors");
        Assert.True(new HuggingFaceImporter().CanOpen(path));
        var src = HuggingFaceImporter.Open(path);
        using var _src = new Owned(src);
        Assert.Equal("dflash", src.Architecture);
        Assert.Equal(DeepseekV4DsparkHfMapping.SourceArchitecture, src.Metadata[CanonicalKeys.SourceArchitecture]);
        Assert.Equal(3, src.Arch<int>("layer_count"));
        Assert.Equal(1, src.Arch<int>("kv_head_count"));
        Assert.Equal(HeadDim, src.Arch<int>("head_dim"));
        Assert.Equal(16, src.Arch<int>("rope.dims"));
        Assert.Equal("gptj", src.Arch<string>("rope.style"));
        Assert.Equal(v41 ? [1, 2, 3] : new[] { 2, 3, 4 }, src.Arch<int[]>("target_layers"));
        Assert.Equal(5, src.Arch<int>("block_size"));
        Assert.Equal(40, src.Arch<int>("mask_token_id"));
        Assert.Equal(v41 ? 129 : 128, src.Arch<int>("sliding_window"));
        Assert.Equal(Experts, src.Arch<int>("moe.expert_count"));
        Assert.Equal(2, src.Arch<int>("moe.expert_used_count"));
        Assert.Equal(!v41, src.Arch<bool>("attention.query_norm"));
        Assert.Equal(v41, src.Arch<bool>("hyper_connections.lagged_collapse"));
        Assert.Equal([10f, 10f, 10f], src.Arch<float[]>("moe.swiglu_clamp"));
        Assert.Null(src.Weight("token_embedding.weight"));
        Assert.Null(src.Weight("lm_head.weight"));
        Assert.Null(src.Weight("rope.freq_factors"));
        Assert.DoesNotContain(src.Weights.Keys, k => k.Contains("bias_vl", StringComparison.Ordinal) || k == "norm.weight");
        Assert.Contains(src.Weight("fc.weight")!.Type, (DataType[])[DataType.F8E4M3_B32, DataType.F8E4M3_B128]);   // block size inferred per shape
        Assert.Equal(DataType.F32, src.Weight("context_norm.weight")!.Type);
        Assert.Equal(DataType.F32, src.Weight("output_norm.weight")!.Type);
        Assert.Equal(DataType.F32, src.Weight("layers.2.attention.sinks")!.Type);
        Assert.Equal(DataType.F32, src.Weight("layers.1.attention.q_down_norm.weight")!.Type);
        var experts = src.Weight("layers.2.mlp.experts.down.weight")!;
        Assert.Equal(DataType.MXFP4, experts.Type);
        Assert.Equal(new Shape(Experts, Hidden, Ffe), experts.Shape);
        Assert.Equal(new Shape(Groups, ORank, Heads * HeadDim / Groups), src.Weight("layers.0.attention.o_group.weight")!.Shape);
        Assert.Equal(new Shape(Vocab, Rank), src.Weight("markov.w1.weight")!.Shape);
        Assert.NotNull(src.Weight("markov.w2.weight"));
        Assert.NotNull(src.Weight("confidence.weight"));
        Assert.Equal(!v41, src.Weight("output_hc.fn.weight") is not null);
        Assert.NotNull(src.Weight("layers.1.mlp_hc.base"));
        Assert.NotNull(src.Weight("layers.1.mlp.shared.up.weight"));
    }

    /// <summary>
    /// The tiny drafters of <c>DSPARK_VARIANT=dsv4|dsv41 mk_tiny_dspark.py</c> (#813 / #888), written in deepseek-ai's bundled form by
    /// <c>mk_tiny_dspark_dsv4_hf.py</c>, import into the canonical description of their GGUFs: the same <c>dflash.*</c> hyper-parameters and the
    /// same weights, bit for bit.
    /// </summary>
    [Theory]
    [InlineData("tiny-random-dspark-dsv4", "tiny-random-dspark-dsv4-f32.gguf")]
    [InlineData("tiny-random-dspark-dsv41", "tiny-random-dspark-dsv41-f32.gguf")]
    public void TinyDrafter_MatchesItsGguf(string folder, string ggufFile)
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string dir = Path.Combine(home, "models/hf", folder);
        string gguf = Path.Combine(home, "models/gguf", ggufFile);
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "config.json")) && File.Exists(gguf),
            $"{dir} or {gguf} not present (tools/mk_tiny_dspark_dsv4_hf.py)");
        var hf = HuggingFaceImporter.Open(Path.Combine(dir, "mtp.safetensors"));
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
