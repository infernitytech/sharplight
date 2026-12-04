using Sharplight.Architectures;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// DSpark drafters in transformers form (#558) at tiny sizes: deepseek-ai's <c>Qwen3DSparkModel</c> (dspark_qwen3_8b_block7: root config,
/// anchor sampling, vanilla Markov head, confidence head, a full-vocabulary LM head that is the target's) and speculators'
/// <c>DSparkDraftModel</c> (mgoin/Qwen3-8B-speculator.dspark: <c>transformer_layer_config</c>, <c>aux_hidden_state_layer_ids</c>, a reduced
/// vocabulary with <c>d2t</c> offsets, no anchor sampling).
/// </summary>
public sealed class DsparkDrafterImportTests : IDisposable
{
    private const int Hidden = 32;
    private const int Heads = 4;
    private const int KvHeads = 2;
    private const int HeadDim = 8;
    private const int Ffn = 48;
    private const int Vocab = 64;
    private const int DraftVocab = 16;
    private const int Rank = 4;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "sharplight-dspark-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    private const string LayerConfig = """
        "head_dim": 8, "hidden_act": "silu", "hidden_size": 32, "intermediate_size": 48, "layer_types": ["full_attention"],
        "max_position_embeddings": 4096, "num_attention_heads": 4, "num_hidden_layers": 1, "num_key_value_heads": 2, "rms_norm_eps": 1e-06,
        "rope_theta": 1000000, "vocab_size": 64
        """;

    private const string DeepseekConfig = $$"""
        {
          "architectures": ["Qwen3DSparkModel"], "model_type": "qwen3", "block_size": 7, "confidence_head_with_markov": true,
          "enable_confidence_head": true, "markov_head_type": "vanilla", "markov_rank": 4, "mask_token_id": 60, "num_target_layers": 36,
          "target_layer_ids": [1, 9, 17], "tie_word_embeddings": false,
          {{LayerConfig}}
        }
        """;

    private const string SpeculatorsConfig = $$"""
        {
          "architectures": ["DSparkDraftModel"], "aux_hidden_state_layer_ids": [2, 10, 18], "block_size": 8, "draft_vocab_size": 16,
          "markov_head_type": "vanilla", "markov_rank": 4, "mask_token_id": 60, "speculators_model_type": "dspark",
          "transformer_layer_config": { "model_type": "qwen3", {{LayerConfig}} }
        }
        """;

    private void Write(string config, bool reduced)
    {
        Directory.CreateDirectory(_dir);
        File.WriteAllText(Path.Combine(_dir, "config.json"), config);
        int head = reduced ? DraftVocab : Vocab;
        var w = new SafetensorsWriter()
            .AddBF16("embed_tokens.weight", [Vocab, Hidden], new float[Vocab * Hidden])
            .AddBF16("lm_head.weight", [head, Hidden], new float[head * Hidden])
            .AddBF16("fc.weight", [Hidden, 3 * Hidden], new float[3 * Hidden * Hidden])
            .AddBF16("hidden_norm.weight", [Hidden], new float[Hidden])
            .AddBF16("norm.weight", [Hidden], new float[Hidden])
            .AddBF16("markov_head.markov_w1.weight", [Vocab, Rank], [.. Enumerable.Range(0, Vocab * Rank).Select(i => (float)(i / Rank))])
            .AddBF16("markov_head.markov_w2.weight", [head, Rank], new float[head * Rank])
            .AddBF16("confidence_head.proj.weight", [1, Hidden + Rank], new float[Hidden + Rank])
            .AddBF16("confidence_head.proj.bias", [1], [0.5f]);
        if (reduced)
        {
            // d2t offsets: draft token i is target token 3 i + 1.
            var d2t = new byte[DraftVocab * 8];
            for (int i = 0; i < DraftVocab; i++)
            {
                BitConverter.TryWriteBytes(d2t.AsSpan(i * 8, 8), (long)((2 * i) + 1));
            }

            w.Add("d2t", "I64", [DraftVocab], d2t).Add("t2d", "BOOL", [Vocab], new byte[Vocab]);
        }

        string p = "layers.0.";
        w.AddBF16(p + "input_layernorm.weight", [Hidden], new float[Hidden])
            .AddBF16(p + "post_attention_layernorm.weight", [Hidden], new float[Hidden])
            .AddBF16(p + "self_attn.q_proj.weight", [Heads * HeadDim, Hidden], new float[Heads * HeadDim * Hidden])
            .AddBF16(p + "self_attn.k_proj.weight", [KvHeads * HeadDim, Hidden], new float[KvHeads * HeadDim * Hidden])
            .AddBF16(p + "self_attn.v_proj.weight", [KvHeads * HeadDim, Hidden], new float[KvHeads * HeadDim * Hidden])
            .AddBF16(p + "self_attn.o_proj.weight", [Hidden, Heads * HeadDim], new float[Heads * HeadDim * Hidden])
            .AddBF16(p + "self_attn.q_norm.weight", [HeadDim], new float[HeadDim])
            .AddBF16(p + "self_attn.k_norm.weight", [HeadDim], new float[HeadDim])
            .AddBF16(p + "mlp.gate_proj.weight", [Ffn, Hidden], new float[Ffn * Hidden])
            .AddBF16(p + "mlp.up_proj.weight", [Ffn, Hidden], new float[Ffn * Hidden])
            .AddBF16(p + "mlp.down_proj.weight", [Hidden, Ffn], new float[Ffn * Hidden]);
        w.Write(Path.Combine(_dir, "model.safetensors"));
    }

    /// <summary>Both forms are DFlash draft models, not EAGLE-3 drafters or unsupported Qwen3 checkpoints.</summary>
    [Theory]
    [InlineData(DeepseekConfig)]
    [InlineData(SpeculatorsConfig)]
    public void Config_IsClassifiedAsDraftModel(string config)
    {
        Assert.Equal("dflash", HfSupport.GetModelType(config));
        Assert.True(HfSupport.IsDraftModel(HfSupport.GetModelType(config)));
        Assert.Empty(HfSupport.Validate(config));
    }

    /// <summary>deepseek-ai's form: anchor sampling, the Markov and confidence heads, the target's LM head (the drafter's is dropped).</summary>
    [Fact]
    public void DeepseekDrafter_ImportsWithAnchorSampling()
    {
        Write(DeepseekConfig, reduced: false);
        var src = HuggingFaceImporter.Open(_dir);
        Assert.Equal("dflash", src.Architecture);
        Assert.Equal([2, 10, 18], src.Arch<int[]>("target_layers"));
        Assert.Equal(7, src.Arch<int>("block_size"));
        Assert.Equal(60, src.Arch<int>("mask_token_id"));
        Assert.True(src.Arch("sample_from_anchor", false));
        Assert.Null(src.Weight("lm_head.weight"));
        Assert.NotNull(src.Weight("token_embedding.weight"));
        Assert.NotNull(src.Weight("markov.w1.weight"));
        Assert.NotNull(src.Weight("markov.w2.weight"));
        Assert.Equal(DataType.F32, src.Weight("confidence.bias")!.Type);
        Assert.Equal([1L, Hidden + Rank], src.Weight("confidence.weight")!.Shape.Dims.Select(d => d.Fixed));
        Assert.Null(src.Weight(DflashDraftHead.MarkovDraftRowsWeight));
    }

    /// <summary>
    /// The speculators form: layer config from <c>transformer_layer_config</c>, <c>aux_hidden_state_layer_ids</c> as they are, no anchor
    /// sampling, absolute target ids from the d2t offsets and the Markov rows at them.
    /// </summary>
    [Fact]
    public void SpeculatorsDrafter_ImportsWithReducedVocabulary()
    {
        Write(SpeculatorsConfig, reduced: true);
        var src = HuggingFaceImporter.Open(_dir);
        Assert.Equal("dflash", src.Architecture);
        Assert.Equal(Hidden, src.Arch<int>("hidden_size"));
        Assert.Equal([2, 10, 18], src.Arch<int[]>("target_layers"));
        Assert.False(src.Arch("sample_from_anchor", true));
        Assert.Equal([(long)DraftVocab, Hidden], src.Weight("lm_head.weight")!.Shape.Dims.Select(d => d.Fixed));
        Assert.Equal(TargetIds(src.Weight("draft_to_target")!), Enumerable.Range(0, DraftVocab).Select(i => (3 * i) + 1));
        var rows = src.Weight(DflashDraftHead.MarkovDraftRowsWeight)!;
        Assert.Equal([(long)DraftVocab, Rank], rows.Shape.Dims.Select(d => d.Fixed));
        // markov_w1 row t holds t in every column (bf16-exact for these small values): the derived rows are the target ids.
        var bytes = rows.ReadArray();
        for (int i = 0; i < DraftVocab; i++)
        {
            float value = BitConverter.ToSingle([0, 0, bytes[i * Rank * 2], bytes[(i * Rank * 2) + 1]]);
            Assert.Equal((3 * i) + 1, value);
        }
    }

    /// <summary>
    /// Speculators' YaRN drafter (shanjiaz/dspark-mistral-small-119b, #878): the layer config's YaRN gives the frequency factors and, as llama.cpp's
    /// GGUF, the default cos / sin magnitude 0.1 ln(factor) + 1; its sliding layers come from the layer config too.
    /// </summary>
    [Fact]
    public void SpeculatorsYarnDrafter_SetsRopeAttentionScaleAndWindow()
    {
        string config = SpeculatorsConfig
            .Replace("\"rope_theta\": 1000000", "\"rope_parameters\": { \"rope_type\": \"yarn\", \"rope_theta\": 10000.0, \"factor\": 128.0, \"original_max_position_embeddings\": 8192, \"beta_fast\": 32.0, \"beta_slow\": 1.0 }", StringComparison.Ordinal)
            .Replace("[\"full_attention\"]", "[\"sliding_attention\"], \"sliding_window\": 2048, \"use_sliding_window\": true", StringComparison.Ordinal);
        Write(config, reduced: true);
        var src = HuggingFaceImporter.Open(_dir);
        Assert.Equal((0.1f * MathF.Log(128f)) + 1f, src.Arch<float>("rope.attention_scale"), 5);
        Assert.Equal([(long)(HeadDim / 2)], src.Weight("rope.freq_factors")!.Shape.Dims.Select(d => d.Fixed));
        Assert.Equal(2048, src.Arch<int>("sliding_window"));
        Assert.Equal([1], src.Arch<int[]>("sliding_layers"));
    }

    /// <summary>Without rope scaling there is no magnitude key (and no frequency factors).</summary>
    [Fact]
    public void SpeculatorsDrafter_WithoutScaling_HasNoRopeAttentionScale()
    {
        Write(SpeculatorsConfig, reduced: true);
        var src = HuggingFaceImporter.Open(_dir);
        Assert.False(src.Metadata.ContainsKey("dflash.rope.attention_scale"));
        Assert.Null(src.Weight("rope.freq_factors"));
    }

    private static int[] TargetIds(Models.WeightInfo map)
    {
        var bytes = map.ReadArray();
        return [.. Enumerable.Range(0, (int)map.Shape.Elements()).Select(i => BitConverter.ToInt32(bytes, i * 4))];
    }
}
