using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// z-lab DFlash2 drafters in transformers form (incoai/Inkling-2-Mini-DFlash2, #193): a <c>qwen3</c> config with a <c>dflash_config</c> block
/// and no tokenizer, token embedding or LM head imports as the canonical <c>dflash</c> draft model (the description of llama.cpp's GGUF form).
/// The layout and config are Inkling-2-Mini-DFlash2's at tiny sizes.
/// </summary>
public sealed class DflashDrafterImportTests : IDisposable
{
    private const int Hidden = 32;
    private const int Heads = 4;
    private const int KvHeads = 2;
    private const int HeadDim = 8;
    private const int Ffn = 48;
    private const int Layers = 2;
    private const int Vocab = 64;
    private const int Rank = 8;
    private const int Group = 16;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "sharplight-dflash2-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    private static string Config(int[] targetLayerIds, int targetLayers, string softcapMode) => $$"""
        {
          "architectures": ["DFlash2DraftModel"],
          "model_type": "qwen3",
          "dflash_config": {
            "block_size": 8, "conv_group_size": {{Group}}, "conv_kernel_size": 2, "final_logit_softcapping": 30.0, "mask_token_id": 60,
            "selector_rank": {{Rank}}, "selector_softcap_mode": "{{softcapMode}}", "selector_top_k": 4,
            "target_layer_ids": [{{string.Join(", ", targetLayerIds)}}]
          },
          "head_dim": {{HeadDim}}, "hidden_act": "silu", "hidden_size": {{Hidden}}, "intermediate_size": {{Ffn}}, "is_causal": false,
          "layer_types": ["sliding_attention", "full_attention"], "max_position_embeddings": 4096, "num_attention_heads": {{Heads}},
          "num_hidden_layers": {{Layers}}, "num_key_value_heads": {{KvHeads}}, "num_target_layers": {{targetLayers}}, "rms_norm_eps": 1e-06,
          "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "sliding_window": 2048, "use_sliding_window": true,
          "tie_word_embeddings": false, "vocab_size": {{Vocab}}
        }
        """;

    private void Write(int[] targetLayerIds, int targetLayers, string softcapMode = "after_correction")
    {
        Directory.CreateDirectory(_dir);
        File.WriteAllText(Path.Combine(_dir, "config.json"), Config(targetLayerIds, targetLayers, softcapMode));
        var w = new SafetensorsWriter()
            .AddBF16("fc.weight", [Hidden, targetLayerIds.Length * Hidden], new float[targetLayerIds.Length * Hidden * Hidden])
            .AddBF16("hidden_norm.weight", [Hidden], Enumerable.Repeat(1.5f, Hidden).ToArray())
            .AddBF16("norm.weight", [Hidden], new float[Hidden])
            .AddBF16("candidate_selector.hidden_projection.weight", [Rank, Hidden], new float[Rank * Hidden])
            .AddBF16("candidate_selector.predecessor_codebook", [Vocab, Rank], new float[Vocab * Rank])
            .AddBF16("candidate_selector.successor_codebook", [Vocab, Rank], new float[Vocab * Rank]);
        for (int il = 0; il < Layers; il++)
        {
            string p = $"layers.{il}.";
            int coefficients = 2 * 2 * Hidden / Group;
            w.AddBF16(p + "attention_conv.base_kernel", [2, 2, Hidden], Enumerable.Repeat(0.25f, 4 * Hidden).ToArray())
                .AddBF16(p + "attention_conv.kernel_projection.weight", [coefficients, Hidden], new float[coefficients * Hidden])
                .AddBF16(p + "mlp_conv.base_kernel", [2, 2, Hidden], new float[4 * Hidden])
                .AddBF16(p + "mlp_conv.kernel_projection.weight", [coefficients, Hidden], new float[coefficients * Hidden])
                .AddBF16(p + "input_layernorm.weight", [Hidden], new float[Hidden])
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
        }

        w.Write(Path.Combine(_dir, "model.safetensors"));
    }

    /// <summary>The checkpoint is a draft model, not a model with an unsupported tokenizer.</summary>
    [Fact]
    public void Config_IsClassifiedAsDraftModel()
    {
        string config = Config([5, 23, 41, 48], 48, "after_correction");
        Assert.Equal("dflash", HfSupport.GetModelType(config));
        Assert.True(HfSupport.IsDraftModel(HfSupport.GetModelType(config)));
        Assert.Empty(HfSupport.Validate(config));
    }

    /// <summary>
    /// The Inkling form (ids of layer visits ending at the final-norm visit, num_target_layers) keeps its ids; the drafter imports without a
    /// tokenizer, with the DFlash2 keys, the after-correction soft cap, the sliding layers and f32 element-wise weights.
    /// </summary>
    [Fact]
    public void InklingDrafter_ImportsAsCanonicalDflash()
    {
        Write([5, 23, 41, 48], 48);
        var src = HuggingFaceImporter.Open(_dir);
        Assert.Equal("dflash", src.Architecture);
        Assert.Equal([5, 23, 41, 48], src.Arch<int[]>("target_layers"));
        Assert.Equal(60, src.Arch<int>("mask_token_id"));
        Assert.Equal(8, src.Arch<int>("block_size"));
        Assert.Equal(2, src.Arch<int>("conv.kernel_size"));
        Assert.Equal(Group, src.Arch<int>("conv.group_size"));
        Assert.Equal(4, src.Arch<int>("selector.top_k"));
        Assert.Equal(Rank, src.Arch<int>("selector.rank"));
        Assert.True(src.Arch("selector.softcap_after_correction", false));
        Assert.Equal(30f, src.Arch<float>("final_logit_softcap"));
        Assert.False(src.Arch("causal", true));
        Assert.Equal(2048, src.Arch<int>("sliding_window"));
        Assert.Equal([1, 0], src.Arch<int[]>("sliding_layers"));
        Assert.Null(src.Weight("token_embedding.weight"));
        Assert.Null(src.Weight("lm_head.weight"));
        Assert.Equal([Hidden, 4 * Hidden], src.Weight("fc.weight")!.Shape.Dims.Select(d => d.Fixed));
        Assert.Equal(DataType.F32, src.Weight("context_norm.weight")!.Type);
        Assert.Equal(DataType.F32, src.Weight("layers.1.attention.conv.base")!.Type);
        Assert.Equal([2L, 2, Hidden], src.Weight("layers.1.attention.conv.base")!.Shape.Dims.Select(d => d.Fixed));
        Assert.NotNull(src.Weight("layers.0.mlp.conv.proj.weight"));
        Assert.NotNull(src.Weight("selector.predecessor.weight"));
        Assert.NotNull(src.Weight("selector.successor.weight"));
        Assert.NotNull(src.Weight("selector.hidden.weight"));
        Assert.NotNull(src.Weight("output_norm.weight"));
    }

    /// <summary>Plain targets: ids name layer outputs, the canonical target layers are their inputs (id + 1), as llama.cpp's converter writes them.</summary>
    [Fact]
    public void LayerOutputIds_BecomeLayerInputs()
    {
        Write([1, 9, 17, 25, 33], 36, "before_correction");
        var src = HuggingFaceImporter.Open(_dir);
        Assert.Equal([2, 10, 18, 26, 34], src.Arch<int[]>("target_layers"));
        Assert.False(src.Arch("selector.softcap_after_correction", false));
    }
}
