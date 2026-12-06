using System.Text.Json;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// transformers' <c>EsmIntermediate</c> always applies ESM's erf GELU and never reads <c>hidden_act</c>. The Nucleotide Transformer v1 configs
/// (InstaDeepAI/nucleotide-transformer-500m-human-ref ..., #1856) leave the key out, where the generic decoder default would be SiLU. A tiny
/// esm checkpoint with absolute positions and no <c>hidden_act</c> imports with a GELU MLP; the Nucleotide Transformer v2 (<c>add_bias_fnn</c>)
/// keeps its SwiGLU.
/// </summary>
public sealed class EsmActivationImportTests : IDisposable
{
    private const int Hidden = 16;
    private const int Ffn = 32;
    private const int Vocab = 9;
    private const int Positions = 12;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "sharplight-esm-activation-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    [Theory]
    [InlineData(false, "gelu")]
    [InlineData(true, "silu")]
    public void MlpActivationIgnoresMissingHiddenAct(bool swiglu, string expected)
    {
        Directory.CreateDirectory(_dir);
        var config = new Dictionary<string, object?>
        {
            ["architectures"] = new[] { "EsmForMaskedLM" },
            ["model_type"] = "esm",
            ["hidden_size"] = Hidden,
            ["intermediate_size"] = Ffn,
            ["num_attention_heads"] = 2,
            ["num_hidden_layers"] = 1,
            ["vocab_size"] = Vocab,
            ["max_position_embeddings"] = Positions,
            ["position_embedding_type"] = "absolute",
            ["pad_token_id"] = 1,
            ["mask_token_id"] = 2,
            ["layer_norm_eps"] = 1e-12,
            ["token_dropout"] = false,
            ["emb_layer_norm_before"] = false,
        };
        if (swiglu)
        {
            config["add_bias_fnn"] = false;
        }

        File.WriteAllText(Path.Combine(_dir, "config.json"), JsonSerializer.Serialize(config));
        File.WriteAllLines(Path.Combine(_dir, "vocab.txt"), ["<cls>", "<pad>", "<mask>", "<unk>", "A", "C", "G", "T", "N"]);
        File.WriteAllText(Path.Combine(_dir, "special_tokens_map.json"),
            """{"cls_token":"<cls>","mask_token":"<mask>","pad_token":"<pad>","unk_token":"<unk>"}""");
        File.WriteAllText(Path.Combine(_dir, "tokenizer_config.json"), """{"eos_token":null,"tokenizer_class":"EsmTokenizer"}""");

        static float[] Zeros(long count) => new float[count];
        string l = "esm.encoder.layer.0.";
        var w = new SafetensorsWriter()
            .AddF32("esm.embeddings.word_embeddings.weight", [Vocab, Hidden], Zeros(Vocab * Hidden))
            .AddF32("esm.embeddings.position_embeddings.weight", [Positions, Hidden], Zeros(Positions * Hidden))
            .AddF32("esm.encoder.emb_layer_norm_after.weight", [Hidden], Zeros(Hidden))
            .AddF32("esm.encoder.emb_layer_norm_after.bias", [Hidden], Zeros(Hidden))
            .AddF32("lm_head.dense.weight", [Hidden, Hidden], Zeros(Hidden * Hidden))
            .AddF32("lm_head.dense.bias", [Hidden], Zeros(Hidden))
            .AddF32("lm_head.layer_norm.weight", [Hidden], Zeros(Hidden))
            .AddF32("lm_head.layer_norm.bias", [Hidden], Zeros(Hidden))
            .AddF32("lm_head.decoder.weight", [Vocab, Hidden], Zeros(Vocab * Hidden))
            .AddF32("lm_head.bias", [Vocab], Zeros(Vocab));
        foreach (string p in new[] { "query", "key", "value" })
        {
            w.AddF32(l + $"attention.self.{p}.weight", [Hidden, Hidden], Zeros(Hidden * Hidden)).AddF32(l + $"attention.self.{p}.bias", [Hidden], Zeros(Hidden));
        }

        int up = swiglu ? 2 * Ffn : Ffn;
        w.AddF32(l + "attention.output.dense.weight", [Hidden, Hidden], Zeros(Hidden * Hidden))
            .AddF32(l + "attention.output.dense.bias", [Hidden], Zeros(Hidden))
            .AddF32(l + "attention.LayerNorm.weight", [Hidden], Zeros(Hidden))
            .AddF32(l + "attention.LayerNorm.bias", [Hidden], Zeros(Hidden))
            .AddF32(l + "intermediate.dense.weight", [up, Hidden], Zeros(up * Hidden))
            .AddF32(l + "output.dense.weight", [Hidden, Ffn], Zeros(Hidden * Ffn))
            .AddF32(l + "LayerNorm.weight", [Hidden], Zeros(Hidden))
            .AddF32(l + "LayerNorm.bias", [Hidden], Zeros(Hidden));
        if (!swiglu)
        {
            w.AddF32(l + "intermediate.dense.bias", [up], Zeros(up)).AddF32(l + "output.dense.bias", [Hidden], Zeros(Hidden));
        }

        w.Write(Path.Combine(_dir, "model.safetensors"));

        var source = HuggingFaceImporter.Open(_dir);
        Assert.Equal(expected, source.Metadata["decoder.mlp.activation"]);
        Assert.Equal("dna", source.Metadata["bio.alphabet"]);
    }
}
