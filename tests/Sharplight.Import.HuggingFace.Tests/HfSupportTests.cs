using Sharplight.Models;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// <see cref="HfSupport"/> answers from the registered mappings and the quantization formats the importer reads, and the importer
/// rejects the formats it does not read with a typed error before touching the weights.
/// </summary>
public sealed class HfSupportTests : IDisposable
{
    private static readonly string s_models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf");

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "sl-hfsupport-" + Guid.NewGuid().ToString("N"));

    public HfSupportTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Theory]
    [InlineData("llama", SupportLevel.Supported)]
    [InlineData("qwen3_5_moe", SupportLevel.Supported)]
    [InlineData("qwen4_exp", SupportLevel.Supported)]
    [InlineData("qwen4_exp_text", SupportLevel.Supported)]
    [InlineData("qwen4_moe", SupportLevel.Supported)]
    [InlineData("qwen4_moe_text", SupportLevel.Supported)]
    [InlineData("hrm_text", SupportLevel.Supported)]
    [InlineData("lfm3", SupportLevel.Supported)]
    [InlineData("lfm3_vl", SupportLevel.Supported)]
    [InlineData("spark2_5", SupportLevel.Supported)]
    [InlineData("clover_moe", SupportLevel.Supported)]
    [InlineData("nemotron_h_omni", SupportLevel.Supported)]
    [InlineData("mimo_v2", SupportLevel.Supported)]
    [InlineData("llava_onevision2", SupportLevel.Supported)]
    [InlineData("paligemma", SupportLevel.Supported)]
    [InlineData("got_ocr2", SupportLevel.Supported)]
    [InlineData("colpali", SupportLevel.Supported)]
    [InlineData("colqwen2", SupportLevel.Supported)]
    [InlineData("inkling_mm_model", SupportLevel.Supported)]
    [InlineData("inkling2", SupportLevel.Supported)]
    [InlineData("inkling2_loop", SupportLevel.Supported)]
    [InlineData("qwen3_tts", SupportLevel.Supported)]
    [InlineData("vibevoice", SupportLevel.Supported)]
    [InlineData("vibevoice_asr", SupportLevel.Supported)]
    [InlineData("voxcpm2", SupportLevel.Unsupported)]
    [InlineData(null, SupportLevel.Unsupported)]
    public void ArchitectureSupport_FollowsTheMappings(string? modelType, SupportLevel expected)
    {
        Assert.Equal(expected, HfSupport.GetArchitectureSupport(modelType));
        Assert.Equal(expected == SupportLevel.Partial, HfSupport.GetPartialSupportNote(modelType) is not null);
    }

    [Fact]
    public void Validate_ReportsTheFeaturesAMappingRejects()
    {
        const string stableLm = """
            {"model_type": "stablelm", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
             "num_key_value_heads": 4, "vocab_size": 100, "max_position_embeddings": 256, "qk_layernorm": true}
            """;
        Assert.Contains("qk_layernorm", Assert.Single(HfSupport.Validate(stableLm)), StringComparison.Ordinal);
        Assert.Empty(HfSupport.Validate(stableLm.Replace("\"qk_layernorm\": true", "\"qk_layernorm\": false", StringComparison.Ordinal)));
        const string inkling = """
            {"model_type": "inkling_mm_model", "text_config": {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "head_dim": 16,
             "swa_head_dim": 16, "vocab_size": 100, "n_routed_experts": 8, "num_experts_per_tok": 2}}
            """;
        Assert.Empty(HfSupport.Validate(inkling));
        Assert.Contains("head size", Assert.Single(HfSupport.Validate(inkling.Replace("\"swa_head_dim\": 16", "\"swa_head_dim\": 32", StringComparison.Ordinal))),
            StringComparison.Ordinal);
        Assert.Contains("toy_unmapped", Assert.Single(HfSupport.Validate("""{"model_type": "toy_unmapped"}""")), StringComparison.Ordinal);
        Assert.Single(HfSupport.Validate("not json"));

        // Wrappers of a text decoder name the text model type they cannot map; MiMo-V2 rejects sliding layers shaped unlike the global ones.
        Assert.Contains("'toy_text'", Assert.Single(HfSupport.Validate("""{"model_type": "llava_onevision2", "text_config": {"model_type": "toy_text"}}""")),
            StringComparison.Ordinal);
        Assert.Empty(HfSupport.Validate("""{"model_type": "colpali", "vlm_config": {"model_type": "paligemma", "text_config": {"hidden_size": 2048, "intermediate_size": 16384, "num_attention_heads": 8, "num_hidden_layers": 18, "num_key_value_heads": 1, "vocab_size": 257216}}}"""));
        Assert.Contains("'llava'", Assert.Single(HfSupport.Validate("""{"model_type": "colqwen2", "vlm_config": {"model_type": "llava"}}""")), StringComparison.Ordinal);
        Assert.Contains("vlm_config", Assert.Single(HfSupport.Validate("""{"model_type": "colpali"}""")), StringComparison.Ordinal);
        Assert.Contains("'gemma3'", Assert.Single(HfSupport.Validate("""{"model_type": "paligemma", "text_config": {"model_type": "gemma3"}}""")),
            StringComparison.Ordinal);
        Assert.Contains("swa_head_dim", Assert.Single(HfSupport.Validate("""{"model_type": "mimo_v2", "head_dim": 192, "swa_head_dim": 128}""")),
            StringComparison.Ordinal);
    }

    [Fact]
    public void Validate_MatchesTheImporter()
    {
        foreach (var name in new[] { "Qwen3-0.6B", "SmolLM2-360M-Instruct", "gemma-4-E2B-it" })
        {
            var config = Path.Combine(s_models, name, "config.json");
            if (!File.Exists(config))
            {
                continue;
            }

            Assert.Empty(HfSupport.Validate(File.ReadAllText(config)));
        }

        Directory.CreateDirectory(Path.Combine(_dir, "falcon"));
        File.WriteAllText(Path.Combine(_dir, "falcon", "config.json"), """
            {"model_type": "falcon", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "vocab_size": 100, "alibi": true}
            """);
        var error = Assert.Throws<NotSupportedException>(() => HuggingFaceImporter.Open(Path.Combine(_dir, "falcon")));
        Assert.Contains("ALiBi", error.Message, StringComparison.Ordinal);
        Assert.Contains("ALiBi", Assert.Single(HfSupport.Validate(File.ReadAllText(Path.Combine(_dir, "falcon", "config.json")))), StringComparison.Ordinal);
    }

    [Fact]
    public void ModelType_IsTheOneTheImporterSelectsBy()
    {
        Assert.Equal("qwen3", HfSupport.GetModelType("""{"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}"""));
        Assert.Equal("gemma3_text", HfSupport.GetModelType("""{"text_config": {"model_type": "gemma3_text"}}"""));
        Assert.Equal("bailing_moe_v2", HfSupport.GetModelType("""{"architectures": ["BailingMoeV2ForCausalLM"]}"""));
        Assert.Null(HfSupport.GetModelType("not json"));
        Assert.Null(HfSupport.GetModelType("[1, 2]"));
        Assert.Contains("llama", HfSupport.ModelTypes);
    }

    [Theory]
    [InlineData("""{"model_type": "qwen3"}""", null, SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen3", "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}""", "fp8", SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen2", "quantization_config": {"bits": 4, "quant_method": "gptq"}}""", "gptq (4-bit)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen2", "quantization_config": {"bits": 4, "quant_method": "gptq", "checkpoint_format": "marlin"}}""", "gptq (marlin, 4-bit)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen2", "quantization_config": {"bits": 4, "quant_method": "gptq", "checkpoint_format": "marlin", "desc_act": true}}""", "gptq (marlin, 4-bit)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen2", "quantization_config": {"bits": 4, "quant_method": "awq"}}""", "awq (gemm)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen2", "quantization_config": {"bits": 4, "quant_method": "awq", "version": "gemv_fast"}}""", "awq (gemv_fast)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen2", "quantization_config": {"bits": 4, "quant_method": "awq", "version": "marlin"}}""", "awq (marlin)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen2", "quantization_config": {"bits": 4, "quant_method": "awq", "version": "exllama"}}""", "awq (exllama)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true}}""", "bitsandbytes", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "quanto", "weights": "int4", "activations": null}}""", "quanto (int4)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "quanto", "weights": "float8"}}""", "quanto (float8)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "quanto", "weights": "int3"}}""", "quanto (int3)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Int8WeightOnlyConfig", "_data": {}, "_version": 2}}}}""", "torchao (Int8WeightOnlyConfig)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Float8WeightOnlyConfig", "_data": {}, "_version": 2}}}}""", "torchao (Float8WeightOnlyConfig)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Int4WeightOnlyConfig", "_data": {}, "_version": 2}}}}""", "torchao (Int4WeightOnlyConfig)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Int4WeightOnlyConfig", "_data": {"int4_packing_format": "tile_packed_to_4d"}, "_version": 2}}}}""", "torchao (Int4WeightOnlyConfig)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Int4WeightOnlyConfig", "_data": {"int4_packing_format": {"_data": "PLAIN", "_type": "Int4PackingFormat"}}, "_version": 2}}}}""", "torchao (Int4WeightOnlyConfig)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Int4WeightOnlyConfig", "_data": {"int4_packing_format": "preshuffled"}, "_version": 2}}}}""", "torchao (Int4WeightOnlyConfig preshuffled)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Int4WeightOnlyConfig", "_data": {"int4_packing_format": "plain_int32"}, "_version": 2}}}}""", "torchao (Int4WeightOnlyConfig plain_int32)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Int4WeightOnlyConfig", "_data": {"group_size": 128}, "_version": 1}}}}""", "torchao (Int4WeightOnlyConfig)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Float8DynamicActivationInt4WeightConfig", "_data": {"int4_packing_format": "plain"}, "_version": 1}}}}""", "torchao (Float8DynamicActivationInt4WeightConfig)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Float8DynamicActivationInt4WeightConfig", "_data": {}, "_version": 1}}}}""", "torchao (Float8DynamicActivationInt4WeightConfig)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "IntxWeightOnlyConfig", "_data": {"intx_packing_format": {"_data": "UNPACKED_TO_INT8", "_type": "IntxPackingFormat"}}, "_version": 2}}}}""", "torchao (IntxWeightOnlyConfig)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "NF4WeightOnlyConfig", "_data": {}, "_version": 1}}}}""", "torchao (NF4WeightOnlyConfig)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Int4WeightOnlyOpaqueTensorConfig", "_data": {}, "_version": 1}}}}""", "torchao (Int4WeightOnlyOpaqueTensorConfig)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "PrototypeInt4WeightOnlyConfig", "_data": {}, "_version": 1}}}}""", "torchao (PrototypeInt4WeightOnlyConfig)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "Int8DynamicActivationInt4WeightConfig", "_data": {}, "_version": 1}}}}""", "torchao (Int8DynamicActivationInt4WeightConfig)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "FqnToConfig", "_data": {"fqn_to_config": {"_default": {"_type": "Int8DynamicActivationIntxWeightConfig", "_data": {"intx_packing_format": "unpacked_to_int8"}, "_version": 2}, "lm_head": null, "model.embed_tokens": {"_type": "IntxWeightOnlyConfig", "_data": {}, "_version": 2}}}, "_version": 1}}}}""", "torchao (Int8DynamicActivationIntxWeightConfig, IntxWeightOnlyConfig)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {"_type": "AWQConfig", "_data": {"base_config": {"_type": "Int4WeightOnlyConfig", "_data": {}, "_version": 2}, "step": "prepare_for_loading"}, "_version": 1}}}}""", "torchao (Int4WeightOnlyConfig)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao", "quant_type": "int8_weight_only"}}""", "torchao (int8_weight_only)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "qwen3_5", "quantization_config": {"group_size": 64, "bits": 8}}""", "mlx (8-bit)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}}""", "mlx (4-bit)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen3", "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}}""", "mlx (mxfp4)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen3", "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp6"}}""", "mlx (mxfp6)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "qwen3", "quantization_config": {"quant_method": "auto-round", "bits": 4, "packing_format": "auto_round:auto_gptq"}}""", "auto-round (gptq, 4-bit)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "qwen3", "quantization_config": {"quant_method": "auto-round", "bits": 4, "packing_format": "auto_round:exllamav2"}}""", "auto-round (auto_round:exllamav2, 4-bit)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "gpt_oss", "quantization_config": {"quant_method": "mxfp4"}}""", "mxfp4", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "mxfp4"}}""", "mxfp4", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"g": {"weights": {"type": "float", "num_bits": 8}}}}}""", "compressed-tensors (float 8-bit)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"g": {"weights": {"type": "int", "num_bits": 4}}}}}""", "compressed-tensors (int 4-bit)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"g": {"weights": {"type": "float", "num_bits": 4}}}}}""", "compressed-tensors (float 4-bit)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"g": {"weights": {"type": "int", "num_bits": 4}}}, "sparsity_config": {"format": "sparse-24-bitmask"}}}""", "compressed-tensors (sparse-24-bitmask)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}""", "modelopt NVFP4", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A8_AWQ"}}""", "modelopt W4A8_AWQ", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "quark", "global_quant_config": {"weight": {"dtype": "fp4", "group_size": 32, "scale_format": "e8m0"}}}}""", "quark (mxfp4)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "quark", "global_quant_config": {"weight": {"dtype": "fp8_e4m3"}}, "layer_quant_config": {"*mlp*": {"weight": {"dtype": "fp4", "group_size": 32, "scale_format": "e8m0"}}}}}""", "quark (fp8, mxfp4)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "quark", "global_quant_config": {"weight": {"dtype": "int4", "group_size": 128, "qscheme": "per_group"}}}}""", "quark (int4)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "quark", "global_quant_config": {"weight": {"dtype": "int4", "group_size": 128, "qscheme": "per_group", "zero_point_type": "float32"}}}}""", "quark (int4)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "quark", "global_quant_config": {"weight": {"dtype": "uint8", "qscheme": "per_channel"}}}}""", "quark (uint8)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "quark", "global_quant_config": {"weight": {"dtype": "fp6_e3m2", "group_size": 32, "scale_format": "e8m0"}}}}""", "quark (mxfp6)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "quark", "global_quant_config": {"weight": {"dtype": "mx", "mx_element_dtype": "fp6_e2m3", "group_size": 32}}}}""", "quark (mxfp6)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "quark", "global_quant_config": {"weight": {"dtype": "mx6", "group_size": 32}}}}""", "quark (mx6)", SupportLevel.Unsupported)]
    [InlineData("""{"model_type": "kimi_k3", "quantization_config": {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized", "config_groups": {"g": {"format": "mxfp4-pack-quantized", "weights": {"type": "float", "num_bits": 4}}}}}""", "compressed-tensors (mxfp4)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "kimi_k3", "text_config": {"model_type": "kimi_k3", "quantization_config": {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized", "config_groups": {"g": {"weights": {"type": "float", "num_bits": 4}}}}}}""", "compressed-tensors (mxfp4)", SupportLevel.Supported)]
    [InlineData("""{"model_type": "llama", "quantization_config": {"quant_method": "something-new"}}""", "something-new", null)]
    public void Quantization_ReadOrNot(string config, string? method, SupportLevel? expected)
    {
        var support = HfSupport.GetQuantizationSupport(config);
        Assert.Equal(method, support.Method);
        Assert.Equal(expected, support.Level);
    }

    [Fact]
    public void Quantization_ModelOptConfigFile()
    {
        const string Config = """{"model_type": "nemotron_h"}""";
        Assert.Equal(SupportLevel.Supported, HfSupport.GetQuantizationSupport(Config, """{"quantization": {"quant_algo": "FP8"}}""").Level);
        var nvfp4 = HfSupport.GetQuantizationSupport(Config, """{"quantization": {"quant_algo": "NVFP4"}}""");
        Assert.Equal(("modelopt NVFP4", SupportLevel.Supported), (nvfp4.Method, nvfp4.Level));
    }

    [Fact]
    public void RealConfigs()
    {
        string[] names = ["tiny-random-hrm-text", "tiny-random-kimi-k3", "tiny-random-gpt-oss-mxfp4", "tiny-random-qwen3.8-flash-next", "Qwen3-0.6B"];
        Assert.SkipUnless(names.All(name => File.Exists(Path.Combine(s_models, name, "config.json"))), "test configs not found");
        string Read(string name) => File.ReadAllText(Path.Combine(s_models, name, "config.json"));

        Assert.Equal(SupportLevel.Supported, HfSupport.GetArchitectureSupport(HfSupport.GetModelType(Read("tiny-random-hrm-text"))));
        Assert.Equal(SupportLevel.Supported, HfSupport.GetArchitectureSupport(HfSupport.GetModelType(Read("tiny-random-kimi-k3"))));
        // Kimi-K3's experts are MXFP4 packed by compressed-tensors (HfFp4Weights).
        Assert.Equal(("compressed-tensors (mxfp4)", SupportLevel.Supported),
            (HfSupport.GetQuantizationSupport(Read("tiny-random-kimi-k3")).Method, HfSupport.GetQuantizationSupport(Read("tiny-random-kimi-k3")).Level));
        Assert.Equal(SupportLevel.Supported, HfSupport.GetQuantizationSupport(Read("tiny-random-gpt-oss-mxfp4")).Level);
        Assert.Equal(SupportLevel.Supported, HfSupport.GetArchitectureSupport(HfSupport.GetModelType(Read("tiny-random-qwen3.8-flash-next"))));
        Assert.Equal(SupportLevel.Supported, HfSupport.GetArchitectureSupport(HfSupport.GetModelType(Read("Qwen3-0.6B"))));
        Assert.Equal(new HfQuantizationSupport(null, SupportLevel.Supported), HfSupport.GetQuantizationSupport(Read("Qwen3-0.6B")));
    }

    [Fact]
    public void Import_UnreadQuantization_FailsWithTheMethod()
    {
        File.WriteAllText(Path.Combine(_dir, "config.json"), """{"model_type": "qwen2", "quantization_config": {"bits": 4, "quant_method": "exllama"}}""");
        var error = Assert.Throws<UnsupportedWeightFormatException>(() => HuggingFaceImporter.Open(_dir));
        Assert.Equal("exllama", error.WeightFormat);
        Assert.Contains("exllama", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Import_UnknownModelType_NamesIt()
    {
        File.WriteAllText(Path.Combine(_dir, "config.json"), """{"model_type": "voxcpm2", "architectures": ["VoxCPM2ForConditionalGeneration"]}""");
        var error = Assert.Throws<UnsupportedArchitectureException>(() => HuggingFaceImporter.Open(_dir));
        Assert.Equal("voxcpm2", error.Architecture);
    }
}
