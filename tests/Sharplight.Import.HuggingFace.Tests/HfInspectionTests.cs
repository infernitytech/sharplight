using System.Text;
using Sharplight.Models;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary><see cref="HuggingFaceImporter.Inspect"/> judges a checkpoint from its <c>config.json</c> before any weight is read.</summary>
public class HfInspectionTests
{
    private static ModelInspection? Inspect(string config, string? modelOpt = null)
    {
        var files = new Dictionary<string, ReadOnlyMemory<byte>> { ["config.json"] = Encoding.UTF8.GetBytes(config) };
        if (modelOpt is not null)
        {
            files["hf_quant_config.json"] = Encoding.UTF8.GetBytes(modelOpt);
        }

        return new HuggingFaceImporter().Inspect(ModelInspectionSource.FromFiles(files));
    }

    [Fact]
    public void Config_HasModelTypeSupportAndDimensions()
    {
        var inspection = Inspect("""{"model_type": "llama", "num_hidden_layers": 16, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 2048, "vocab_size": 128256}""")!;
        Assert.Equal(ModelFormats.Safetensors, inspection.Format);
        Assert.Equal("llama", inspection.Architecture);
        Assert.Equal(SupportLevel.Supported, inspection.Support);
        Assert.Null(inspection.Quantization);
        Assert.Equal(new ModelDimensions(16, 32, 8, 2048, null, null, null, 128256), inspection.Dimensions);
    }

    [Fact]
    public void NestedTextConfig_GivesTheLanguageModelsDimensions()
    {
        var inspection = Inspect("""{"model_type": "gemma3", "text_config": {"num_hidden_layers": 34, "num_attention_heads": 8, "num_key_value_heads": 4, "hidden_size": 2560}}""")!;
        Assert.Equal(34, inspection.Dimensions!.Layers);
        Assert.Equal(4, inspection.Dimensions.KeyValueHeads);
    }

    [Fact]
    public void Quantization_IsReportedWithItsSupport()
    {
        var exllama = Inspect("""{"model_type": "qwen2", "quantization_config": {"bits": 4, "quant_method": "exllama"}}""")!;
        Assert.Equal(SupportLevel.Unsupported, exllama.QuantizationSupport);
        var unknown = Inspect("""{"model_type": "qwen3", "quantization_config": {"quant_method": "new-thing"}}""")!;
        Assert.NotNull(unknown.Quantization);
        Assert.Null(unknown.QuantizationSupport);
    }

    [Fact]
    public void UnmappedModelTypeAndMissingConfig()
    {
        Assert.Equal(SupportLevel.Unsupported, Inspect("""{"model_type": "toy_unmapped"}""")!.Support);
        Assert.Null(Inspect("""{"hidden_size": 8}""")!.Architecture);
        Assert.Null(new HuggingFaceImporter().Inspect(ModelInspectionSource.FromFiles(new Dictionary<string, ReadOnlyMemory<byte>>())));
    }

    [Fact]
    public void ModelTypeAlone_IsJudgedWithItsQuantizationMethod()
    {
        var importer = new HuggingFaceImporter();
        var mlx = importer.Inspect(ModelInspectionSource.FromArchitecture(ModelFormats.Safetensors, "qwen3", "mlx"))!;
        Assert.Equal(SupportLevel.Supported, mlx.Support);
        Assert.Equal(SupportLevel.Supported, mlx.QuantizationSupport);
        Assert.Empty(mlx.Problems);
        Assert.Null(importer.Inspect(ModelInspectionSource.FromArchitecture(ModelFormats.Gguf, "qwen3")));
    }
}
