using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>VGGT's hub-mixin <c>config.json</c> (no model type) is recognized as <c>vggt</c>; similar small configs of other models are not.</summary>
public sealed class VggtConfigTests
{
    [Fact]
    public void HubMixinConfig_IsVggt()
    {
        using var config = HfConfig.Parse("""{ "embed_dim": 1024, "img_size": 518, "patch_size": 14 }""", "");
        Assert.Equal("vggt", config.ModelType);
        var mapping = HfArchitectureMappings.Find(config.ModelType);
        Assert.NotNull(mapping);
        Assert.Equal("vggt", mapping.Architecture);
        Assert.Empty(mapping.Validate(config));
        var hyper = mapping.MapHyperParameters(config, new HuggingFaceImportOptions());
        Assert.Equal(518, hyper["vggt.image_size"]);
        Assert.Equal("4,11,17,23", hyper["vggt.head.layers"]);
    }

    [Theory]
    [InlineData("""{ "embed_dim": 1024, "img_size": 518, "patch_size": 14, "model_type": "vit" }""")]
    [InlineData("""{ "embed_dim": 768, "img_size": 224, "patch_size": 16, "depth": 12 }""")]
    public void OtherConfigs_AreNotVggt(string json)
    {
        using var config = HfConfig.Parse(json, "");
        Assert.NotEqual("vggt", config.ModelType);
    }
}
