using System.Text.Json.Nodes;
using Sharplight.Models;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// Hy4-flash's vision tower (HF <c>hy_v4_flash</c>, #480) in the layout of the release: the text keys below <c>text_config</c>, the pixel bounds and
/// statistics in <c>processor_config.json</c>. The fixture is tiny-random-hy-v4-flash-vl (mk_tiny_hy_v4_flash.py --vl), whose config.json is flat.
/// </summary>
public sealed class HyV4FlashVisionImportTests : IDisposable
{
    private static readonly string s_model = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "tiny-random-hy-v4-flash-vl");
    private static readonly string[] s_rootKeys = ["architectures", "model_type", "vision_config", "image_start_token_id", "image_end_token_id", "image_token_id", "image_newline_token_id"];
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "sharplight-hy-v4-flash-vision-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    [Fact]
    public void TowerOfANestedConfigImports()
    {
        Assert.SkipUnless(Directory.Exists(s_model), $"{s_model} not present");
        var expected = HuggingFaceImporter.Open(s_model);
        var actual = Copy(Nest);
        Assert.Equal(expected.Weights.Keys.Order(StringComparer.Ordinal), actual.Weights.Keys.Order(StringComparer.Ordinal));
        string a = actual.Architecture + ".";
        Assert.Equal(expected.Metadata.Keys.Where(k => k.StartsWith(a, StringComparison.Ordinal)).Order(StringComparer.Ordinal),
            actual.Metadata.Keys.Where(k => k.StartsWith(a, StringComparison.Ordinal)).Order(StringComparer.Ordinal));

        var vision = actual.Weights.Where(p => p.Key.StartsWith("vision.", StringComparison.Ordinal)).ToDictionary(p => p.Key, p => p.Value.Shape.ToString());
        Assert.Equal("[32, 768]", vision["vision.patch_embed.weight"]);
        Assert.Equal("[64, 32]", vision["vision.position_embedding.weight"]);   // without the class row
        Assert.Equal("[32]", vision["vision.merger.norm.weight"]);
        Assert.Equal("[64, 128]", vision["vision.merger.up.weight"]);
        Assert.Equal("[64, 64]", vision["vision.merger.down.weight"]);
        Assert.Equal("[64]", vision["vision.merger.row_separator"]);
        Assert.Equal(9 + 2 * 16, vision.Count);   // patch kernel and bias, grid, the projector's 6, 16 per block

        a += "vision.";
        Assert.Equal(64, actual.Metadata[a + "position_embedding_count"]);
        Assert.Equal(64, actual.Metadata[a + "out_hidden_size"]);
        Assert.Equal("bilinear_half_pixel", actual.Metadata[a + "position_embedding.interpolation"]);
        Assert.Equal(0.1f, actual.Metadata[a + "position_embedding.scale_offset"]);
        Assert.Equal("gelu_tanh", actual.Metadata[a + "activation"]);
        Assert.Equal("gelu", actual.Metadata[a + "merger.activation"]);
        Assert.Equal("mrope", actual.Metadata[a + "image_positions"]);
        Assert.Equal("<｜hy_image▁pad:opensource｜>", actual.Metadata[a + "image_token"]);
    }

    [Fact]
    public void ImageProcessorIsRead()
    {
        var source = Copy(config =>
        {
            var processor = JsonNode.Parse(File.ReadAllText(Path.Combine(s_model, "processor_config.json")))!.AsObject();
            processor["image_processor"]!["max_pixels"] = 65536;
            processor["image_processor"]!["min_pixels"] = 1024;
            processor["image_processor"]!["image_mean"] = new JsonArray(0.25, 0.5, 0.75);
            File.WriteAllText(Path.Combine(_dir, "processor_config.json"), processor.ToJsonString());
        });
        string a = source.Architecture + ".vision.";
        Assert.Equal(65536L, source.Metadata[a + "max_pixels"]);
        Assert.Equal(1024L, source.Metadata[a + "min_pixels"]);
        Assert.Equal(new[] { 0.25f, 0.5f, 0.75f }, source.Metadata[a + "image_mean"]);
        Assert.Equal(new[] { 0.5f, 0.5f, 0.5f }, source.Metadata[a + "image_std"]);
    }

    [Fact]
    public void AnotherProjectorLoadsAsText()
    {
        var source = Copy(config => config["vision_config"]!["projector_type"] = "mlp");
        Assert.DoesNotContain(source.Weights.Keys, k => k.StartsWith("vision.", StringComparison.Ordinal));
        Assert.DoesNotContain(source.Metadata.Keys, k => k.Contains(".vision.", StringComparison.Ordinal));
        Assert.Contains("layers.0.attention.q_down.weight", source.Weights.Keys);
    }

    private static void Nest(JsonObject config)
    {
        var text = new JsonObject { ["model_type"] = "hy_v4_flash" };
        foreach (var (key, value) in config.Where(p => !s_rootKeys.Contains(p.Key)).ToArray())
        {
            config.Remove(key);
            text[key] = value;
        }

        config["text_config"] = text;
    }

    // Opens a copy of the fixture with its config.json edited.
    private ModelSource Copy(Action<JsonObject> edit)
    {
        Assert.SkipUnless(File.Exists(Path.Combine(s_model, "model.safetensors")), $"{s_model} not present");
        Directory.CreateDirectory(_dir);
        foreach (string file in Directory.EnumerateFiles(s_model))
        {
            File.Copy(file, Path.Combine(_dir, Path.GetFileName(file)), overwrite: true);
        }

        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(_dir, "config.json")))!.AsObject();
        edit(config);
        File.WriteAllText(Path.Combine(_dir, "config.json"), config.ToJsonString());
        return HuggingFaceImporter.Open(_dir);
    }
}
