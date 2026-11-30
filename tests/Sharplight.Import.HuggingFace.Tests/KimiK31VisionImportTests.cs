using System.Text.Json;
using System.Text.Json.Nodes;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// Kimi K3.1 (HF <c>kimi_k31</c>, #168): a checkpoint with the MoonViT tower and patchmergerv2 projector next to the Kimi-K3 text model imports the
/// text model unchanged and the tower under the canonical names of the GGUF <c>kimik31</c> mmproj (RMS norms, no biases, head_dim from
/// <c>qkv_hidden_size</c>, the bilinear position grid). The fixture is tiny-random-kimi-k31-f32 (mk_tiny_kimi_k3.py) with the tower tensors and
/// <c>vision_config</c> / <c>preprocessor_config.json</c> of tiny-random-kimi-k31-vl (mk_tiny_kimi_vl.py) added.
/// </summary>
public sealed class KimiK31VisionImportTests : IDisposable
{
    private static readonly string s_models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf");
    private static readonly string s_text = Path.Combine(s_models, "tiny-random-kimi-k31-f32");
    private static readonly string s_tower = Path.Combine(s_models, "tiny-random-kimi-k31-vl");
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "sharplight-kimi-k31-vision-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    [Fact]
    public void TowerImportsNextToTheTextModel()
    {
        Assert.SkipUnless(Directory.Exists(s_text) && File.Exists(Path.Combine(s_tower, "model.safetensors")), $"{s_text} or {s_tower} not present");
        var extra = new SafetensorsWriter();
        foreach (var (name, dtype, shape, data) in ReadTensors(Path.Combine(s_tower, "model.safetensors")))
        {
            extra.Add(name, dtype, shape, data);
        }

        SafetensorsRenamer.Copy(s_text, _dir, name => name, extra);
        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(_dir, "config.json")))!.AsObject();
        config["vision_config"] = JsonNode.Parse(File.ReadAllText(Path.Combine(s_tower, "config.json")))!["vision_config"]!.DeepClone();
        File.WriteAllText(Path.Combine(_dir, "config.json"), config.ToJsonString());
        File.Copy(Path.Combine(s_tower, "preprocessor_config.json"), Path.Combine(_dir, "preprocessor_config.json"), overwrite: true);

        var expected = HuggingFaceImporter.Open(s_text);
        var actual = HuggingFaceImporter.Open(_dir);
        Assert.Equal(expected.Weights.Keys.Order(StringComparer.Ordinal), actual.Weights.Keys.Where(k => !k.StartsWith("vision.", StringComparison.Ordinal)).Order(StringComparer.Ordinal));
        var vision = actual.Weights.Where(p => p.Key.StartsWith("vision.", StringComparison.Ordinal)).ToDictionary(p => p.Key, p => p.Value.Shape.ToString());
        Assert.Equal("[64, 588]", vision["vision.patch_embed.weight"]);
        Assert.Equal("[64, 64]", vision["vision.position_embedding.weight"]);
        Assert.Equal("[288, 64]", vision["vision.layers.0.attention.qkv.weight"]);
        Assert.Equal("[64, 96]", vision["vision.layers.1.attention.o.weight"]);
        Assert.Equal("[64]", vision["vision.merger.out_norm.weight"]);
        Assert.Equal("[256, 256]", vision["vision.merger.up.weight"]);
        Assert.Equal("[64, 256]", vision["vision.merger.down.weight"]);
        Assert.Equal(18, vision.Count);   // patch kernel, grid, trunk norm, the projector's two matrices and norm, 6 per block

        string a = actual.Architecture + ".vision.";
        Assert.Equal(24, actual.Metadata[a + "head_dim"]);
        Assert.Equal("rms", actual.Metadata[a + "norm.type"]);
        Assert.Equal("bilinear_half_pixel", actual.Metadata[a + "position_embedding.interpolation"]);
        Assert.Equal("alternating", actual.Metadata[a + "rope.layout"]);
        Assert.Equal(65536L * 14 * 14, actual.Metadata[a + "max_pixels"]);
        Assert.Equal("<|media_pad|>", actual.Metadata[a + "image_token"]);
        Assert.Equal("<|kimi_image_placeholder|>", actual.Metadata[a + "image_placeholder"]);
        Assert.Equal("kimi_k31", actual.Metadata[a + "image_prompt"]);
    }

    private static IEnumerable<(string Name, string DType, long[] Shape, byte[] Data)> ReadTensors(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        int headerLength = checked((int)BitConverter.ToUInt64(bytes, 0));
        using var header = JsonDocument.Parse(bytes.AsMemory(8, headerLength));
        foreach (var t in header.RootElement.EnumerateObject().Where(p => p.Name != "__metadata__"))
        {
            var offsets = t.Value.GetProperty("data_offsets");
            int begin = 8 + headerLength + (int)offsets[0].GetInt64();
            int end = 8 + headerLength + (int)offsets[1].GetInt64();
            yield return (t.Name, t.Value.GetProperty("dtype").GetString()!, t.Value.GetProperty("shape").EnumerateArray().Select(d => d.GetInt64()).ToArray(), bytes[begin..end]);
        }
    }
}
