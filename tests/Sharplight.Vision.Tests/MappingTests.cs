using Sharplight.Import.Gguf;
using Sharplight.Import.HuggingFace;
using Sharplight.Tensors;

namespace Sharplight.Vision.Tests;

/// <summary>The Hugging Face importer and the GGUF mmproj importer must produce the same canonical vision description.</summary>
public class MappingTests
{
    private static bool Have(string p) => File.Exists(p) || Directory.Exists(p);

    [Fact]
    public void Hf_and_mmproj_give_the_same_canonical_tower()
    {
        Assert.SkipUnless(Have(Env.Hf08) && Have(Env.Mmproj08), "Qwen3.5-0.8B HF checkpoint or its converted mmproj (.work/mmproj-0.8B-f32.gguf) not available");
        using var _ = new Disposer(out var res);
        var hf = HuggingFaceImporter.Open(Env.Hf08);
        var gg = GgufImporter.Open(Env.Mmproj08);
        res.AddRange(hf.OwnedResources);
        res.AddRange(gg.OwnedResources);

        Assert.Equal("qwen3_5", gg.Architecture);
        var ph = VisionParameters.FromMetadata(hf.Metadata, "qwen3_5.vision.")!;
        var pg = VisionParameters.FromMetadata(gg.Metadata, "qwen3_5.vision.")!;
        Assert.Equal(ph with { ImageMean = [], ImageStd = [] }, pg with { ImageMean = [], ImageStd = [] });
        Assert.Equal(ph.ImageMean, pg.ImageMean);
        Assert.Equal(ph.ImageStd, pg.ImageStd);

        var hw = hf.Weights.Where(k => k.Key.StartsWith("vision.")).ToDictionary(k => k.Key, k => k.Value);
        var gw = gg.Weights.ToDictionary(k => k.Key, k => k.Value);
        Assert.Equal(hw.Keys.Order(), gw.Keys.Order());
        double worst = 0;
        foreach (var (name, h) in hw)
        {
            var g = gw[name];
            Assert.Equal(h.Shape.ToString(), g.Shape.ToString());
            var a = HfTransforms.DecodeF32(h);
            var b = HfTransforms.DecodeF32(g);
            double maxDiff = 0;
            for (int i = 0; i < a.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(a[i] - b[i]));
            }

            worst = Math.Max(worst, maxDiff);
            Assert.True(maxDiff == 0, $"{name}: max |hf - gguf| = {maxDiff}");
        }
        Console.Error.WriteLine($"HF vs mmproj: {hw.Count} canonical vision weights identical (max diff {worst}), hyper-parameters equal");
    }

    /// <summary>
    /// The tiny MiniCPM-V 4.6 and 4.7 checkpoints (with and without the ViT merger) read from safetensors give the canonical tower of their llama.cpp
    /// mmproj: the same vision parameters (4.7: canvas image positions) and the same tensors, bit for bit (#142, #258).
    /// </summary>
    [Theory]
    [InlineData("tiny-random-minicpmv4_6")]
    [InlineData("tiny-random-minicpmv4_6-4x")]
    [InlineData("tiny-random-minicpmv4_7")]
    [InlineData("tiny-random-minicpmv4_7-4x")]
    public void Minicpmv4_6_safetensors_give_the_mmproj_tower(string name) => CompareMiniCpmVTowers(name, textScaledInGguf: false);

    // textScaledInGguf: the legacy resampler mmproj scales the image rows with the text embeddings (its proj is divided by scale_emb), the HF
    // checkpoint leaves them unscaled; the canonical towers are otherwise equal.
    private static void CompareMiniCpmVTowers(string name, bool textScaledInGguf)
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string dir = Path.Combine(home, "models/hf", name);
        string mmproj = Path.Combine(home, "models/gguf", $"mmproj-{name}-f32.gguf");
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "model.safetensors")) && File.Exists(mmproj), $"{name} or its mmproj not available");
        using var _ = new Disposer(out var res);
        var hf = HuggingFaceImporter.Open(dir);
        var gg = GgufImporter.Open(mmproj);
        res.AddRange(hf.OwnedResources);
        res.AddRange(gg.OwnedResources);
        Assert.Equal(gg.Architecture, hf.Architecture);
        string prefix = hf.Architecture + ".vision.";
        var ph = VisionParameters.FromMetadata(hf.Metadata, prefix)!;
        var pg = VisionParameters.FromMetadata(gg.Metadata, prefix)!;
        Assert.Equal(textScaledInGguf, pg.TextScaled);
        Assert.False(ph.TextScaled);
        Assert.Equal(pg with { ImageMean = [], ImageStd = [], TextScaled = false }, ph with { ImageMean = [], ImageStd = [] });
        Assert.Equal(pg.ImageMean, ph.ImageMean);
        Assert.Equal(pg.ImageStd, ph.ImageStd);

        var hw = hf.Weights.Where(k => k.Key.StartsWith("vision.", StringComparison.Ordinal)).ToDictionary(k => k.Key, k => k.Value);
        var gw = gg.Weights.ToDictionary(k => k.Key, k => k.Value);
        Assert.Equal(gw.Keys.Order(), hw.Keys.Order());
        foreach (var (key, h) in hw)
        {
            var g = gw[key];
            Assert.Equal(g.Shape.ToString(), h.Shape.ToString());
            var a = HfTransforms.DecodeF32(h);
            var b = HfTransforms.DecodeF32(g);
            double maxDiff = 0;
            for (int i = 0; i < a.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(a[i] - b[i]));
            }

            Assert.True(maxDiff == 0, $"{key}: max |hf - gguf| = {maxDiff}");
        }
    }

    /// <summary>
    /// The tiny perceiver-resampler MiniCPM-V checkpoints (openbmb's remote-code layout: 4.5 with the SigLIP tower, Llama3-V 2.5 with Idefics2's) read
    /// from safetensors give the canonical tower and resampler of the mmproj llama.cpp's legacy converter writes from the same weights: the same vision
    /// parameters and tensors, bit for bit (#172).
    /// </summary>
    [Theory]
    [InlineData("tiny-random-minicpmv4_5")]
    [InlineData("tiny-random-minicpmv2_5")]
    public void Minicpmv_resampler_safetensors_give_the_mmproj_tower(string name) => CompareMiniCpmVTowers(name, textScaledInGguf: true);

    [Fact]
    public void Mmproj_27b_has_the_canonical_tower_of_a_qwen3_vit()
    {
        Assert.SkipUnless(Have(Env.Mmproj27), "27B mmproj not available");
        var src = GgufImporter.Open(Env.Mmproj27);
        using var _ = new Disposer(src.OwnedResources);
        var p = VisionParameters.FromMetadata(src.Metadata, "qwen3_5.vision.")!;
        Assert.Equal((27, 1152, 4304, 16, 16, 2, 2, 2304, 5120), (p.LayerCount, p.HiddenSize, p.FfnHiddenSize, p.HeadCount, p.PatchSize, p.TemporalPatchSize, p.SpatialMergeSize, p.PositionEmbeddingCount, p.OutHiddenSize));
        Assert.Equal(72, p.HeadDim);
        Assert.Equal(new Shape(1152, 1536), src.Weights["vision.patch_embed.weight"].Shape);
        Assert.Equal(new Shape(3456, 1152), src.Weights["vision.layers.26.attention.qkv.weight"].Shape);
        Assert.Equal(new Shape(5120, 4608), src.Weights["vision.merger.down.weight"].Shape);
        Assert.Equal(27 * 12 + 9, src.Weights.Count);
    }
}
