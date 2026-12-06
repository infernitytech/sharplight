using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.VideoGeneration;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// Step previews of the video families (#837): the VAEs' latent RGB factors (ComfyUI's, <see cref="VideoLatentRgbFactors"/>) and one preview
/// image per latent frame at every step with <see cref="VideoGenerationOptions.PreviewInterval"/> = 1 on the tiny pipelines.
/// </summary>
public sealed class VideoPreviewTests
{
    public static TheoryData<string> Families => ["wan-t2v", "wan-ti2v", "hunyuan-video", "ltx", "mochi"];

    private static string Folder(string family) => family switch
    {
        "wan-t2v" => Path.Combine(Env.TinyWan, "t2v"),
        "wan-ti2v" => Path.Combine(Env.TinyWan, "ti2v"),
        "hunyuan-video" => Path.Combine(Env.VideoRoot, "tiny-random-hunyuan-video"),
        "ltx" => Path.Combine(Env.VideoRoot, "tiny-random-ltx"),
        _ => Path.Combine(Env.VideoRoot, "tiny-random-mochi"),
    };

    [Fact]
    public void FactorTablesCoverTheReleasedVaes()
    {
        Assert.Equal((16 + 1) * 3, VideoLatentRgbFactors.Wan21.Length);
        Assert.Equal((48 + 1) * 3, VideoLatentRgbFactors.Wan22.Length);
        Assert.Equal((16 + 1) * 3, VideoLatentRgbFactors.HunyuanVideo.Length);
        Assert.Equal((128 + 1) * 3, VideoLatentRgbFactors.Ltxv.Length);
        Assert.Equal((12 + 1) * 3, VideoLatentRgbFactors.Mochi.Length);
        Assert.Equal(VideoLatentRgbFactors.Wan21.Length, VideoLatentRgbFactors.Wan21LaterFrames.Length);
        Assert.Equal(VideoLatentRgbFactors.Wan22.Length, VideoLatentRgbFactors.Wan22LaterFrames.Length);
        Assert.Equal(VideoLatentRgbFactors.Ltxv.Length, VideoLatentRgbFactors.Ltxv095.Length);
        // LTX-Video: the 0.9.5+ VAEs (residual upsamplers) have their own latent space (#1010).
        Assert.Same(VideoLatentRgbFactors.Ltxv, VideoLatentRgbFactors.LtxvFor([]));
        Assert.Same(VideoLatentRgbFactors.Ltxv, VideoLatentRgbFactors.LtxvFor([false, false, false]));
        Assert.Same(VideoLatentRgbFactors.Ltxv095, VideoLatentRgbFactors.LtxvFor([true, true, true]));
        // A VAE with another channel count (tiny test VAEs, fine-tunes with other latents) gets none; metadata factors win.
        Assert.Same(VideoLatentRgbFactors.Wan21, VideoLatentRgbFactors.For(VideoLatentRgbFactors.Wan21, 16));
        Assert.Null(VideoLatentRgbFactors.For(VideoLatentRgbFactors.Wan21, 4));
        float[] own = [1f, 0f, 0f, 0f, 0f, 0f];
        Assert.Same(own, VideoLatentRgbFactors.For(VideoLatentRgbFactors.Wan21, 16, own));
    }

    [Fact]
    public void Wan21FactorsGiveGreyForTheMeanLatent()
    {
        // Sanity check of the latent space: a zero (= the VAE's mean) latent maps to the bias, a dim neutral colour.
        foreach (var factors in new[] { VideoLatentRgbFactors.Wan21, VideoLatentRgbFactors.Wan21LaterFrames })
        {
            var image = LatentPreview.Render(new float[16], 16, 1, 1, factors);
            Assert.All(image.Rgb.ToArray(), b => Assert.InRange(b, 64, 160));
        }
    }

    [Theory]
    [MemberData(nameof(Families))]
    public async Task PreviewsGiveOneImagePerLatentFrame(string family)
    {
        string root = Folder(family);
        Assert.SkipUnless(File.Exists(Path.Combine(root, "reference", "index.json")), $"{root} missing");
        using var model = Env.Load(Path.Combine(root, "diffusers"), Env.Cpu());
        var vae = model.Description.Component(ModelComponentRoles.Vae);
        int channels = vae.ConfigValue(DiffusionConfigKeys.LatentChannels, 16);
        bool released = family == "mochi";
        // The tiny Mochi VAE has the release's 12 channels and gets ComfyUI's factors through the adapter; the other tiny VAEs have fewer
        // channels than their releases, so they get none, and the test passes its own.
        Assert.Equal(released, vae.Config.ContainsKey(DiffusionConfigKeys.LatentRgbFactors));
        float[]? factors = released ? null : [.. Enumerable.Range(0, (channels + 1) * 3).Select(i => (i % 7 - 3) * 0.1f)];
        using var generator = new VideoDiffusionGenerator(model, factors);

        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(root, "reference", "index.json")));
        var index = document.RootElement;
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        int frames = index.GetProperty("frames").GetInt32();
        int spatial = vae.ConfigValue(DiffusionConfigKeys.Downscale, 8);
        int temporal = vae.ConfigValue(VideoConfigKeys.TemporalDownscale, 4);
        int latentFrames = (frames - 1) / temporal + 1;
        var options = new VideoGenerationOptions { Width = width, Height = height, Frames = frames, Steps = 2, Seed = 5, PreviewInterval = 1 };
        int denoising = 0;
        VideoGenerationResult? result = null;
        await foreach (var update in generator.GenerateStreamingAsync(new VideoGenerationRequest { Prompt = index.GetProperty("prompt").GetString()! }, options,
            TestContext.Current.CancellationToken))
        {
            if (update.Phase == VideoGenerationPhase.Denoising)
            {
                denoising++;
                Assert.NotNull(update.Preview);
                Assert.Equal(latentFrames, update.Preview.Frames.Count);
                Assert.All(update.Preview.Frames, p =>
                {
                    Assert.Equal(width / spatial, p.Width);
                    Assert.Equal(height / spatial, p.Height);
                });
                // Not a flat image: the factors see the latents.
                Assert.True(update.Preview.Frames[0].Rgb.ToArray().Distinct().Count() > 1, $"{family}: flat preview");
            }

            result ??= update.Result;
        }

        Assert.True(denoising >= 2, $"{family}: {denoising} denoising updates");
        Assert.NotNull(result);
        Assert.Equal(frames, result.Video.Frames.Count);
    }
}
