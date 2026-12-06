using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// Preview colours of the real video models (#1010, #837): a short text-to-video run with <see cref="VideoGenerationOptions.PreviewInterval"/>
/// = 1, the last step's preview of every latent frame (ComfyUI's latent RGB factors, <c>VideoLatentRgbFactors</c>) against the decoded frames
/// that latent frame covers, box-filtered to latent size. Models in ~/models/video: Wan2.1-T2V-1.3B-Diffusers, Wan2.2-TI2V-5B-Diffusers,
/// hunyuan-video-gguf/hunyuan-video-t2v-720p-Q4_K_M.gguf with the HunyuanVideo folder, LTX-Video-0.9.5, mochi-1-preview. No references
/// needed; skips when the model or the GPU is missing (CUDA cases need SHARPLIGHT_TEST_CUDA=1). <c>SHARPLIGHT_VIDEO_TEST_OUTPUT</c> writes the
/// preview / decoded PNG pairs.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class VideoPreviewColourTests
{
    private const string Prompt = "A red fox runs through a snowy forest under a bright blue sky, green fir trees, sunlight, realistic";

    public static TheoryData<string, string> Cases()
    {
        var data = new TheoryData<string, string>();
        foreach (string family in new[] { "wan2.1", "wan2.2", "hunyuan-video", "ltx-0.9.5", "mochi" })
        {
            data.Add(family, "cuda");
            data.Add(family, "vulkan");
        }

        return data;
    }

    private static string HunyuanFolder => Path.Combine(Env.VideoRoot, "HunyuanVideo");

    private static string ModelPath(string family) => Path.Combine(Env.VideoRoot, family switch
    {
        "wan2.1" => "Wan2.1-T2V-1.3B-Diffusers",
        "wan2.2" => "Wan2.2-TI2V-5B-Diffusers",
        "hunyuan-video" => Path.Combine("hunyuan-video-gguf", "hunyuan-video-t2v-720p-Q4_K_M.gguf"),
        "ltx-0.9.5" => "LTX-Video-0.9.5",
        _ => "mochi-1-preview",
    });

    private static bool Present(string family) => family switch
    {
        "hunyuan-video" => File.Exists(ModelPath(family)) && File.Exists(Path.Combine(HunyuanFolder, "vae", "config.json")),
        _ => File.Exists(Path.Combine(ModelPath(family), "transformer", "config.json")) && File.Exists(Path.Combine(ModelPath(family), "vae", "config.json")),
    };

    /// <summary>Size, frames (1 + t k for the VAE's temporal factor t) and steps of the run: small, but at the model's usual aspect.</summary>
    private static (int Width, int Height, int Frames, int Steps) Run(string family) => family switch
    {
        "ltx-0.9.5" => (768, 512, 17, 30),
        "mochi" => (848, 480, 19, 30),
        _ => (832, 480, 17, 20),
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task LastPreviewFollowsTheDecodedFrames(string family, string device)
    {
        var slot = Present(family) ? Env.Device(device) : null;
        Assert.SkipWhen(slot is null, $"{family} ({ModelPath(family)}) or a {device} GPU missing");
        using var model = family == "hunyuan-video"
            ? Env.Load(ModelPath(family), slot!, new Dictionary<string, string> { [AuxiliaryRoles.TextEncoder] = HunyuanFolder, [AuxiliaryRoles.Vae] = HunyuanFolder })
            : Env.Load(ModelPath(family), slot!);
        using var generator = Env.Clients.Create<IVideoGenerator>(model);
        var (width, height, frames, steps) = Run(family);
        var options = new VideoGenerationOptions { Width = width, Height = height, Frames = frames, Steps = steps, Seed = 42, PreviewInterval = 1 };
        IReadOnlyList<RgbImage>? preview = null;
        int previews = 0;
        VideoGenerationResult? result = null;
        await foreach (var update in generator.GenerateStreamingAsync(new VideoGenerationRequest { Prompt = Prompt }, options, TestContext.Current.CancellationToken))
        {
            if (update.Phase == VideoGenerationPhase.Denoising && update.Preview is { } clip)
            {
                preview = clip.Frames;
                previews++;
            }

            result ??= update.Result;
        }

        Assert.NotNull(result);
        Assert.Equal(steps, previews);
        Assert.NotNull(preview);
        string output = Environment.GetEnvironmentVariable("SHARPLIGHT_VIDEO_TEST_OUTPUT") ?? "";
        var colours = PreviewColours.Compare(preview, result.Video.Frames, family, output);
        TestContext.Current.SendDiagnosticMessage(
            $"{family} {device} previews ({preview.Count} latent frames, {preview[0].Width}×{preview[0].Height}): PSNR worst {colours.WorstPsnr:F1} dB, " +
            $"mean {colours.MeanPsnr:F1} dB against the box-filtered decoded frames, worst channel-mean error {colours.WorstMeanError:F1} / 255");
        // #1010 on CUDA (RTX 5090): Wan 2.1 20.7 dB / 6.7, Wan 2.2 21.0 / 19.4, HunyuanVideo 23.2 / 11.7, LTX 0.9.5 20.1 / 23.0 (its decoded sky
        // clips, the preview stays below); before #1010's tables Wan 2.2 tinted its later frames (34.6) and LTX 0.9.5 gave noise (10.0 dB / 68.3).
        Assert.True(colours.WorstMeanError < 25, $"preview tint: a channel mean is {colours.WorstMeanError:F1} / 255 off");
        Assert.True(colours.WorstPsnr > 15, $"preview: worst PSNR {colours.WorstPsnr:F1} dB");
    }
}
