using System.Diagnostics;
using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// CogVideoX 2B, 5B, 5B-I2V, 1.5-5B and 1.5-5B-I2V (THUDM diffusers folders in ~/models/video/CogVideoX-2b, -5b, -5b-I2V, CogVideoX1.5-5B,
/// CogVideoX1.5-5B-I2V) on a GPU against diffusers references (tools/make-cogvideox-references.py: f32 on CUDA, 20 DDIM steps, guidance 6,
/// the same initial latents; 1.0 at 49 frames 720×480, 1.5 at the size the references were written for) in
/// ~/models/video/cogvideox-{variant}-reference: the tokenizer, the T5 conditioning, one transformer evaluation, the start image's VAE
/// latents (image-to-video) and the whole run; for 2b / 5b also the forced spatial-tile decode against diffusers' enable_tiling()
/// (cogvideox-{variant}-tiled-reference, #836) and the latent RGB previews against the decoded frames. Skips when the model, the references or the GPU are missing (CUDA cases need SHARPLIGHT_TEST_CUDA=1).
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class CogVideoXTests
{
    public static TheoryData<string, string> Cases()
    {
        var data = new TheoryData<string, string>();
        foreach (string variant in new[] { "2b", "5b", "5b-i2v", "1.5-5b", "1.5-5b-i2v" })
        {
            data.Add(variant, "vulkan");
            data.Add(variant, "cuda");
        }

        return data;
    }

    private static string ModelPath(string variant) => Path.Combine(Env.VideoRoot, variant switch
    {
        "2b" => "CogVideoX-2b",
        "5b" => "CogVideoX-5b",
        "5b-i2v" => "CogVideoX-5b-I2V",
        "1.5-5b" => "CogVideoX1.5-5B",
        _ => "CogVideoX1.5-5B-I2V",
    });

    private static bool ImageToVideo(string variant) => variant.EndsWith("-i2v", StringComparison.Ordinal);

    /// <summary>The transformer input of the references: the noise, for image-to-video with the start image's latents (older 2b / 5b references: the noise).</summary>
    private static float[] TransformerInput(string variant)
        => File.Exists(Path.Combine(Reference(variant), "transformer_latent.f32")) ? Tensor(variant, "transformer_latent") : Tensor(variant, "noise");

    private static byte[] StartImage(string variant) => File.ReadAllBytes(Path.Combine(Reference(variant), "image.rgb"));

    private static string Reference(string variant) => Path.Combine(Env.VideoRoot, $"cogvideox-{variant}-reference", "reference");

    private static float[] Tensor(string variant, string name) => Env.ReadFloats(Path.Combine(Reference(variant), name + ".f32"));

    private static JsonElement Index(string variant)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Reference(variant), "index.json")));
        return document.RootElement.Clone();
    }

    private static Runtime.DeviceSlot? Gpu(string variant, string device)
        => Directory.Exists(ModelPath(variant)) && File.Exists(Path.Combine(Reference(variant), "index.json")) ? Env.Device(device) : null;

    private static Dictionary<string, long> Dimensions(JsonElement index) => new()
    {
        [VideoDiffusionGraphs.FramesDimension] = (index.GetProperty("frames").GetInt32() - 1) / 4 + 1,
        [VideoDiffusionGraphs.Height] = index.GetProperty("height").GetInt32(),
        [VideoDiffusionGraphs.Width] = index.GetProperty("width").GetInt32(),
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void GraphsMatchDiffusers(string variant, string device)
    {
        var slot = Gpu(variant, device);
        Assert.SkipWhen(slot is null, $"CogVideoX-{variant}, its references or a {device} GPU missing");
        using var model = Env.Load(ModelPath(variant), slot!);
        var index = Index(variant);
        var tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        foreach (var (prompt, name) in new[] { (index.GetProperty("prompt").GetString()!, "text_hidden"), (index.GetProperty("negative_prompt").GetString()!, "negative_hidden") })
        {
            var ids = tokenizer.Encode(prompt, addSpecial: true, parseSpecial: false);
            int[] expected = [.. index.GetProperty("tokens").GetProperty(prompt).EnumerateArray().Select(t => t.GetInt32())];
            Assert.Equal(expected, ids);
            var tokens = new int[226];
            ids.CopyTo(tokens);
            var hidden = GraphRunner.Run(model, ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode, VideoDiffusionGraphs.Hidden, 0,
                (VideoDiffusionGraphs.Tokens, tokens));
            var (maxAbs, rms) = Env.Compare(hidden, Tensor(variant, name));
            TestContext.Current.SendDiagnosticMessage($"CogVideoX-{variant} {device} T5 {name}: relative RMS {rms:E2}");
            // CUDA's native f16 prompt GEMM rounds T5-XXL's large activations to f16: 6.8e-3 by default, 2e-5 with MatrixPrecision.Full (#19).
            double bound = device == "cuda" ? 1e-2 : 5e-3;
            Assert.True(rms < bound, $"T5 {name}: max {maxAbs}, relative RMS {rms}");
        }

        if (ImageToVideo(variant))
        {
            byte[] rgb = StartImage(variant);
            int pixels = rgb.Length / 3;
            var planes = new float[rgb.Length];
            for (int i = 0; i < pixels; i++)
            {
                for (int c = 0; c < 3; c++)
                {
                    planes[c * pixels + i] = rgb[3 * i + c] / 255f;
                }
            }

            var encoded = GraphRunner.Run(model, ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeEncode, VideoDiffusionGraphs.Latent, 0, Dimensions(index),
                (VideoDiffusionGraphs.Image, planes));
            var (encodeMax, encodeRms) = Env.Compare(encoded, Tensor(variant, "image_latent"));
            TestContext.Current.SendDiagnosticMessage($"CogVideoX-{variant} {device} VAE encode: relative RMS {encodeRms:E2}");
            Assert.True(encodeRms < 5e-3, $"VAE encode: max {encodeMax}, relative RMS {encodeRms}");
        }

        var prediction = GraphRunner.Run(model, ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, VideoDiffusionGraphs.Prediction, 0, Dimensions(index),
            (VideoDiffusionGraphs.Latent, TransformerInput(variant)),
            (VideoDiffusionGraphs.Timestep, new[] { index.GetProperty("transformer_timestep").GetSingle() }),
            (VideoDiffusionGraphs.Context, Tensor(variant, "text_hidden")));
        var (transformerMax, transformerRms) = Env.Compare(prediction, Tensor(variant, "transformer_out"));
        TestContext.Current.SendDiagnosticMessage($"CogVideoX-{variant} {device} transformer: relative RMS {transformerRms:E2}");
        Assert.True(transformerRms < 5e-3, $"transformer: max {transformerMax}, relative RMS {transformerRms}");
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task TextToVideoMatchesDiffusers(string variant, string device)
    {
        var slot = Gpu(variant, device);
        Assert.SkipWhen(slot is null, $"CogVideoX-{variant}, its references or a {device} GPU missing");
        await RunAgainstReference(variant, variant, slot!, device, tiledDecode: null);
    }

    public static TheoryData<string, string> TiledCases()
    {
        var data = new TheoryData<string, string>();
        foreach (string variant in new[] { "2b", "5b" })
        {
            data.Add(variant, "vulkan");
            data.Add(variant, "cuda");
        }

        return data;
    }

    /// <summary>
    /// The forced spatial-tile decode (<see cref="VideoGenerationOptions.TiledDecode"/>, #767 / #836) against diffusers with
    /// <c>pipe.vae.enable_tiling()</c> (make-cogvideox-references.py --tiling) in ~/models/video/cogvideox-{variant}-tiled-reference.
    /// </summary>
    [Theory]
    [MemberData(nameof(TiledCases))]
    public async Task TiledDecodeMatchesDiffusers(string variant, string device)
    {
        string reference = variant + "-tiled";
        var slot = Directory.Exists(ModelPath(variant)) && File.Exists(Path.Combine(Reference(reference), "index.json")) ? Env.Device(device) : null;
        Assert.SkipWhen(slot is null, $"CogVideoX-{variant}, its tiled references or a {device} GPU missing");
        Assert.True(Index(reference).GetProperty("tiling").GetBoolean(), "the reference was not written with --tiling");
        await RunAgainstReference(variant, reference, slot!, device, tiledDecode: true);
    }

    public static TheoryData<string, string> PreviewCases() => TiledCases();

    /// <summary>
    /// The latent RGB preview factors (#767, tools/fit-cogvideox-latent-rgb.py) on a real run (#836): the last step's preview of every
    /// latent frame against the decoded frame it starts (latent frame k ↔ frame max(4k − 3, 0)), box-filtered to the latent size.
    /// SHARPLIGHT_VIDEO_TEST_OUTPUT writes both as PNGs.
    /// </summary>
    [Theory]
    [MemberData(nameof(PreviewCases))]
    public async Task PreviewColoursFollowTheDecodedFrames(string variant, string device)
    {
        var slot = Gpu(variant, device);
        Assert.SkipWhen(slot is null, $"CogVideoX-{variant}, its references or a {device} GPU missing");
        using var model = Env.Load(ModelPath(variant), slot!);
        using var generator = Env.Clients.Create<IVideoGenerator>(model);
        var index = Index(variant);
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        int steps = index.GetProperty("steps").GetInt32();
        var options = new VideoGenerationOptions
        {
            Width = width,
            Height = height,
            Frames = index.GetProperty("frames").GetInt32(),
            Steps = steps,
            GuidanceScale = index.GetProperty("guidance_scale").GetSingle(),
            InitialNoise = Tensor(variant, "noise"),
            PreviewInterval = steps,
        };
        var request = new VideoGenerationRequest { Prompt = index.GetProperty("prompt").GetString()!, NegativePrompt = index.GetProperty("negative_prompt").GetString() };
        IReadOnlyList<RgbImage>? preview = null;
        VideoGenerationResult? result = null;
        await foreach (var update in generator.GenerateStreamingAsync(request, options, TestContext.Current.CancellationToken))
        {
            if (update.Phase == VideoGenerationPhase.Denoising)
            {
                preview = update.Preview?.Frames ?? preview;
            }
            result ??= update.Result;
        }

        Assert.NotNull(preview);
        Assert.NotNull(result);
        string output = Environment.GetEnvironmentVariable("SHARPLIGHT_VIDEO_TEST_OUTPUT") ?? "";
        double worst = double.MaxValue, worstMean = 0;
        for (int k = 0; k < preview.Count; k++)
        {
            var frame = result.Video.Frames[Math.Max(4 * k - 3, 0)];
            var small = BoxDownscale(frame, preview[k].Width, preview[k].Height);
            byte[] rgb = preview[k].Rgb.AsArray();
            double psnr = Env.Psnr(rgb, small.Rgb.AsArray());
            // Mean colour per channel, 0..255: the tint a viewer sees.
            double meanError = Enumerable.Range(0, 3).Max(c => Math.Abs(ChannelMean(rgb, c) - ChannelMean(small.Rgb.AsArray(), c)));
            worst = Math.Min(worst, psnr);
            worstMean = Math.Max(worstMean, meanError);
            if (output.Length > 0)
            {
                Directory.CreateDirectory(output);
                File.WriteAllBytes(Path.Combine(output, $"cogvideox-{variant}-preview-{k:D2}.png"), PngCodec.Encode(preview[k]).ToArray());
                File.WriteAllBytes(Path.Combine(output, $"cogvideox-{variant}-decoded-{k:D2}.png"), PngCodec.Encode(small).ToArray());
            }
        }

        TestContext.Current.SendDiagnosticMessage(
            $"CogVideoX-{variant} {device} previews: worst PSNR {worst:F1} dB against the box-filtered decoded frames, worst channel-mean error {worstMean:F1} / 255");
        // #836 on CUDA: 5B 9.8 / 255 (23.6 dB); the 2B's reference video is a dark saturated green texture (blue clipped at 0) whose green
        // the linear fit lifts by 22.1 / 255 (24.6 dB), right hue and structure.
        Assert.True(worstMean < 25, $"preview tint: a channel mean is {worstMean:F1} / 255 off");
        Assert.True(worst > 15, $"preview: worst PSNR {worst:F1} dB");
    }

    private static double ChannelMean(byte[] rgb, int channel)
    {
        double sum = 0;
        for (int i = channel; i < rgb.Length; i += 3)
        {
            sum += rgb[i];
        }

        return sum / (rgb.Length / 3);
    }

    /// <summary>An RGB image box-filtered down by whole factors.</summary>
    private static RgbImage BoxDownscale(RgbImage image, int width, int height)
    {
        int fx = image.Width / width, fy = image.Height / height;
        byte[] source = image.Rgb.AsArray();
        var target = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                for (int c = 0; c < 3; c++)
                {
                    int sum = 0;
                    for (int dy = 0; dy < fy; dy++)
                    {
                        for (int dx = 0; dx < fx; dx++)
                        {
                            sum += source[((y * fy + dy) * image.Width + x * fx + dx) * 3 + c];
                        }
                    }

                    target[(y * width + x) * 3 + c] = (byte)((sum + fx * fy / 2) / (fx * fy));
                }
            }
        }

        return new RgbImage(width, height, target);
    }

    private static async Task RunAgainstReference(string variant, string reference, Runtime.DeviceSlot slot, string device, bool? tiledDecode)
    {
        using var model = Env.Load(ModelPath(variant), slot);
        using var generator = Env.Clients.Create<IVideoGenerator>(model);
        var index = Index(reference);
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        var request = new VideoGenerationRequest
        {
            Prompt = index.GetProperty("prompt").GetString()!,
            NegativePrompt = index.GetProperty("negative_prompt").GetString(),
            Image = ImageToVideo(variant) ? new RgbImage(width, height, StartImage(reference)) : null,
        };
        var options = new VideoGenerationOptions
        {
            Width = width,
            Height = height,
            Frames = index.GetProperty("frames").GetInt32(),
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance_scale").GetSingle(),
            InitialNoise = Tensor(reference, "noise"),
            TiledDecode = tiledDecode,
        };
        var stopwatch = Stopwatch.StartNew();
        var result = await generator.GenerateAsync(request, options, TestContext.Current.CancellationToken);
        double seconds = stopwatch.Elapsed.TotalSeconds;
        var expected = Tensor(reference, "video");
        int frameValues = 3 * width * height;
        Assert.Equal(expected.Length / frameValues, result.Video.Frames.Count);
        double worst = double.MaxValue, sum = 0;
        for (int f = 0; f < result.Video.Frames.Count; f++)
        {
            var referenceFrame = RgbImage.FromPlanar(expected.AsSpan(f * frameValues, frameValues), width, height, 0f, 1f);
            double psnr = Env.Psnr(result.Video.Frames[f].Rgb.AsArray(), referenceFrame.Rgb.AsArray());
            worst = Math.Min(worst, psnr);
            sum += psnr;
        }

        TestContext.Current.SendDiagnosticMessage(
            $"CogVideoX-{reference} {device} {width}x{height}x{result.Video.Frames.Count}: {seconds:F1} s (incl. compilation), worst frame {worst:F1} dB, mean {sum / result.Video.Frames.Count:F1} dB");
        Assert.True(worst > 25, $"CogVideoX-{reference}: worst frame PSNR {worst:F1} dB");
    }
}
