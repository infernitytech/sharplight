using System.Diagnostics;
using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.VideoGeneration;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// Mochi 1 preview (genmo's diffusers folder in ~/models/video/mochi-1-preview) on a GPU against diffusers references
/// (tools/make-mochi-references.py: f32 on CUDA, 19 frames at 848×480, 20 steps, guidance 4.5, the same initial latents) in
/// ~/models/video/mochi-1-preview-reference: the tokenizer, the masked T5 conditioning, one transformer evaluation and the whole
/// text-to-video run. Skips when the model, the references or the GPU are missing (CUDA cases need SHARPLIGHT_TEST_CUDA=1).
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class MochiTests
{
    public static TheoryData<string> Devices() => ["vulkan", "cuda"];

    private static string ModelPath => Path.Combine(Env.VideoRoot, "mochi-1-preview");

    private static string Reference => Path.Combine(Env.VideoRoot, "mochi-1-preview-reference", "reference");

    private static float[] Tensor(string name) => Env.ReadFloats(Path.Combine(Reference, name + ".f32"));

    private static JsonElement Index()
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Reference, "index.json")));
        return document.RootElement.Clone();
    }

    private static Runtime.DeviceSlot? Gpu(string device)
        => File.Exists(Path.Combine(ModelPath, "transformer", "diffusion_pytorch_model.safetensors.index.json")) && File.Exists(Path.Combine(Reference, "index.json"))
            ? Env.Device(device)
            : null;

    private static Dictionary<string, long> Dimensions(JsonElement index) => new()
    {
        [VideoDiffusionGraphs.FramesDimension] = (index.GetProperty("frames").GetInt32() - 1) / 6 + 1,
        [VideoDiffusionGraphs.Height] = index.GetProperty("height").GetInt32(),
        [VideoDiffusionGraphs.Width] = index.GetProperty("width").GetInt32(),
    };

    [Theory]
    [MemberData(nameof(Devices))]
    public void GraphsMatchDiffusers(string device)
    {
        var slot = Gpu(device);
        Assert.SkipWhen(slot is null, $"mochi-1-preview, its references or a {device} GPU missing");
        using var model = Env.Load(ModelPath, slot!);
        var index = Index();
        var tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        foreach (var (prompt, name) in new[] { (index.GetProperty("prompt").GetString()!, "text"), (index.GetProperty("negative_prompt").GetString()!, "negative") })
        {
            var ids = tokenizer.Encode(prompt, addSpecial: true, parseSpecial: false);
            int[] expected = [.. index.GetProperty("tokens").GetProperty(prompt).EnumerateArray().Select(t => t.GetInt32())];
            Assert.Equal(expected, ids);
            var tokens = new int[256];
            ids.CopyTo(tokens);
            var hidden = GraphRunner.Run(model, ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode, VideoDiffusionGraphs.Hidden, 0,
                (VideoDiffusionGraphs.Tokens, tokens), (VideoDiffusionGraphs.TokenMask, Tensor(name + "_mask")));
            int values = ids.Length * (hidden.Length / 256);
            var (maxAbs, rms) = Env.Compare(hidden[..values], Tensor(name + "_hidden")[..values]);
            TestContext.Current.SendDiagnosticMessage($"Mochi {device} T5 {name}: relative RMS {rms:E2}");
            // As CogVideoX's T5-XXL (#19): CUDA's native f16 prompt GEMM rounds its large activations to f16.
            double bound = device == "cuda" ? 1e-2 : 5e-3;
            Assert.True(rms < bound, $"T5 {name}: max {maxAbs}, relative RMS {rms}");
        }

        var prediction = GraphRunner.Run(model, ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, VideoDiffusionGraphs.Prediction, 0, Dimensions(index),
            (VideoDiffusionGraphs.Latent, Tensor("noise")),
            (VideoDiffusionGraphs.Timestep, new[] { index.GetProperty("transformer_timestep").GetSingle() }),
            (VideoDiffusionGraphs.Context, Tensor("text_hidden")),
            (VideoDiffusionGraphs.ContextMask, Tensor("text_mask")));
        var (transformerMax, transformerRms) = Env.Compare(prediction, Tensor("transformer_out"));
        TestContext.Current.SendDiagnosticMessage($"Mochi {device} transformer: relative RMS {transformerRms:E2}");
        Assert.True(transformerRms < 5e-3, $"transformer: max {transformerMax}, relative RMS {transformerRms}");
    }

    [Theory]
    [MemberData(nameof(Devices))]
    public async Task TextToVideoMatchesDiffusers(string device)
    {
        var slot = Gpu(device);
        Assert.SkipWhen(slot is null, $"mochi-1-preview, its references or a {device} GPU missing");
        using var model = Env.Load(ModelPath, slot!);
        using var generator = Env.Clients.Create<IVideoGenerator>(model);
        var index = Index();
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        var request = new VideoGenerationRequest { Prompt = index.GetProperty("prompt").GetString()!, NegativePrompt = index.GetProperty("negative_prompt").GetString() };
        var options = new VideoGenerationOptions
        {
            Width = width,
            Height = height,
            Frames = index.GetProperty("frames").GetInt32(),
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance_scale").GetSingle(),
            InitialNoise = Tensor("noise"),
        };
        var stopwatch = Stopwatch.StartNew();
        var result = await generator.GenerateAsync(request, options, TestContext.Current.CancellationToken);
        double seconds = stopwatch.Elapsed.TotalSeconds;
        var expected = Tensor("video");
        int frameValues = 3 * width * height;
        Assert.Equal(expected.Length / frameValues, result.Video.Frames.Count);
        double worst = double.MaxValue, sum = 0;
        for (int f = 0; f < result.Video.Frames.Count; f++)
        {
            var reference = PlanarImage.FromPlanar(expected.AsSpan(f * frameValues, frameValues), width, height, 0f, 1f);
            double psnr = Env.Psnr(result.Video.Frames[f].Rgb.AsArray(), reference.Rgb.AsArray());
            worst = Math.Min(worst, psnr);
            sum += psnr;
        }

        TestContext.Current.SendDiagnosticMessage(
            $"Mochi {device} {width}x{height}x{result.Video.Frames.Count}: {seconds:F1} s (incl. compilation), worst frame {worst:F1} dB, mean {sum / result.Video.Frames.Count:F1} dB");
        Assert.True(worst > 25, $"Mochi: worst frame PSNR {worst:F1} dB");
    }
}
