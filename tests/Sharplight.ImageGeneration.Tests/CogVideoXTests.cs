using System.Diagnostics;
using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.VideoGeneration;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// CogVideoX 2B and 5B (THUDM diffusers folders in ~/models/video/CogVideoX-2b / -5b) on a GPU against diffusers references
/// (tools/make-cogvideox-references.py: f32 on CUDA, 49 frames at 720×480, 20 DDIM steps, guidance 6, the same initial latents) in
/// ~/models/video/cogvideox-2b-reference / cogvideox-5b-reference: the tokenizer, the T5 conditioning, one transformer evaluation and
/// the whole text-to-video run. Skips when the model, the references or the GPU are missing (CUDA cases need SHARPLIGHT_TEST_CUDA=1).
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class CogVideoXTests
{
    public static TheoryData<string, string> Cases()
    {
        var data = new TheoryData<string, string>();
        foreach (string variant in new[] { "2b", "5b" })
        {
            data.Add(variant, "vulkan");
            data.Add(variant, "cuda");
        }

        return data;
    }

    private static string ModelPath(string variant) => Path.Combine(Env.VideoRoot, variant == "2b" ? "CogVideoX-2b" : "CogVideoX-5b");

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

        var prediction = GraphRunner.Run(model, ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, VideoDiffusionGraphs.Prediction, 0, Dimensions(index),
            (VideoDiffusionGraphs.Latent, Tensor(variant, "noise")),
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
        using var model = Env.Load(ModelPath(variant), slot!);
        using var generator = Env.Clients.Create<IVideoGenerator>(model);
        var index = Index(variant);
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
            InitialNoise = Tensor(variant, "noise"),
        };
        var stopwatch = Stopwatch.StartNew();
        var result = await generator.GenerateAsync(request, options, TestContext.Current.CancellationToken);
        double seconds = stopwatch.Elapsed.TotalSeconds;
        var expected = Tensor(variant, "video");
        int frameValues = 3 * width * height;
        Assert.Equal(expected.Length / frameValues, result.Frames.Count);
        double worst = double.MaxValue, sum = 0;
        for (int f = 0; f < result.Frames.Count; f++)
        {
            var reference = PlanarImage.FromPlanar(expected.AsSpan(f * frameValues, frameValues), width, height, 0f, 1f);
            double psnr = Env.Psnr(result.Frames[f].Rgb.AsArray(), reference.Rgb.AsArray());
            worst = Math.Min(worst, psnr);
            sum += psnr;
        }

        TestContext.Current.SendDiagnosticMessage(
            $"CogVideoX-{variant} {device} {width}x{height}x{result.Frames.Count}: {seconds:F1} s (incl. compilation), worst frame {worst:F1} dB, mean {sum / result.Frames.Count:F1} dB");
        Assert.True(worst > 25, $"CogVideoX-{variant}: worst frame PSNR {worst:F1} dB");
    }
}
