using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// InstantX/FLUX.1-dev-Controlnet-Canny (diffusers folder, <c>~/models/flux/FLUX.1-dev-Controlnet-Canny</c>) as the <c>controlnet</c> auxiliary
/// source of FLUX.1-dev (city96's Q8_0 GGUF with the T5 GGUF, clip_l.safetensors and ae.safetensors as companions, as in
/// <see cref="FluxDevTests"/>) against diffusers' FluxControlNetPipeline on the very same weights (tools/make-flux-controlnet-real-references.py:
/// the GGUF transformer and T5 dequantized by diffusers, f32 (no TF32), the control latents the VAE encoder's mean; the graph evaluation on the
/// CPU, the images on CUDA) in <c>~/models/flux/controlnet-canny-reference</c>: one ControlNet + transformer evaluation at 512×512 and a whole
/// Canny-controlled image (768×768, 20 steps, guidance 3.5, scale 0.6) from the same noise, on Vulkan and on CUDA (with
/// <c>SHARPLIGHT_TEST_CUDA=1</c>). Skips when the files, the references or the device are missing.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class FluxDevControlNetTests
{
    private static readonly string Reference = Path.Combine(Env.FluxRoot, "controlnet-canny-reference");

    private static readonly string ControlNet = Path.Combine(Env.FluxRoot, "FLUX.1-dev-Controlnet-Canny");

    public static TheoryData<string> Devices => ["vulkan", "cuda"];

    private static float[] Tensor(string name) => Env.ReadFloats(Path.Combine(Reference, name + ".f32"));

    private static JsonElement Index()
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Reference, "index.json")));
        return document.RootElement.Clone();
    }

    private static Runtime.DeviceSlot? Device(string device)
        => File.Exists(Env.FluxDevGguf) && File.Exists(Env.T5XxlGguf) && Directory.Exists(ControlNet) && File.Exists(Path.Combine(Reference, "index.json"))
            ? Env.Device(device)
            : null;

    private static Tasks.TaskModel Load(Runtime.DeviceSlot slot)
    {
        string companions = Path.GetDirectoryName(Env.T5XxlGguf)!;
        return Env.Load(Env.FluxDevGguf, slot, new Dictionary<string, string>
        {
            [AuxiliaryRoles.TextEncoder] = Path.Combine(companions, "clip_l.safetensors"),
            [AuxiliaryRoles.SecondTextEncoder] = Env.T5XxlGguf,
            [AuxiliaryRoles.Vae] = Path.Combine(companions, "ae.safetensors"),
            [AuxiliaryRoles.ControlNet] = ControlNet,
        });
    }

    [Theory]
    [MemberData(nameof(Devices))]
    public void TransformerWithControlNetMatchesDiffusers(string device)
    {
        var slot = Device(device);
        Assert.SkipWhen(slot is null, $"FLUX.1-dev GGUF, the InstantX Canny ControlNet, its references or the {device} device missing (CUDA runs with SHARPLIGHT_TEST_CUDA=1)");
        using var model = Load(slot!);
        Assert.True(model.Description.Component(DiffusionGraphs.ControlNetRole).ConfigValue(DiffusionGraphs.ControlLatentConfigKey, false));
        int size = Index().GetProperty("graph_size").GetInt32();
        var dims = new Dictionary<string, long> { [DiffusionGraphs.Height] = size, [DiffusionGraphs.Width] = size };
        var prediction = GraphRunner.Run(model, DiffusionGraphs.ControlNetRole, DiffusionGraphs.DenoiseControl, DiffusionGraphs.Prediction, 1, dims,
            (DiffusionGraphs.Latent, Tensor("graph_latent")), (DiffusionGraphs.Timestep, Tensor("graph_timestep")),
            (DiffusionGraphs.Context, Tensor("graph_context")), (DiffusionGraphs.Pooled, Tensor("graph_pooled")),
            (DiffusionGraphs.Guidance, Tensor("graph_guidance")), (DiffusionGraphs.ControlLatent, Tensor("graph_control_latent")),
            (DiffusionGraphs.ControlScale, Tensor("graph_scale")));
        var expected = Tensor("graph_out");
        var (max, rms) = Env.Compare(prediction, expected);
        var (_, fromPlain) = Env.Compare(Tensor("graph_plain_out"), expected);
        TestContext.Current.SendDiagnosticMessage($"FLUX.1-dev + Canny ControlNet on {device}: max {max:E2}, relative RMS {rms:E2} (the transformer alone is {fromPlain:E2} away)");
        Assert.True(rms < 1e-2, $"{device}: max {max}, relative RMS {rms}");
        Assert.True(fromPlain > 5 * rms, $"the ControlNet barely changes the prediction ({fromPlain:E2})");
    }

    [Theory]
    [MemberData(nameof(Devices))]
    public async Task ImageMatchesDiffusers(string device)
    {
        var slot = Device(device);
        Assert.SkipWhen(slot is null, $"FLUX.1-dev GGUF, the InstantX Canny ControlNet, its references or the {device} device missing (CUDA runs with SHARPLIGHT_TEST_CUDA=1)");
        var index = Index();
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        using var model = Load(slot!);
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        Assert.True(generator.Capabilities.SupportsControl);
        var result = await generator.GenerateAsync(new ImageGenerationRequest
        {
            Prompt = index.GetProperty("prompt").GetString()!,
            Controls = [new ControlCondition(PngCodec.Read(Path.Combine(Reference, "control.png"))) { Scale = index.GetProperty("scale").GetSingle() }],
        }, new ImageGenerationOptions
        {
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance").GetSingle(),
            InitialNoise = Tensor("noise"),
        }, TestContext.Current.CancellationToken);
        Assert.Equal(width, result.Images[0].Width);
        Assert.Equal(height, result.Images[0].Height);
        var expected = RgbImage.FromPlanar(Tensor("image"), width, height, 0f, 1f);
        var uncontrolled = RgbImage.FromPlanar(Tensor("image_base"), width, height, 0f, 1f);
        string output = Environment.GetEnvironmentVariable("SHARPLIGHT_SD_TEST_OUTPUT") ?? "";
        if (output.Length > 0)
        {
            Directory.CreateDirectory(output);
            File.WriteAllBytes(Path.Combine(output, $"flux-dev-controlnet-canny-{device}-sharplight.png"), PngCodec.Encode(result.Images[0]).ToArray());
            File.WriteAllBytes(Path.Combine(output, "flux-dev-controlnet-canny-diffusers.png"), PngCodec.Encode(expected).ToArray());
            File.WriteAllBytes(Path.Combine(output, "flux-dev-controlnet-canny-uncontrolled.png"), PngCodec.Encode(uncontrolled).ToArray());
        }

        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), expected.Rgb.AsArray());
        double fromBase = Env.Psnr(result.Images[0].Rgb.AsArray(), uncontrolled.Rgb.AsArray());
        TestContext.Current.SendDiagnosticMessage($"FLUX.1-dev + Canny ControlNet on {device}: {psnr:F1} dB from diffusers, {fromBase:F1} dB from the image without control");
        Assert.True(psnr > 30, $"{device}: PSNR {psnr:F1} dB");
        Assert.True(fromBase < psnr - 10, $"the control barely changes the image ({fromBase:F1} dB from the uncontrolled one)");
    }
}
