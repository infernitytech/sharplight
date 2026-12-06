using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// A real multi-ControlNet pair (#1012): SD 1.5 with lllyasviel/control_v11p_sd15_canny (role <c>controlnet</c>,
/// <c>~/models/sd/controlnet/sd15-canny</c>) and control_v11f1p_sd15_depth (role <c>controlnet:2</c>, <c>~/models/sd/controlnet/sd15-depth</c>)
/// against diffusers' StableDiffusionControlNetPipeline with a MultiControlNetModel (tools/make-controlnet-references.py in multi mode: float32 on
/// CUDA, Euler, 20 steps, shared initial noise, the model cards' Canny and depth maps; references in
/// <c>~/models/sd/controlnet-reference/sd15-canny-depth</c>): one <c>denoise_control</c> evaluation with both ControlNets (two rows, per-row scales)
/// on the CPU, Vulkan and CUDA (with <c>SHARPLIGHT_TEST_CUDA=1</c>), and the whole image with both ControlNets and with per-net step ranges on the
/// GPUs. Skips without the files.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class MultiControlNetTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string Canny = Path.Combine(Home, "models/sd/controlnet/sd15-canny");
    private static readonly string Depth = Path.Combine(Home, "models/sd/controlnet/sd15-depth");
    private static readonly string Reference = Path.Combine(Home, "models/sd/controlnet-reference/sd15-canny-depth");

    public static TheoryData<string> Devices() => ["cpu", "vulkan", "cuda"];

    public static TheoryData<string, string> ImageCases()
    {
        var data = new TheoryData<string, string>();
        foreach (string device in new[] { "vulkan", "cuda" })
        {
            foreach (string run in new[] { "image", "image_range" })
            {
                data.Add(device, run);
            }
        }

        return data;
    }

    private static float[] Tensor(string name) => Env.ReadFloats(Path.Combine(Reference, name + ".f32"));

    private static (JsonElement Index, DeviceSlot Slot) Prepare(string device)
    {
        string indexPath = Path.Combine(Reference, "index.json");
        Assert.SkipUnless(File.Exists(indexPath) && Directory.Exists(Env.Sd15Diffusers) && Directory.Exists(Canny) && Directory.Exists(Depth),
            "SD 1.5, the Canny / depth ControlNets or their references missing (tools/make-controlnet-references.py --controlnet2)");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, $"no {device} device (CUDA runs with SHARPLIGHT_TEST_CUDA=1)");
        using var document = JsonDocument.Parse(File.ReadAllBytes(indexPath));
        return (document.RootElement.Clone(), slot!);
    }

    private static TaskModel Load(DeviceSlot slot)
        => Env.Load(Env.Sd15Diffusers, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Canny, [AuxiliaryRoles.ControlNet + ":2"] = Depth });

    /// <summary>One <c>denoise_control</c> evaluation: per row, each ControlNet at its own scale, residuals summed.</summary>
    [Theory]
    [MemberData(nameof(Devices))]
    public void UNetWithBothControlNetsMatchesDiffusers(string device)
    {
        var (index, slot) = Prepare(device);
        using var model = Load(slot);
        Assert.Equal(2, model.Description.Component(DiffusionGraphs.ControlNetRole).ConfigValue(DiffusionGraphs.ControlNetsConfigKey, 0));
        var dims = new Dictionary<string, long> { [DiffusionGraphs.Height] = index.GetProperty("height").GetInt32(), [DiffusionGraphs.Width] = index.GetProperty("width").GetInt32() };
        var output = GraphRunner.Run(model, DiffusionGraphs.ControlNetRole, DiffusionGraphs.DenoiseControl, DiffusionGraphs.Prediction, 2, dims,
        [
            (DiffusionGraphs.Latent, Tensor("unet_latent")), (DiffusionGraphs.Timestep, Tensor("unet_timestep")), (DiffusionGraphs.Context, Tensor("unet_context")),
            (DiffusionGraphs.ControlImage, Tensor("unet_control")), (DiffusionGraphs.ControlScale, Tensor("unet_scale")),
        ]);
        var expected = Tensor("unet_out");
        var (max, rms) = Env.Compare(output, expected);
        var (_, fromPlain) = Env.Compare(Tensor("unet_plain_out"), expected);
        TestContext.Current.SendDiagnosticMessage($"SD 1.5 Canny + depth on {device}: max {max:E2}, relative RMS {rms:E2} (the UNet alone is {fromPlain:E2} away)");
        Assert.True(rms < (device == "cpu" ? 1e-4 : 5e-3), $"{device}: max {max}, relative RMS {rms}");
        Assert.True(fromPlain > 10 * rms, $"the ControlNets barely change the prediction ({fromPlain:E2})");
    }

    /// <summary>The whole image with both ControlNets (<c>image</c>) and with per-net step ranges (<c>image_range</c>).</summary>
    [Theory]
    [MemberData(nameof(ImageCases))]
    public async Task ImageMatchesDiffusers(string device, string run)
    {
        var (index, slot) = Prepare(device);
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        var scales = index.GetProperty("scales");
        var controls = new List<ControlCondition>();
        for (int k = 0; k < 2; k++)
        {
            var condition = new ControlCondition(PngCodec.Read(Path.Combine(Reference, k == 0 ? "control.png" : "control2.png"))) { Scale = scales[k].GetSingle() };
            if (run == "image_range")
            {
                condition = condition with { Start = index.GetProperty("starts")[k].GetSingle(), End = index.GetProperty("ends")[k].GetSingle() };
            }

            controls.Add(condition);
        }

        using var model = Load(slot);
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        var result = await generator.GenerateAsync(new ImageGenerationRequest
        {
            Prompt = index.GetProperty("prompt").GetString()!,
            NegativePrompt = index.GetProperty("negative_prompt").GetString(),
            Controls = controls,
        }, new ImageGenerationOptions
        {
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance_scale").GetSingle(),
            Sampler = Samplers.Euler,
            InitialNoise = Tensor("noise"),
        }, TestContext.Current.CancellationToken);
        Assert.Equal(width, result.Images[0].Width);
        Assert.Equal(height, result.Images[0].Height);
        var expected = RgbImage.FromPlanar(Tensor(run), width, height, 0f, 1f);
        string other = run == "image" ? "image_range" : "image";
        var otherImage = RgbImage.FromPlanar(Tensor(other), width, height, 0f, 1f);
        string output = Environment.GetEnvironmentVariable("SHARPLIGHT_SD_TEST_OUTPUT") ?? "";
        if (output.Length > 0)
        {
            Directory.CreateDirectory(output);
            File.WriteAllBytes(Path.Combine(output, $"sd15-canny-depth-{run}-{device}-sharplight.png"), PngCodec.Encode(result.Images[0]).ToArray());
            File.WriteAllBytes(Path.Combine(output, $"sd15-canny-depth-{run}-diffusers.png"), PngCodec.Encode(expected).ToArray());
        }

        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), expected.Rgb.AsArray());
        double fromOther = Env.Psnr(result.Images[0].Rgb.AsArray(), otherImage.Rgb.AsArray());
        TestContext.Current.SendDiagnosticMessage($"SD 1.5 Canny + depth {run} on {device}: PSNR {psnr:F1} dB ({other}: {fromOther:F1} dB)");
        Assert.True(psnr > 30, $"{run} on {device}: PSNR {psnr:F1} dB");
        Assert.True(fromOther < psnr - 10, $"{run} on {device}: as close to {other} ({fromOther:F1} dB)");
    }
}
