using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// Multi-ControlNet for the UNet models (#841): two tiny random SD 1.5 ControlNets (roles <c>controlnet</c>, <c>controlnet:2</c>) on the tiny
/// SD 1.5 pipeline against diffusers' <c>StableDiffusionControlNetPipeline</c> with a <c>MultiControlNetModel</c> from the same noise
/// (tools/make-tiny-multi-controlnet-references.py; <c>~/models/sd/tiny-random-sd/{controlnet,controlnet2,controlnet-reference}</c>): one
/// <c>denoise_control</c> evaluation with per-row scales, the first ControlNet alone, the pair, and the pair with per-net step ranges
/// (<see cref="ControlCondition.Start"/> / <see cref="ControlCondition.End"/>), on the CPU, Vulkan and CUDA (with <c>SHARPLIGHT_TEST_CUDA=1</c>),
/// plus the <c>.slm</c> round trip. Skips without the files.
/// </summary>
public sealed class TinyMultiControlNetTests
{
    private static readonly string Pipeline = Path.Combine(Env.Tiny, "diffusers");
    private static readonly string First = Path.Combine(Env.Tiny, "controlnet");
    private static readonly string Second = Path.Combine(Env.Tiny, "controlnet2");
    private static readonly string Reference = Path.Combine(Env.Tiny, "controlnet-reference");

    public static TheoryData<string> Devices() => ["cpu", "vulkan", "cuda"];

    public static TheoryData<string, string> ImageCases()
    {
        var data = new TheoryData<string, string>();
        foreach (string device in new[] { "cpu", "vulkan", "cuda" })
        {
            foreach (string run in new[] { "single", "pair", "range" })
            {
                data.Add(device, run);
            }
        }

        return data;
    }

    private static Dictionary<string, string> Pair => new() { [AuxiliaryRoles.ControlNet] = First, [AuxiliaryRoles.ControlNet + ":2"] = Second };

    private static float[] Tensor(string name) => Env.ReadFloats(Path.Combine(Reference, name + ".f32"));

    private static ImageInput Control(string name) => PngCodec.Read(Path.Combine(Reference, name + ".png"));

    private static (JsonDocument Document, DeviceSlot Slot) Prepare(string device)
    {
        string indexPath = Path.Combine(Reference, "index.json");
        Assert.SkipUnless(File.Exists(indexPath) && Directory.Exists(Pipeline), "tiny SD 1.5 multi-ControlNet references missing (tools/make-tiny-multi-controlnet-references.py)");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, $"no {device} device (CUDA runs with SHARPLIGHT_TEST_CUDA=1)");
        return (JsonDocument.Parse(File.ReadAllBytes(indexPath)), slot!);
    }

    private static IReadOnlyList<ControlCondition> Conditions(JsonElement index, string run)
    {
        var settings = index.GetProperty(run);
        if (run == "single")
        {
            return [new ControlCondition(Control("control")) { Scale = settings.GetProperty("scale").GetSingle() }];
        }

        var scales = settings.GetProperty("scales");
        var conditions = new List<ControlCondition>();
        for (int k = 0; k < 2; k++)
        {
            var condition = new ControlCondition(Control(k == 0 ? "control" : "control2")) { Scale = scales[k].GetSingle() };
            if (settings.TryGetProperty("starts", out var starts))
            {
                condition = condition with { Start = starts[k].GetSingle(), End = settings.GetProperty("ends")[k].GetSingle() };
            }

            conditions.Add(condition);
        }

        return conditions;
    }

    private static async Task<double> Check(TaskModel model, JsonElement index, string run, string label)
    {
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        Assert.True(generator.Defaults.ControlNet);
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        var result = await generator.GenerateAsync(new ImageGenerationRequest
        {
            Prompt = index.GetProperty("prompt").GetString()!,
            NegativePrompt = index.GetProperty("negative_prompt").GetString(),
            Controls = Conditions(index, run),
        }, new ImageGenerationOptions
        {
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance").GetSingle(),
            Scheduler = Samplers.Euler,
            InitialNoise = Tensor("noise"),
        }, TestContext.Current.CancellationToken);
        Assert.Equal(width, result.Images[0].Width);
        Assert.Equal(height, result.Images[0].Height);
        var expected = PlanarImage.FromPlanar(Tensor("image_" + run), width, height, 0f, 1f);
        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), expected.Rgb.AsArray());
        var others = new[] { "base", "single", "pair", "range" }.Where(other => other != run)
            .Select(other => (other, Env.Psnr(result.Images[0].Rgb.AsArray(), PlanarImage.FromPlanar(Tensor("image_" + other), width, height, 0f, 1f).Rgb.AsArray())))
            .ToList();
        TestContext.Current.SendDiagnosticMessage($"{label}: {psnr:F1} dB from diffusers; from the other references: "
            + string.Join(", ", others.Select(o => $"{o.other} {o.Item2:F1} dB")));
        Assert.True(psnr > 40, $"{label}: PSNR {psnr:F1} dB");
        foreach (var (other, fromOther) in others)
        {
            Assert.True(fromOther < psnr - 10, $"{label}: the image is as close to image_{other} ({fromOther:F1} dB)");
        }

        return psnr;
    }

    /// <summary>One <c>denoise_control</c> evaluation with both ControlNets: per row, each ControlNet at its own scale, residuals summed.</summary>
    [Theory]
    [MemberData(nameof(Devices))]
    public void DenoiserWithTwoControlNetsMatchesDiffusers(string device)
    {
        var (document, slot) = Prepare(device);
        using var documentScope = document;
        var index = document.RootElement;
        using var model = Env.Load(Pipeline, slot, Pair);
        var component = model.Description.Component(DiffusionGraphs.ControlNetRole);
        Assert.Equal(2, component.ConfigValue(DiffusionGraphs.ControlNetsConfigKey, 0));
        Assert.True(component.ConfigValue(DiffusionGraphs.ControlPerRowConfigKey, false));
        var dims = new Dictionary<string, long> { [DiffusionGraphs.Height] = index.GetProperty("height").GetInt32(), [DiffusionGraphs.Width] = index.GetProperty("width").GetInt32() };
        var output = GraphRunner.Run(model, DiffusionGraphs.ControlNetRole, DiffusionGraphs.DenoiseControl, DiffusionGraphs.Prediction, 2, dims,
        [
            (DiffusionGraphs.Latent, Tensor("unet_latent")), (DiffusionGraphs.Timestep, Tensor("unet_timestep")), (DiffusionGraphs.Context, Tensor("unet_context")),
            (DiffusionGraphs.ControlImage, Tensor("unet_control")), (DiffusionGraphs.ControlScale, Tensor("unet_scale")),
        ]);
        var (max, rms) = Env.Compare(output, Tensor("unet_out"));
        TestContext.Current.SendDiagnosticMessage($"two ControlNets + UNet on {device}: max {max:E2}, relative RMS {rms:E2}");
        Assert.True(rms < (device == "cpu" ? 1e-4 : 5e-3), $"{device}: max {max}, relative RMS {rms}");
    }

    /// <summary>The first ControlNet alone, the pair, and the pair with per-ControlNet step ranges against diffusers' images.</summary>
    [Theory]
    [MemberData(nameof(ImageCases))]
    public async Task ImageMatchesDiffusers(string device, string run)
    {
        var (document, slot) = Prepare(device);
        using var documentScope = document;
        using var model = Env.Load(Pipeline, slot, run == "single" ? new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = First } : Pair);
        await Check(model, document.RootElement, run, $"tiny SD 1.5 ControlNet {run} on {device}");
    }

    /// <summary>
    /// With two ControlNets one condition runs the first only (the second idles at scale 0, as diffusers' single ControlNet); three conditions
    /// for two ControlNets are refused, and so are two conditions for one UNet ControlNet.
    /// </summary>
    [Fact]
    public async Task ConditionCountsAreChecked()
    {
        var (document, slot) = Prepare("cpu");
        using var documentScope = document;
        var index = document.RootElement;
        using (var model = Env.Load(Pipeline, slot, Pair))
        {
            await Check(model, index, "single", "tiny SD 1.5 pair with one condition");
            using var generator = Env.Clients.Create<IImageGenerator>(model);
            var three = new[] { new ControlCondition(Control("control")), new ControlCondition(Control("control2")), new ControlCondition(Control("control")) };
            var error = await Assert.ThrowsAsync<ArgumentException>(async () => await generator.GenerateAsync(new ImageGenerationRequest { Prompt = "x", Controls = three },
                new ImageGenerationOptions { Steps = 1 }, TestContext.Current.CancellationToken));
            Assert.Contains("3 control conditions for 2 ControlNets", error.Message, StringComparison.Ordinal);
            var range = await Assert.ThrowsAsync<ArgumentOutOfRangeException>(async () => await generator.GenerateAsync(new ImageGenerationRequest
            {
                Prompt = "x",
                Controls = [new ControlCondition(Control("control")) { Start = 0.6f, End = 0.5f }],
            }, new ImageGenerationOptions { Steps = 1 }, TestContext.Current.CancellationToken));
            Assert.Contains("Control condition 1", range.Message, StringComparison.Ordinal);
        }

        using var single = Env.Load(Pipeline, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = First });
        using var singleGenerator = Env.Clients.Create<IImageGenerator>(single);
        var two = new[] { new ControlCondition(Control("control")), new ControlCondition(Control("control2")) };
        var refused = await Assert.ThrowsAsync<NotSupportedException>(async () => await singleGenerator.GenerateAsync(new ImageGenerationRequest { Prompt = "x", Controls = two },
            new ImageGenerationOptions { Steps = 1 }, TestContext.Current.CancellationToken));
        Assert.Contains("controlnet:2", refused.Message, StringComparison.Ordinal);
    }

    /// <summary>A <c>.slm</c> package converted with two ControlNets keeps both: the pair still matches diffusers.</summary>
    [Fact]
    public async Task PackageKeepsBothControlNets()
    {
        var (document, slot) = Prepare("cpu");
        using var documentScope = document;
        _ = Env.Services;
        string folder = Path.Combine(Environment.GetEnvironmentVariable("SHARPLIGHT_WORK") ?? Path.GetTempPath(), "imagegen-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"tiny-sd15-multi-controlnet-{Guid.NewGuid():N}.slm");
        try
        {
            TestHost.Converter.Convert(Pipeline, path, auxiliary: Pair);
            using var model = Env.Load(path, slot);
            Assert.Equal(2, model.Description.Component(DiffusionGraphs.ControlNetRole).ConfigValue(DiffusionGraphs.ControlNetsConfigKey, 0));
            await Check(model, document.RootElement, "range", "tiny SD 1.5 multi-ControlNet from the package");
        }
        finally
        {
            File.Delete(path);
        }
    }
}
