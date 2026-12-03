using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// FLUX ControlNet kinds beyond the plain InstantX layout (#721; tools/make-flux-controlnet-kinds-references.py) against diffusers'
/// <c>FluxControlNetPipeline</c> from the same noise on the tiny FLUX.1-dev pipeline: a union ControlNet (control mode embedding),
/// an XLabs ControlNet (pixel hint block, 2 dual / 0 single-stream blocks, residuals repeated over a 3-block transformer) in diffusers'
/// layout and under XLabs' original names, and multi-ControlNet (two ControlNets by roles <c>controlnet</c> / <c>controlnet:2</c>, and one
/// union ControlNet run for two images); on the CPU, Vulkan and CUDA.
/// </summary>
public sealed class TinyFluxControlNetKindsTests
{
    private static readonly string Union = Path.Combine(Env.TinyFlux, "controlnet-union");
    private static readonly string XLabs = Path.Combine(Env.TinyFlux, "controlnet-xlabs");
    private static readonly string Multi = Path.Combine(Env.TinyFlux, "controlnet-multi");
    private static readonly string Plain = Path.Combine(Env.TinyFlux, "controlnet");

    private static string Dev => Path.Combine(Env.TinyFlux, "dev", "diffusers");

    private static float[] Tensor(string folder, string name) => Env.ReadFloats(Path.Combine(folder, "reference", name + ".f32"));

    private static RgbImage Control(string folder, string name = "control") => PngCodec.Read(Path.Combine(folder, "reference", name + ".png"));

    public static TheoryData<string, string> Runs()
    {
        var data = new TheoryData<string, string>();
        foreach (string device in new[] { "cpu", "vulkan", "cuda" })
        {
            foreach (string run in new[] { "full", "range" })
            {
                data.Add(device, run);
            }
        }

        return data;
    }

    public static TheoryData<string, string, string> XLabsRuns()
    {
        var data = new TheoryData<string, string, string>();
        foreach (string device in new[] { "cpu", "vulkan", "cuda" })
        {
            foreach (string run in new[] { "full", "range" })
            {
                foreach (string layout in new[] { "diffusers", "original" })
                {
                    data.Add(device, run, layout);
                }
            }
        }

        return data;
    }

    public static TheoryData<string, string> MultiRuns()
    {
        var data = new TheoryData<string, string>();
        foreach (string device in new[] { "cpu", "vulkan", "cuda" })
        {
            foreach (string run in new[] { "pair", "union2" })
            {
                data.Add(device, run);
            }
        }

        return data;
    }

    private static (JsonDocument Document, DeviceSlot Slot) Prepare(string folder, string device)
    {
        string indexPath = Path.Combine(folder, "reference", "index.json");
        Assert.SkipUnless(File.Exists(indexPath), $"tiny FLUX ControlNet references missing ({folder})");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, $"no {device} device (CUDA runs with SHARPLIGHT_TEST_CUDA=1)");
        return (JsonDocument.Parse(File.ReadAllBytes(indexPath)), slot!);
    }

    private static async Task Check(TaskModel model, string folder, JsonElement index, ImageGenerationRequest request, ImageGenerationOptions options, string expected, string label)
    {
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        Assert.True(generator.Capabilities.SupportsControl);
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        var result = await generator.GenerateAsync(request with { Prompt = index.GetProperty("prompt").GetString()! }, options with
        {
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance").GetSingle(),
            InitialNoise = Tensor(folder, "noise"),
        }, TestContext.Current.CancellationToken);
        Assert.Equal(width, result.Images[0].Width);
        Assert.Equal(height, result.Images[0].Height);
        var reference = RgbImage.FromPlanar(Tensor(folder, expected), width, height, 0f, 1f);
        var uncontrolled = RgbImage.FromPlanar(Tensor(folder, "image_base"), width, height, 0f, 1f);
        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), reference.Rgb.AsArray());
        double fromBase = Env.Psnr(result.Images[0].Rgb.AsArray(), uncontrolled.Rgb.AsArray());
        TestContext.Current.SendDiagnosticMessage($"{label}: {psnr:F1} dB from diffusers, {fromBase:F1} dB from the image without control");
        Assert.True(psnr > 40, $"{label}: PSNR {psnr:F1} dB");
        Assert.True(fromBase < psnr - 10, $"{label}: the control barely changes the image ({fromBase:F1} dB from the uncontrolled one)");
    }

    private static ImageGenerationRequest RunRequest(string folder, JsonElement settings) => new()
    {
        Prompt = "",
        Controls =
        [
            new ControlCondition(Control(folder))
            {
                Scale = settings.GetProperty("scale").GetSingle(),
                Start = settings.GetProperty("start").GetSingle(),
                End = settings.GetProperty("end").GetSingle(),
                Mode = settings.TryGetProperty("mode", out var mode) ? mode.GetInt32() : null,
            },
        ],
    };

    /// <summary>A union ControlNet (InstantX / Shakker-Labs Union layout) with the control mode of the request.</summary>
    [Theory]
    [MemberData(nameof(Runs))]
    public async Task UnionControlNetMatchesDiffusers(string device, string run)
    {
        var (document, slot) = Prepare(Union, device);
        using var documentScope = document;
        var index = document.RootElement;
        using var model = Env.Load(Dev, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Union });
        using (var generator = Env.Clients.Create<IImageGenerator>(model))
        {
            Assert.Equal(1, generator.Capabilities.ControlNets);
            Assert.Equal([4], generator.Capabilities.ControlModes);
        }

        await Check(model, Union, index, RunRequest(Union, index.GetProperty(run)), new ImageGenerationOptions(), "image_" + run,
            $"union FLUX ControlNet {run} on {device}");
    }

    /// <summary>An XLabs ControlNet (pixel hint block, residuals repeated over the transformer's blocks), in diffusers' layout and XLabs' names.</summary>
    [Theory]
    [MemberData(nameof(XLabsRuns))]
    public async Task XLabsControlNetMatchesDiffusers(string device, string run, string layout)
    {
        var (document, slot) = Prepare(XLabs, device);
        using var documentScope = document;
        var index = document.RootElement;
        string controlNet = layout == "original" ? Path.Combine(XLabs, "original", "flux-tiny-controlnet.safetensors") : XLabs;
        using var model = Env.Load(Path.Combine(Env.TinyFlux, "dev3", "diffusers"), slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = controlNet });
        Assert.False(model.Description.Component(DiffusionGraphs.ControlNetRole).ConfigValue(DiffusionGraphs.ControlLatentConfigKey, false));
        await Check(model, XLabs, index, RunRequest(XLabs, index.GetProperty(run)), new ImageGenerationOptions(), "image_" + run,
            $"XLabs FLUX ControlNet ({layout}) {run} on {device}");
    }

    /// <summary>
    /// Multi-ControlNet: a plain and a union ControlNet (roles <c>controlnet</c>, <c>controlnet:2</c>) with one image each, and one union
    /// ControlNet run for two images with their own modes and scales.
    /// </summary>
    [Theory]
    [MemberData(nameof(MultiRuns))]
    public async Task MultiControlNetMatchesDiffusers(string device, string run)
    {
        var (document, slot) = Prepare(Multi, device);
        using var documentScope = document;
        var index = document.RootElement;
        var auxiliary = run == "pair"
            ? new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Plain, [AuxiliaryRoles.ControlNet + ":2"] = Union }
            : new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Union };
        using var model = Env.Load(Dev, slot, auxiliary);
        var controls = run == "pair"
            ? new[] { new ControlCondition(Control(Multi)) { Scale = 0.7f }, new ControlCondition(Control(Multi, "control2")) { Scale = 0.5f, Mode = 1 } }
            : [new ControlCondition(Control(Multi)) { Scale = 0.6f, Mode = 0 }, new ControlCondition(Control(Multi, "control2")) { Scale = 0.8f, Mode = 3 }];
        await Check(model, Multi, index, new ImageGenerationRequest { Prompt = "", Controls = controls }, new ImageGenerationOptions(), "image_" + run,
            $"multi-ControlNet {run} on {device}");
    }

    /// <summary>A union ControlNet needs a control mode; one outside its modes is refused.</summary>
    [Fact]
    public async Task UnionControlNetNeedsAMode()
    {
        var (document, slot) = Prepare(Union, "cpu");
        using var documentScope = document;
        using var model = Env.Load(Dev, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Union });
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        var control = new ControlCondition(Control(Union));
        var request = new ImageGenerationRequest { Prompt = "a cat", Controls = [control] };
        var options = new ImageGenerationOptions { Steps = 1 };
        var error = await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(request, options, TestContext.Current.CancellationToken));
        Assert.Contains("Mode", error.Message, StringComparison.Ordinal);
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => generator.GenerateAsync(request with { Controls = [control with { Mode = 4 }] }, options,
            TestContext.Current.CancellationToken));
    }

    /// <summary>The ControlNets of a set are numbered without gaps.</summary>
    [Fact]
    public void ControlNetRolesNeedNoGaps()
    {
        Assert.SkipUnless(Directory.Exists(Union) && Directory.Exists(Plain), "tiny FLUX ControlNets missing");
        var error = Assert.ThrowsAny<NotSupportedException>(() => Env.Load(Dev, Env.Cpu(),
            new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Plain, [AuxiliaryRoles.ControlNet + ":3"] = Union }));
        Assert.Contains("controlnet:2", error.Message, StringComparison.Ordinal);
    }

    /// <summary>A <c>.slm</c> package converted with two ControlNets keeps both: the pair still matches diffusers.</summary>
    [Fact]
    public async Task PackageKeepsBothControlNets()
    {
        var (document, slot) = Prepare(Multi, "cpu");
        using var documentScope = document;
        var index = document.RootElement;
        _ = Env.Services;
        string folder = Path.Combine(Path.GetTempPath(), "imagegen-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"tiny-flux-multi-controlnet-{Guid.NewGuid():N}.slm");
        try
        {
            TestHost.Packages.Convert(Dev, path, auxiliary: new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Plain, [AuxiliaryRoles.ControlNet + ":2"] = Union }, cancellationToken: TestContext.Current.CancellationToken);
            using var model = Env.Load(path, slot);
            var component = model.Description.Component(DiffusionGraphs.ControlNetRole);
            Assert.Equal(2, component.ConfigValue(DiffusionGraphs.ControlNetsConfigKey, 0));
            var controls = new[] { new ControlCondition(Control(Multi)) { Scale = 0.7f }, new ControlCondition(Control(Multi, "control2")) { Scale = 0.5f, Mode = 1 } };
            await Check(model, Multi, index, new ImageGenerationRequest { Prompt = "", Controls = controls }, new ImageGenerationOptions(), "image_pair",
                "multi-ControlNet pair from the package");
        }
        finally
        {
            File.Delete(path);
        }
    }
}
