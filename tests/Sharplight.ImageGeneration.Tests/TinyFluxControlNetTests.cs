using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// A FLUX ControlNet (diffusers' <c>FluxControlNetModel</c>, InstantX layout: the transformer's embedders, one dual- and one single-stream
/// block, random weights; tools/make-flux-controlnet-references.py) loaded as the <c>controlnet</c> auxiliary source of the tiny FLUX.1-dev
/// pipeline: text-to-image with a control image against diffusers' <c>FluxControlNetPipeline</c> from the same noise, the control scale on
/// every step and on the first half of the steps only (<c>control_guidance_end</c> 0.5); on the CPU, Vulkan and CUDA.
/// </summary>
public sealed class TinyFluxControlNetTests
{
    private static readonly string Folder = Path.Combine(Env.TinyFlux, "controlnet");

    private static float[] Tensor(string name) => Env.ReadFloats(Path.Combine(Folder, "reference", name + ".f32"));

    public static TheoryData<string, string> Cases()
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

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task ControlledImageMatchesDiffusers(string device, string run)
    {
        string indexPath = Path.Combine(Folder, "reference", "index.json");
        Assert.SkipUnless(File.Exists(indexPath), "tiny FLUX ControlNet references missing");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, $"no {device} device (CUDA runs with SHARPLIGHT_TEST_CUDA=1)");
        using var document = JsonDocument.Parse(File.ReadAllBytes(indexPath));
        var index = document.RootElement;
        var settings = index.GetProperty(run);
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        using var model = Env.Load(Path.Combine(Env.TinyFlux, "dev", "diffusers"), slot!, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Folder });
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        Assert.True(generator.Capabilities.SupportsControl);
        var result = await generator.GenerateAsync(new ImageGenerationRequest
        {
            Prompt = index.GetProperty("prompt").GetString()!,
            Controls =
            [
                new ControlCondition(PngCodec.Read(Path.Combine(Folder, "reference", "control.png")))
                {
                    Scale = settings.GetProperty("scale").GetSingle(),
                    Start = settings.GetProperty("start").GetSingle(),
                    End = settings.GetProperty("end").GetSingle(),
                },
            ],
        }, new ImageGenerationOptions
        {
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance").GetSingle(),
            InitialNoise = Tensor("noise"),
        }, TestContext.Current.CancellationToken);
        Assert.Equal(width, result.Images[0].Width);
        Assert.Equal(height, result.Images[0].Height);
        var expected = RgbImage.FromPlanar(Tensor("image_" + run), width, height, 0f, 1f);
        var uncontrolled = RgbImage.FromPlanar(Tensor("image_base"), width, height, 0f, 1f);
        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), expected.Rgb.AsArray());
        double fromBase = Env.Psnr(result.Images[0].Rgb.AsArray(), uncontrolled.Rgb.AsArray());
        TestContext.Current.SendDiagnosticMessage($"FLUX ControlNet {run} on {device}: {psnr:F1} dB from diffusers, {fromBase:F1} dB from the image without control");
        Assert.True(psnr > 40, $"FLUX ControlNet {run} on {device}: PSNR {psnr:F1} dB");
        Assert.True(fromBase < psnr - 10, $"FLUX ControlNet {run}: the control barely changes the image ({fromBase:F1} dB from the uncontrolled one)");
    }

    /// <summary>A <c>.slm</c> package converted with the ControlNet keeps it: the controlled image still matches diffusers.</summary>
    [Fact]
    public async Task PackageKeepsTheControlNet()
    {
        string indexPath = Path.Combine(Folder, "reference", "index.json");
        Assert.SkipUnless(File.Exists(indexPath), "tiny FLUX ControlNet references missing");
        using var document = JsonDocument.Parse(File.ReadAllBytes(indexPath));
        var index = document.RootElement;
        _ = Env.Services;
        string folder = Path.Combine(Path.GetTempPath(), "imagegen-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"tiny-flux-controlnet-{Guid.NewGuid():N}.slm");
        try
        {
            TestHost.Packages.Convert(Path.Combine(Env.TinyFlux, "dev", "diffusers"), path, auxiliary: new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Folder }, cancellationToken: TestContext.Current.CancellationToken);
            using var model = Env.Load(path, Env.Cpu()!);
            var component = model.Description.Component(DiffusionGraphs.ControlNetRole);
            Assert.Equal([DiffusionGraphs.DenoiseControl], component.Graphs);
            Assert.True(component.ConfigValue(DiffusionGraphs.ControlLatentConfigKey, false));
            using var generator = Env.Clients.Create<IImageGenerator>(model);
            var settings = index.GetProperty("full");
            var result = await generator.GenerateAsync(new ImageGenerationRequest
            {
                Prompt = index.GetProperty("prompt").GetString()!,
                Controls = [new ControlCondition(PngCodec.Read(Path.Combine(Folder, "reference", "control.png"))) { Scale = settings.GetProperty("scale").GetSingle() }],
            }, new ImageGenerationOptions
            {
                Steps = index.GetProperty("steps").GetInt32(),
                GuidanceScale = index.GetProperty("guidance").GetSingle(),
                InitialNoise = Tensor("noise"),
            }, TestContext.Current.CancellationToken);
            var expected = RgbImage.FromPlanar(Tensor("image_full"), index.GetProperty("width").GetInt32(), index.GetProperty("height").GetInt32(), 0f, 1f);
            double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), expected.Rgb.AsArray());
            Assert.True(psnr > 40, $"FLUX ControlNet from the package: PSNR {psnr:F1} dB");
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>A UNet model refuses a FLUX ControlNet with a message naming the mismatch.</summary>
    [Fact]
    public void UNetModelRejectsAFluxControlNet()
    {
        Assert.SkipUnless(Directory.Exists(Folder) && Directory.Exists(Path.Combine(Env.Tiny, "diffusers")), "tiny FLUX ControlNet or tiny SD pipeline missing");
        var error = Assert.ThrowsAny<NotSupportedException>(() => Env.Load(Path.Combine(Env.Tiny, "diffusers"), Env.Cpu()!,
            new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Folder }));
        Assert.Contains("FLUX.1 ControlNet", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Without a control image the model generates as without the ControlNet (the plain denoiser runs).</summary>
    [Fact]
    public async Task WithoutControlImageMatchesThePlainPipeline()
    {
        string indexPath = Path.Combine(Folder, "reference", "index.json");
        Assert.SkipUnless(File.Exists(indexPath), "tiny FLUX ControlNet references missing");
        using var document = JsonDocument.Parse(File.ReadAllBytes(indexPath));
        var index = document.RootElement;
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        using var model = Env.Load(Path.Combine(Env.TinyFlux, "dev", "diffusers"), Env.Cpu()!, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Folder });
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        var result = await generator.GenerateAsync(new ImageGenerationRequest { Prompt = index.GetProperty("prompt").GetString()! }, new ImageGenerationOptions
        {
            Width = width,
            Height = height,
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance").GetSingle(),
            InitialNoise = Tensor("noise"),
        }, TestContext.Current.CancellationToken);
        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), RgbImage.FromPlanar(Tensor("image_base"), width, height, 0f, 1f).Rgb.AsArray());
        Assert.True(psnr > 40, $"FLUX with an unused ControlNet: PSNR {psnr:F1} dB");
    }
}
