using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// SD3 ControlNets (diffusers' <c>SD3ControlNetModel</c>, #784; tools/make-sd3-controlnet-references.py) against diffusers'
/// <c>StableDiffusion3ControlNetPipeline</c> from the same noise: InstantX's layout (joint-attention blocks, own position embedding, zero
/// pooled text, unshifted control latents) on the tiny SD3 pipeline and SD3.5 Large's (image-only blocks on the transformer's patch embedding,
/// pooled text, shifted control latents) on the tiny SD3.5 pipeline, each with the control scale on every step and on the first half of the
/// steps; two SD3.5 Large-style ControlNets as a multi-ControlNet set (<c>SD3MultiControlNetModel</c>); an inpainting ControlNet (alimama-creative
/// layout, <c>extra_conditioning_channels</c> 1, #842) on the request's image and mask against <c>StableDiffusion3ControlNetInpaintingPipeline</c>;
/// on the CPU, Vulkan and CUDA.
/// </summary>
public sealed class TinySd3ControlNetTests
{
    private static readonly string InstantX = Path.Combine(Env.TinySd3, "sd3", "controlnet-instantx");
    private static readonly string Inpaint = Path.Combine(Env.TinySd3, "sd3", "controlnet-inpaint");
    private static readonly string Large = Path.Combine(Env.TinySd3, "sd35", "controlnet-large");
    private static readonly string Large2 = Path.Combine(Env.TinySd3, "sd35", "controlnet-large2");
    private static readonly string Multi = Path.Combine(Env.TinySd3, "sd35", "controlnet-multi");
    private static readonly string Sd3 = Path.Combine(Env.TinySd3, "sd3", "diffusers");
    private static readonly string Sd35 = Path.Combine(Env.TinySd3, "sd35", "diffusers");

    public static TheoryData<string, string, string> Cases()
    {
        var data = new TheoryData<string, string, string>();
        foreach (string device in new[] { "cpu", "vulkan", "cuda" })
        {
            foreach (string kind in new[] { "instantx", "large" })
            {
                foreach (string run in new[] { "full", "range" })
                {
                    data.Add(device, kind, run);
                }
            }
        }

        return data;
    }

    public static TheoryData<string> Devices() => ["cpu", "vulkan", "cuda"];

    private static float[] Tensor(string folder, string name) => Env.ReadFloats(Path.Combine(folder, "reference", name + ".f32"));

    private static RgbImage Control(string folder, string name = "control") => PngCodec.Read(Path.Combine(folder, "reference", name + ".png"));

    private static (JsonDocument Document, DeviceSlot Slot) Prepare(string folder, string device)
    {
        string indexPath = Path.Combine(folder, "reference", "index.json");
        Assert.SkipUnless(File.Exists(indexPath), $"tiny SD3 ControlNet references missing ({folder}; tools/make-sd3-controlnet-references.py)");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, $"no {device} device (CUDA runs with SHARPLIGHT_TEST_CUDA=1)");
        return (JsonDocument.Parse(File.ReadAllBytes(indexPath)), slot!);
    }

    private static async Task Check(TaskModel model, string folder, JsonElement index, ImageGenerationRequest request, ImageGenerationOptions options, string expected,
        string baseFolder, string label, double minPsnr = 40)
    {
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        Assert.True(generator.Capabilities.SupportsControl);
        Assert.Equal(folder == Inpaint, generator.Capabilities.SupportsInpaintingControl);
        Assert.Equal(folder != Inpaint, generator.Capabilities.SupportsControlImageEncoding);
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        var result = await generator.GenerateAsync(request with { Prompt = index.GetProperty("prompt").GetString()! }, options with
        {
            Width = width,
            Height = height,
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance").GetSingle(),
            InitialNoise = Tensor(folder, "noise"),
        }, TestContext.Current.CancellationToken);
        Assert.Equal(width, result.Images[0].Width);
        Assert.Equal(height, result.Images[0].Height);
        var reference = RgbImage.FromPlanar(Tensor(folder, expected), width, height, 0f, 1f);
        var uncontrolled = RgbImage.FromPlanar(Tensor(baseFolder, "image_base"), width, height, 0f, 1f);
        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), reference.Rgb.AsArray());
        double fromBase = Env.Psnr(result.Images[0].Rgb.AsArray(), uncontrolled.Rgb.AsArray());
        TestContext.Current.SendDiagnosticMessage($"{label}: {psnr:F1} dB from diffusers, {fromBase:F1} dB from the image without control");
        Assert.True(psnr > minPsnr, $"{label}: PSNR {psnr:F1} dB");
        Assert.True(fromBase < psnr - 10, $"{label}: the control barely changes the image ({fromBase:F1} dB from the uncontrolled one)");
    }

    /// <summary>One ControlNet of each layout, the control scale on every step (full) or on the first half of the steps (range).</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task ControlledImageMatchesDiffusers(string device, string kind, string run)
    {
        string folder = kind == "instantx" ? InstantX : Large;
        var (document, slot) = Prepare(folder, device);
        using var documentScope = document;
        var index = document.RootElement;
        var settings = index.GetProperty(run);
        using var model = Env.Load(kind == "instantx" ? Sd3 : Sd35, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = folder });
        var component = model.Description.Component(DiffusionGraphs.ControlNetRole);
        Assert.Equal([DiffusionGraphs.DenoiseControl], component.Graphs);
        Assert.True(component.ConfigValue(DiffusionGraphs.ControlLatentConfigKey, false));
        Assert.Equal(1, component.ConfigValue(DiffusionGraphs.ControlNetsConfigKey, 0));
        var control = new ControlCondition(Control(folder))
        {
            Scale = settings.GetProperty("scale").GetSingle(),
            Start = settings.GetProperty("start").GetSingle(),
            End = settings.GetProperty("end").GetSingle(),
        };
        await Check(model, folder, index, new ImageGenerationRequest { Prompt = "", Controls = [control] }, new ImageGenerationOptions(),
            "image_" + run, folder, $"SD3 ControlNet {kind} {run} on {device}");
    }

    public static TheoryData<string, string> InpaintCases()
    {
        var data = new TheoryData<string, string>();
        foreach (string device in new[] { "cpu", "vulkan", "cuda" })
        {
            data.Add(device, "full");
            data.Add(device, "range");
        }

        return data;
    }

    /// <summary>
    /// The inpainting ControlNet takes the request's image and mask (the masked image's shifted latents and the inverted mask, zero pooled
    /// text, although its config says <c>force_zeros_for_pooled_projection</c>) and the run starts from noise, as the inpainting pipeline does.
    /// 60 dB: in diffusers a mask channel of ones or unshifted latents still give 42-46 dB on this tiny net.
    /// </summary>
    [Theory]
    [MemberData(nameof(InpaintCases))]
    public async Task InpaintingControlNetMatchesDiffusers(string device, string run)
    {
        var (document, slot) = Prepare(Inpaint, device);
        using var documentScope = document;
        var index = document.RootElement;
        var settings = index.GetProperty(run);
        using var model = Env.Load(Sd3, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Inpaint });
        // The condition repeats the image to inpaint to set the ControlNet's scale and step range.
        var image = Control(Inpaint, "image");
        var control = new ControlCondition(image)
        {
            Scale = settings.GetProperty("scale").GetSingle(),
            Start = settings.GetProperty("start").GetSingle(),
            End = settings.GetProperty("end").GetSingle(),
        };
        await Check(model, Inpaint, index, new ImageGenerationRequest { Prompt = "", Image = image, Mask = Control(Inpaint, "mask"), Controls = [control] },
            new ImageGenerationOptions(), "image_" + run, Inpaint, $"SD3 inpainting ControlNet {run} on {device}", minPsnr: 60);
    }

    /// <summary>An inpainting ControlNet refuses a control image (it takes Image + Mask) and a place in a multi-ControlNet set.</summary>
    [Fact]
    public async Task InpaintingControlNetRefusesControlImages()
    {
        var (document, slot) = Prepare(Inpaint, "cpu");
        using var documentScope = document;
        using (var model = Env.Load(Sd3, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Inpaint }))
        {
            using var generator = Env.Clients.Create<IImageGenerator>(model);
            // Front ends read it to offer image + mask instead of a control image (#986).
            Assert.True(generator.Capabilities.SupportsControl);
            Assert.True(generator.Capabilities.SupportsInpaintingControl);
            var image = Control(Inpaint, "image");
            var options = new ImageGenerationOptions { Width = image.Width, Height = image.Height, Steps = 1 };
            var alone = await Assert.ThrowsAsync<ArgumentException>(async () => await generator.GenerateAsync(
                new ImageGenerationRequest { Prompt = "x", Controls = [new ControlCondition(image)] }, options, TestContext.Current.CancellationToken));
            Assert.Contains("inpainting ControlNet", alone.Message, StringComparison.Ordinal);
            var both = await Assert.ThrowsAsync<ArgumentException>(async () => await generator.GenerateAsync(
                new ImageGenerationRequest { Prompt = "x", Image = image, Mask = Control(Inpaint, "mask"), Controls = [new ControlCondition(Control(Inpaint, "image"))] },
                options, TestContext.Current.CancellationToken));
            Assert.Contains("inpainting ControlNet", both.Message, StringComparison.Ordinal);
        }

        var multi = Assert.ThrowsAny<NotSupportedException>(() => Env.Load(Sd3, slot,
            new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Inpaint, [AuxiliaryRoles.ControlNet + ":2"] = InstantX }));
        Assert.Contains("inpainting ControlNet", multi.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// <see cref="ControlCondition.Encoding"/> (#1744): an explicit <see cref="ControlImageEncoding.Signed"/> is the default, and
    /// <see cref="ControlImageEncoding.HalfByteRange"/> (x · 255 · 0.5 + 0.5 into the VAE encoder) moves the image; inpainting ControlNets refuse
    /// it. Real SD3.5 Large Canny against diffusers with the model card's processor: Sd3ControlNetRealTests, <c>large-canny-card</c>.
    /// </summary>
    [Fact]
    public async Task ControlImageEncodingReachesTheVaeEncoder()
    {
        var (document, slot) = Prepare(Large, "cpu");
        using var documentScope = document;
        var index = document.RootElement;
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        using (var model = Env.Load(Sd35, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Large }))
        {
            using var generator = Env.Clients.Create<IImageGenerator>(model);
            var options = new ImageGenerationOptions
            {
                Width = width,
                Height = height,
                Steps = index.GetProperty("steps").GetInt32(),
                GuidanceScale = index.GetProperty("guidance").GetSingle(),
                InitialNoise = Tensor(Large, "noise"),
            };
            async Task<byte[]> Generate(ControlImageEncoding? encoding)
            {
                var control = new ControlCondition(Control(Large)) { Scale = index.GetProperty("full").GetProperty("scale").GetSingle(), Encoding = encoding };
                var result = await generator.GenerateAsync(new ImageGenerationRequest { Prompt = index.GetProperty("prompt").GetString()!, Controls = [control] },
                    options, TestContext.Current.CancellationToken);
                return result.Images[0].Rgb.AsArray();
            }

            var unset = await Generate(null);
            Assert.Equal(unset, await Generate(ControlImageEncoding.Signed));
            double psnr = Env.Psnr(await Generate(ControlImageEncoding.HalfByteRange), unset);
            TestContext.Current.SendDiagnosticMessage($"HalfByteRange vs Signed control image: {psnr:F1} dB");
            Assert.True(psnr < 40, $"the half-byte-range encoding barely changes the image ({psnr:F1} dB)");
            await Assert.ThrowsAsync<ArgumentOutOfRangeException>(async () => await Generate((ControlImageEncoding)7));
        }

        var (inpaintDocument, _) = Prepare(Inpaint, "cpu");
        inpaintDocument.Dispose();
        using (var model = Env.Load(Sd3, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Inpaint }))
        {
            using var generator = Env.Clients.Create<IImageGenerator>(model);
            var image = Control(Inpaint, "image");
            var error = await Assert.ThrowsAsync<NotSupportedException>(async () => await generator.GenerateAsync(
                new ImageGenerationRequest { Prompt = "x", Image = image, Mask = Control(Inpaint, "mask"), Controls = [new ControlCondition(image) { Encoding = ControlImageEncoding.HalfByteRange }] },
                new ImageGenerationOptions { Width = image.Width, Height = image.Height, Steps = 1 }, TestContext.Current.CancellationToken));
            Assert.Contains("inpainting ControlNet", error.Message, StringComparison.Ordinal);
        }
    }

    /// <summary>Two SD3.5 Large-style ControlNets (roles <c>controlnet</c>, <c>controlnet:2</c>) with one image each.</summary>
    [Theory]
    [MemberData(nameof(Devices))]
    public async Task MultiControlNetMatchesDiffusers(string device)
    {
        var (document, slot) = Prepare(Multi, device);
        using var documentScope = document;
        using var model = Env.Load(Sd35, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Large, [AuxiliaryRoles.ControlNet + ":2"] = Large2 });
        var controls = new[] { new ControlCondition(Control(Multi)) { Scale = 0.7f }, new ControlCondition(Control(Multi, "control2")) { Scale = 0.5f } };
        await Check(model, Multi, document.RootElement, new ImageGenerationRequest { Prompt = "", Controls = controls }, new ImageGenerationOptions(), "image_pair",
            Large, $"SD3 multi-ControlNet on {device}");
    }

    /// <summary>A <c>.slm</c> package converted with two ControlNets keeps both: the pair still matches diffusers.</summary>
    [Fact]
    public async Task PackageKeepsBothControlNets()
    {
        var (document, slot) = Prepare(Multi, "cpu");
        using var documentScope = document;
        _ = Env.Services;
        string folder = Path.Combine(Path.GetTempPath(), "imagegen-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"tiny-sd35-multi-controlnet-{Guid.NewGuid():N}.slm");
        try
        {
            TestHost.Packages.Convert(Sd35, path, auxiliary: new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = Large, [AuxiliaryRoles.ControlNet + ":2"] = Large2 }, cancellationToken: TestContext.Current.CancellationToken);
            using var model = Env.Load(path, slot);
            Assert.Equal(2, model.Description.Component(DiffusionGraphs.ControlNetRole).ConfigValue(DiffusionGraphs.ControlNetsConfigKey, 0));
            var controls = new[] { new ControlCondition(Control(Multi)) { Scale = 0.7f }, new ControlCondition(Control(Multi, "control2")) { Scale = 0.5f } };
            await Check(model, Multi, document.RootElement, new ImageGenerationRequest { Prompt = "", Controls = controls }, new ImageGenerationOptions(), "image_pair",
                Large, "SD3 multi-ControlNet from the package");
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>Without a control image the model generates as without the ControlNet (the plain denoiser runs).</summary>
    [Fact]
    public async Task WithoutControlImageMatchesThePlainPipeline()
    {
        var (document, slot) = Prepare(InstantX, "cpu");
        using var documentScope = document;
        var index = document.RootElement;
        int width = index.GetProperty("width").GetInt32();
        int height = index.GetProperty("height").GetInt32();
        using var model = Env.Load(Sd3, slot, new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = InstantX });
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        var result = await generator.GenerateAsync(new ImageGenerationRequest { Prompt = index.GetProperty("prompt").GetString()! }, new ImageGenerationOptions
        {
            Width = width,
            Height = height,
            Steps = index.GetProperty("steps").GetInt32(),
            GuidanceScale = index.GetProperty("guidance").GetSingle(),
            InitialNoise = Tensor(InstantX, "noise"),
        }, TestContext.Current.CancellationToken);
        double psnr = Env.Psnr(result.Images[0].Rgb.AsArray(), RgbImage.FromPlanar(Tensor(InstantX, "image_base"), width, height, 0f, 1f).Rgb.AsArray());
        Assert.True(psnr > 40, $"SD3 with an unused ControlNet: PSNR {psnr:F1} dB");
    }

    /// <summary>ControlNets of other families are refused both ways with a message naming the mismatch.</summary>
    [Fact]
    public void OtherFamiliesRefuseEachOthersControlNets()
    {
        string fluxControlNet = Path.Combine(Env.TinyFlux, "controlnet");
        Assert.SkipUnless(Directory.Exists(InstantX) && Directory.Exists(fluxControlNet) && Directory.Exists(Path.Combine(Env.Tiny, "diffusers")),
            "tiny SD3 / FLUX ControlNets or the tiny SD pipeline missing");
        var unet = Assert.ThrowsAny<NotSupportedException>(() => Env.Load(Path.Combine(Env.Tiny, "diffusers"), Env.Cpu(),
            new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = InstantX }));
        Assert.Contains("SD3 ControlNet", unet.Message, StringComparison.Ordinal);
        var flux = Assert.ThrowsAny<NotSupportedException>(() => Env.Load(Path.Combine(Env.TinyFlux, "dev", "diffusers"), Env.Cpu(),
            new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = InstantX }));
        Assert.Contains("SD3 ControlNet", flux.Message, StringComparison.Ordinal);
        var sd3 = Assert.ThrowsAny<NotSupportedException>(() => Env.Load(Sd3, Env.Cpu(), new Dictionary<string, string> { [AuxiliaryRoles.ControlNet] = fluxControlNet }));
        Assert.Contains("FLUX.1 ControlNet", sd3.Message, StringComparison.Ordinal);
    }
}
