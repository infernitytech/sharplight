using Sharplight.Hub;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Image;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Vision;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The Image page's control image encoding (#1901, <see cref="ControlCondition.Encoding"/>): offered only for latent ControlNets that are not
/// inpainting ControlNets, defaulting to <see cref="ControlImageEncoding.HalfByteRange"/> for stabilityai/stable-diffusion-3.5-large-controlnet-canny.
/// </summary>
public sealed class ControlEncodingTests
{
    private static ImageGenerationCapabilities Latent => new()
    {
        SupportsClassifierFreeGuidance = true,
        SupportsControl = true,
        ControlNets = 1,
        SupportsControlImageEncoding = true,
    };

    private static async Task<(ImagePageViewModel Page, FakeImageGenerator Generator)> OpenAsync(TestServices services, string controlNetFolder,
        ImageGenerationCapabilities capabilities)
    {
        string controlNet = Directory.CreateDirectory(Path.Combine(services.Directory, controlNetFolder)).FullName;
        var generator = new FakeImageGenerator { Capabilities = capabilities };
        var model = new FakeModel("sd35-large") { Kind = ModelKinds.ImageGeneration, Auxiliary = [(AuxiliaryRoles.ControlNet, controlNet)] };
        model.Clients[typeof(IImageGenerator)] = generator;
        services.Runtime.Add(model);
        var page = new ImagePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await page.ModelDefaults;
        page.Prompt = "a lighthouse";
        page.Panel.Parameters.OfType<TextParameterViewModel>().Single(parameter => parameter.Key == "seed").Value = "3";
        return (page, generator);
    }

    private static ChoiceParameterViewModel Encoding(ImagePageViewModel page)
        => page.Panel.Parameters.OfType<ChoiceParameterViewModel>().Single(parameter => parameter.Key == "controlEncoding");

    private static async Task<ControlCondition> RunAsync(ImagePageViewModel page, FakeImageGenerator generator)
    {
        page.RunCommand.Execute(null);
        await page.Queue.Items.Last().Completion.WaitAsync(TestContext.Current.CancellationToken);
        return Assert.Single(generator.Requests.Last().Request.Controls!);
    }

    [Fact]
    public async Task Sd35LargeCanny_DefaultsToHalfByteRange_AndSendsTheChosenEncoding()
    {
        using var services = new TestServices();
        var (page, generator) = await OpenAsync(services, "stable-diffusion-3.5-large-controlnet-canny", Latent);

        Assert.True(page.SupportsControlEncoding);
        // Shown with a control image only.
        Assert.False(Encoding(page).IsVisibleNow);
        page.ControlImage.Set(FakeImageGenerator.Gradient(48, 32, 5), "edges.png");
        Assert.True(Encoding(page).IsVisibleNow);
        Assert.Equal("half-byte-range", Encoding(page).Value);

        var control = await RunAsync(page, generator);
        Assert.Equal(ControlImageEncoding.HalfByteRange, control.Encoding);
        Assert.Contains("(half byte range)", page.ResultSummary, StringComparison.Ordinal);

        Encoding(page).Deserialize("signed");
        control = await RunAsync(page, generator);
        Assert.Equal(ControlImageEncoding.Signed, control.Encoding);
        Assert.DoesNotContain("half byte range", page.ResultSummary, StringComparison.Ordinal);
    }

    [Fact]
    public async Task OtherLatentControlNets_DefaultToSigned()
    {
        using var services = new TestServices();
        var (page, generator) = await OpenAsync(services, "stable-diffusion-3.5-large-controlnet-depth", Latent);
        page.ControlImage.Set(FakeImageGenerator.Gradient(48, 32, 5), "depth.png");

        Assert.True(Encoding(page).IsVisibleNow);
        Assert.Equal("signed", Encoding(page).Value);
        Assert.Equal(ControlImageEncoding.Signed, (await RunAsync(page, generator)).Encoding);
    }

    [Fact]
    public async Task PixelControlNets_HideTheEncoding_AndSendNone()
    {
        using var services = new TestServices();
        var (page, generator) = await OpenAsync(services, "sd15-canny",
            new ImageGenerationCapabilities { SupportsClassifierFreeGuidance = true, SupportsControl = true, ControlNets = 1 });
        page.ControlImage.Set(FakeImageGenerator.Gradient(48, 32, 5), "edges.png");

        Assert.False(page.SupportsControlEncoding);
        Assert.False(Encoding(page).IsVisibleNow);
        Assert.Null((await RunAsync(page, generator)).Encoding);
    }

    [Fact]
    public async Task InpaintingControlNets_HideTheEncoding_AndSendNone()
    {
        using var services = new TestServices();
        // An inpainting ControlNet reports no encoding support even though it takes latents.
        var (page, generator) = await OpenAsync(services, "sd3-inpaint",
            new ImageGenerationCapabilities { SupportsClassifierFreeGuidance = true, SupportsControl = true, ControlNets = 1, SupportsInpaintingControl = true });
        page.Source.Set(FakeImageGenerator.Gradient(64, 64, 1), "photo.png");
        page.Mask.Set(FakeImageGenerator.Gradient(64, 64, 2), "mask.png");

        Assert.True(page.UsesInpaintingControlNet);
        Assert.False(Encoding(page).IsVisibleNow);
        Assert.Null((await RunAsync(page, generator)).Encoding);
    }

    [Theory]
    [InlineData("/models/controlnet/stable-diffusion-3.5-large-controlnet-canny", ControlImageEncoding.HalfByteRange)]
    [InlineData("/models/sd3/controlnet/sd3.5-large-controlnet-canny/diffusion_pytorch_model.safetensors", ControlImageEncoding.HalfByteRange)]
    [InlineData("/hf/hub/models--stabilityai--stable-diffusion-3.5-large-controlnet-canny/snapshots/71511b9", ControlImageEncoding.HalfByteRange)]
    [InlineData("/models/SD3.5_Large_ControlNet_Canny.safetensors", ControlImageEncoding.HalfByteRange)]
    [InlineData("/models/stable-diffusion-3.5-large-controlnet-depth", ControlImageEncoding.Signed)]
    [InlineData("/models/sd3-controlnet-canny", ControlImageEncoding.Signed)]
    [InlineData("", ControlImageEncoding.Signed)]
    public void Defaults_RecogniseTheSd35LargeCannyControlNetByName(string path, ControlImageEncoding expected)
        => Assert.Equal(expected, ControlEncodingDefaults.For(path));

    [Fact]
    public void Defaults_RecogniseACatalogInstallByItsManifest()
    {
        // The verified catalog's sd3.5-large-controlnet-canny entry stores the ControlNet as a companion inside the model's package.
        var composite = new ModelManifest
        {
            Repository = "city96/stable-diffusion-3.5-large-gguf",
            Alias = "sd3.5-large",
            Commit = "0",
            SourceFiles = [new ManifestFile { Path = "companions/controlnet-canny/stable-diffusion-3.5-large-controlnet-canny/diffusion_pytorch_model.safetensors" }],
        };
        var installed = new ModelManifest { Repository = ControlEncodingDefaults.Sd35LargeCannyRepository, Alias = "canny", Commit = "0" };
        var depth = new ModelManifest
        {
            Repository = "city96/stable-diffusion-3.5-large-gguf",
            Alias = "sd3.5-large",
            Commit = "0",
            SourceFiles = [new ManifestFile { Path = "companions/controlnet-depth/stable-diffusion-3.5-large-controlnet-depth/diffusion_pytorch_model.safetensors" }],
        };

        Assert.Equal(ControlImageEncoding.HalfByteRange, ControlEncodingDefaults.For(null, composite));
        Assert.Equal(ControlImageEncoding.HalfByteRange, ControlEncodingDefaults.For("/models/cn", null, installed));
        Assert.Equal(ControlImageEncoding.Signed, ControlEncodingDefaults.For(null, depth, null));
    }
}
