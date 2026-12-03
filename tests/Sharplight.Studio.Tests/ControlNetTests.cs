using System.Text;
using Sharplight.ImageCodecs;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Gallery;
using Sharplight.Studio.Services.Imaging;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Image;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Studio.ViewModels.Models;
using Sharplight.Vision;

namespace Sharplight.Studio.Tests;

/// <summary>
/// ControlNets in Studio (#722): library recognition as add-ons, the load panel's <c>controlnet</c> role, the Image page's control image,
/// scale / start / end and reload, the Canny preprocessor against OpenCV, and the tiny FLUX ControlNet on the real runtime.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class ControlNetTests
{
    private static readonly string s_home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string s_tinyFlux = Path.Combine(s_home, "models/flux/tiny-random-flux/dev/diffusers");
    private static readonly string s_tinyFluxControlNet = Path.Combine(s_home, "models/flux/tiny-random-flux/controlnet");

    /// <summary>A safetensors file with the given tensor names (header only is enough for recognition).</summary>
    private static string WriteSafetensors(string path, params string[] names)
    {
        var entries = names.Select((name, index) => $"\"{name}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{index * 4},{index * 4 + 4}]}}");
        byte[] header = Encoding.UTF8.GetBytes("{" + string.Join(",", entries) + "}");
        using var stream = File.Create(path);
        stream.Write(BitConverter.GetBytes((long)header.Length));
        stream.Write(header);
        stream.Write(new byte[names.Length * 4]);
        return path;
    }

    [Theory]
    // diffusers ControlNetModel
    [InlineData("controlnet_cond_embedding.conv_in.weight", "controlnet_mid_block.weight", "down_blocks.0.resnets.0.conv1.weight")]
    // lllyasviel's original release layout (ComfyUI's safetensors conversions)
    [InlineData("control_model.input_hint_block.0.weight", "control_model.middle_block_out.0.weight", "control_model.input_blocks.0.0.weight")]
    // InstantX FLUX ControlNet: a short FLUX transformer in diffusers' names
    [InlineData("controlnet_x_embedder.weight", "x_embedder.weight", "controlnet_blocks.0.weight")]
    public void Library_RecognizesControlNetFilesAsAddOns(string a, string b, string c)
    {
        using var services = new TestServices();
        string file = WriteSafetensors(services.Directory + "/canny.safetensors", a, b, c);
        Assert.Equal(ModelKindCatalog.ControlNet, ImageModelProbe.KindOf(file));
        Assert.Equal(ModelKindCatalog.ControlNet, ModelInspector.Inspect(file).Kind);
        Assert.False(ModelKindCatalog.For(ModelKindCatalog.ControlNet).Runnable);

        // A LoRA trained on a ControlNet's blocks is still a LoRA.
        string lora = WriteSafetensors(services.Directory + "/lora.safetensors", "controlnet_blocks.0.lora_A.weight", "controlnet_blocks.0.lora_B.weight");
        Assert.Equal(ModelKindCatalog.Lora, ImageModelProbe.KindOf(lora));
    }

    [Fact]
    public void Library_RecognizesControlNetFolders_AndReleaseFilesByName()
    {
        using var services = new TestServices();
        string folder = Directory.CreateDirectory(Path.Combine(services.Directory, "sd-controlnet-depth")).FullName;
        File.WriteAllText(Path.Combine(folder, "config.json"), "{\"_class_name\": \"ControlNetModel\", \"conditioning_channels\": 3}");
        WriteSafetensors(Path.Combine(folder, "diffusion_pytorch_model.safetensors"), "controlnet_cond_embedding.conv_in.weight", "controlnet_mid_block.weight");
        Assert.Equal(ModelKindCatalog.ControlNet, ImageModelProbe.KindOf(folder));
        Assert.Equal(ModelKindCatalog.ControlNet, ModelInspector.Inspect(folder).Kind);

        string pth = Path.Combine(services.Directory, "control_v11p_sd15_canny.pth");
        File.WriteAllBytes(pth, [0x80, 0x02]);
        Assert.Equal(ModelKindCatalog.ControlNet, ImageModelProbe.KindOf(pth));

        if (Directory.Exists(s_tinyFluxControlNet))
        {
            Assert.Equal(ModelKindCatalog.ControlNet, ModelInspector.Inspect(s_tinyFluxControlNet).Kind);
            Assert.Equal(ModelKindCatalog.ControlNet, ImageModelProbe.KindOf(Path.Combine(s_tinyFluxControlNet, "diffusion_pytorch_model.safetensors")));
        }

        if (Directory.Exists(s_tinyFlux))
        {
            Assert.Equal(ModelKinds.ImageGeneration, ImageModelProbe.KindOf(s_tinyFlux));
        }
    }

    [Fact]
    public void LoadPanel_PassesTheChosenControlNetAsItsRole()
    {
        using var services = new TestServices();
        string controlNet = WriteSafetensors(services.Directory + "/canny.safetensors", "controlnet_x_embedder.weight", "x_embedder.weight", "controlnet_blocks.0.weight");
        var checkpoint = new LibraryEntry { Id = "flux", DisplayName = "flux", Path = WriteSafetensors(services.Directory + "/flux.safetensors", "model.diffusion_model.x"), Kind = ModelKinds.ImageGeneration };
        var library = new LibraryEntry { Id = "canny", DisplayName = "canny", Path = controlNet, Kind = ModelKindCatalog.ControlNet };
        var panel = new LoadOptionsViewModel(new LibraryEntryViewModel(checkpoint), services.Services, _ => { }, () => { }, () => [checkpoint, library]);

        Assert.Null(panel.ToRequest().Auxiliary);
        Assert.Equal([library], panel.ControlNet.Available);
        panel.ControlNet.UseLibraryCommand.Execute(library);
        Assert.Empty(panel.ControlNet.Available);
        Assert.Equal("canny.safetensors", panel.ControlNet.Name);
        panel.Loras.Add(WriteSafetensors(services.Directory + "/style.safetensors", "a.lora_down.weight", "a.lora_up.weight"), 0.5);

        var auxiliary = panel.ToRequest().Auxiliary!;
        Assert.Equal(controlNet, ControlNetRoles.Of(auxiliary));
        Assert.Equal((AuxiliaryRoles.ControlNet, controlNet), auxiliary.Last());
        Assert.Single(ControlNetRoles.Without(auxiliary));

        panel.ControlNet.RemoveCommand.Execute(null);
        Assert.Null(ControlNetRoles.Of(panel.ToRequest().Auxiliary!));
    }

    [Fact]
    public async Task ImagePage_PassesTheControlImageAndItsRange_AndReloadsWithAnotherControlNet()
    {
        using var services = new TestServices();
        string canny = Directory.CreateDirectory(Path.Combine(services.Directory, "canny")).FullName;
        string depth = Directory.CreateDirectory(Path.Combine(services.Directory, "depth")).FullName;
        var generator = new FakeImageGenerator { Capabilities = new ImageGenerationCapabilities { SupportsClassifierFreeGuidance = true, SupportsControl = true } };
        var model = new FakeModel("sd-tiny") { Kind = ModelKinds.ImageGeneration, Auxiliary = [("lora@0.8", "style.safetensors"), (AuxiliaryRoles.ControlNet, canny)] };
        model.Clients[typeof(IImageGenerator)] = generator;
        services.Runtime.Add(model);
        var page = new ImagePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await page.ModelDefaults;

        Assert.True(page.SupportsControlNet);
        Assert.Equal(canny, page.ControlNet.Path);
        Assert.False(page.AddOnsPending);
        Assert.False(page.UsesControlImage);
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "controlScale").IsVisibleNow);
        Assert.False(page.CannyCommand.CanExecute(null));

        // Without a control image the ControlNet is not run.
        page.Prompt = "a lighthouse";
        page.Panel.Parameters.OfType<TextParameterViewModel>().Single(parameter => parameter.Key == "seed").Value = "3";
        page.RunCommand.Execute(null);
        await page.Queue.Items.Last().Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Null(generator.Requests.Last().Request.Controls);

        var photo = FakeImageGenerator.Gradient(48, 32, 5);
        page.ControlImage.Set(photo, "photo.png");
        Assert.True(page.UsesControlImage);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "controlEnd").IsVisibleNow);
        page.Panel.Parameters.OfType<NumberParameterViewModel>().Single(parameter => parameter.Key == "controlScale").Value = 0.7;
        page.Panel.Parameters.OfType<NumberParameterViewModel>().Single(parameter => parameter.Key == "controlEnd").Value = 0.5;

        // Canny replaces the control image with its edge map.
        Assert.True(page.CannyCommand.CanExecute(null));
        await page.CannyCommand.ExecuteAsync(null);
        Assert.Equal("canny-photo.png", page.ControlImage.Name);
        Assert.Equal(CannyEdges.Detect(photo).Rgb.ToArray(), page.ControlImage.Image!.Rgb.ToArray());

        page.RunCommand.Execute(null);
        await page.Queue.Items.Last().Completion.WaitAsync(TestContext.Current.CancellationToken);
        var (request, _) = generator.Requests.Last();
        var control = Assert.Single(request.Controls!);
        Assert.Same(page.ControlImage.Image, control.Image);
        Assert.Equal(0.7f, control.Scale!.Value, 3);
        Assert.Equal(0f, control.Start);
        Assert.Equal(0.5f, control.End!.Value, 3);
        Assert.Contains("controlnet: canny @ 0.7 from 0 to 0.5", page.ResultSummary, StringComparison.Ordinal);

        // A start after the end is refused.
        page.Panel.Parameters.OfType<NumberParameterViewModel>().Single(parameter => parameter.Key == "controlStart").Value = 0.6;
        int runs = page.Queue.Items.Count;
        page.RunCommand.Execute(null);
        Assert.Equal(runs, page.Queue.Items.Count);
        Assert.Contains("start", page.Notice, StringComparison.Ordinal);

        // Another ControlNet reloads the model with it, keeping the LoRA.
        page.ControlNet.Path = depth;
        Assert.True(page.ControlNetPending);
        Assert.False(page.LorasPending);
        Assert.True(page.ApplyAddOnsCommand.CanExecute(null));
        await page.ApplyAddOnsCommand.ExecuteAsync(null);
        var reloaded = services.Runtime.Requests.Last().Auxiliary!;
        Assert.Equal([("lora@0.8", "style.safetensors"), (AuxiliaryRoles.ControlNet, depth)], reloaded);

        // None reloads without one.
        await page.ActivateAsync();
        page.ControlNet.RemoveCommand.Execute(null);
        Assert.True(page.AddOnsPending);
    }

    [Fact]
    public async Task ImagePage_WithAnInpaintingControlNet_HidesTheControlImage_AndRunsTheImageAndMask()
    {
        using var services = new TestServices();
        string inpaint = Directory.CreateDirectory(Path.Combine(services.Directory, "sd3-inpaint")).FullName;
        var generator = new FakeImageGenerator
        {
            Capabilities = new ImageGenerationCapabilities
            {
                SupportsClassifierFreeGuidance = true,
                SupportsControl = true,
                ControlNets = 1,
                SupportsInpaintingControl = true,
            },
        };
        var model = new FakeModel("sd3-tiny") { Kind = ModelKinds.ImageGeneration, Auxiliary = [(AuxiliaryRoles.ControlNet, inpaint)] };
        model.Clients[typeof(IImageGenerator)] = generator;
        services.Runtime.Add(model);
        var page = new ImagePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await page.ModelDefaults;
        var store = new ImageGalleryStore(services.Services.Pages.GenerationsDirectory("images"));

        Assert.True(page.SupportsControlNet);
        Assert.True(page.InpaintingControlNet);
        Assert.False(page.ShowControlImage);
        Assert.True(page.ShowImageToImage);
        Assert.Contains("inpainting ControlNet", page.Mask.Hint, StringComparison.Ordinal);
        Assert.False(page.UsesControlNet);
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "controlScale").IsVisibleNow);

        // A control image (left over from another model) is never sent to an inpainting ControlNet.
        page.ControlImage.Set(FakeImageGenerator.Gradient(48, 32, 5), "edges.png");
        Assert.False(page.UsesControlImage);

        // The input image alone is image to image; with the mask the ControlNet inpaints: its scale / range show, the strength does not.
        page.Source.Set(FakeImageGenerator.Gradient(64, 64, 1), "photo.png");
        Assert.False(page.UsesInpaintingControlNet);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "strength").IsVisibleNow);
        page.Mask.Set(FakeImageGenerator.Gradient(64, 64, 2), "mask.png");
        Assert.True(page.UsesInpaintingControlNet);
        Assert.True(page.UsesControlNet);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "controlScale").IsVisibleNow);
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "strength").IsVisibleNow);
        page.Panel.Parameters.OfType<NumberParameterViewModel>().Single(parameter => parameter.Key == "controlScale").Value = 0.9;

        page.Prompt = "a lighthouse";
        page.Panel.Parameters.OfType<TextParameterViewModel>().Single(parameter => parameter.Key == "seed").Value = "3";
        page.RunCommand.Execute(null);
        await page.Queue.Items.Last().Completion.WaitAsync(TestContext.Current.CancellationToken);
        var (request, _) = generator.Requests.Last();
        Assert.Same(page.Source.Image, request.Image);
        Assert.Same(page.Mask.Image, request.Mask);
        // One condition repeating the request's image (the same instance) carries the ControlNet's scale; no stray control image is sent.
        var condition = Assert.Single(request.Controls!);
        Assert.Same(request.Image, condition.Image);
        Assert.Equal(0.9f, condition.Scale!.Value, 3);
        Assert.Contains("controlnet: sd3-inpaint @ 0.9", page.ResultSummary, StringComparison.Ordinal);

        // The gallery records the ControlNet without a control image; reusing the entry clears the control image without a notice.
        var stored = store.Load(TestContext.Current.CancellationToken).Single();
        Assert.Equal(inpaint, stored.ControlNet);
        Assert.Equal("", stored.ControlImage);
        Assert.Equal("", stored.ControlImageName);
        page.Generations.ReuseSettingsCommand.Execute(page.Generations.Visible.Single(candidate => candidate.Entry.Id == stored.Id));
        Assert.False(page.ControlImage.HasImage);
        Assert.DoesNotContain("control image", page.Notice, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ImagePage_RecordsTheControlNetAndControlImageInTheSidecar_AndReusesThem()
    {
        using var services = new TestServices();
        string canny = Directory.CreateDirectory(Path.Combine(services.Directory, "canny")).FullName;
        string depth = Directory.CreateDirectory(Path.Combine(services.Directory, "depth")).FullName;
        var generator = new FakeImageGenerator { Capabilities = new ImageGenerationCapabilities { SupportsClassifierFreeGuidance = true, SupportsControl = true } };
        var model = new FakeModel("sd-tiny") { Kind = ModelKinds.ImageGeneration, Auxiliary = [(AuxiliaryRoles.ControlNet, canny)] };
        model.Clients[typeof(IImageGenerator)] = generator;
        services.Runtime.Add(model);
        var page = new ImagePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await page.ModelDefaults;
        var store = new ImageGalleryStore(services.Services.Pages.GenerationsDirectory("images"));

        // A run without a control image records no ControlNet.
        page.Prompt = "a lighthouse";
        page.Panel.Parameters.OfType<TextParameterViewModel>().Single(parameter => parameter.Key == "seed").Value = "3";
        page.RunCommand.Execute(null);
        await page.Queue.Items.Last().Completion.WaitAsync(TestContext.Current.CancellationToken);
        var plain = store.Load(TestContext.Current.CancellationToken).Single();
        Assert.Equal("", plain.ControlNet);
        Assert.Equal("", plain.ControlImage);
        Assert.DoesNotContain("ControlNet", PngMetadata.Read(store.ReadPng(plain))["parameters"], StringComparison.Ordinal);

        // A steered run stores the ControlNet, a copy of the control image and the A1111-style unit in the PNG text.
        var control = FakeImageGenerator.Gradient(48, 32, 5);
        page.ControlImage.Set(control, "edges.png");
        page.Panel.Parameters.OfType<NumberParameterViewModel>().Single(parameter => parameter.Key == "controlScale").Value = 0.7;
        page.Panel.Parameters.OfType<NumberParameterViewModel>().Single(parameter => parameter.Key == "controlEnd").Value = 0.5;
        page.RunCommand.Execute(null);
        await page.Queue.Items.Last().Completion.WaitAsync(TestContext.Current.CancellationToken);
        var stored = store.Load(TestContext.Current.CancellationToken).First();
        Assert.Equal(canny, stored.ControlNet);
        Assert.Equal("canny", stored.ControlNetName);
        Assert.Equal("edges.png", stored.ControlImageName);
        Assert.Equal(stored.Id + ".control.png", stored.ControlImage);
        Assert.Equal(control.Rgb.ToArray(), ImageCodec.Decode(File.ReadAllBytes(store.PathOfControlImage(stored))).Rgb.ToArray());
        Assert.Contains("ControlNet 0: \"Model: canny, Weight: 0.7, Guidance Start: 0, Guidance End: 0.5\"",
            PngMetadata.Read(store.ReadPng(stored))["parameters"], StringComparison.Ordinal);

        // Another ControlNet and no control image; reusing the image brings both back and asks for a reload.
        page.ControlNet.Path = depth;
        await page.ApplyAddOnsCommand.ExecuteAsync(null);
        Assert.False(page.ControlNetPending);
        page.ControlImage.Clear();
        var item = page.Generations.Visible.Single(candidate => candidate.Entry.Id == stored.Id);
        page.Generations.ReuseSettingsCommand.Execute(item);
        Assert.Equal(canny, page.ControlNet.Path);
        Assert.True(page.ControlNetPending);
        Assert.Contains("Apply", page.Notice, StringComparison.Ordinal);
        Assert.Equal("edges.png", page.ControlImage.Name);
        Assert.Equal(control.Rgb.ToArray(), page.ControlImage.Image!.Rgb.ToArray());
        Assert.Equal("0.7", page.Panel.Snapshot()["controlScale"]);
        await page.ApplyAddOnsCommand.ExecuteAsync(null);
        Assert.Equal(canny, ControlNetRoles.Of(services.Runtime.Requests.Last().Auxiliary!));

        // An image made without a ControlNet clears the control image.
        page.Generations.ReuseSettingsCommand.Execute(page.Generations.Visible.Single(candidate => candidate.Entry.Id == plain.Id));
        Assert.False(page.ControlImage.HasImage);
        Assert.Equal(canny, page.ControlNet.Path);

        // A control image or ControlNet that is gone is named in the notice.
        File.Delete(store.PathOfControlImage(stored));
        Directory.Delete(canny);
        page.ControlNet.Path = depth;
        page.Generations.ReuseSettingsCommand.Execute(item);
        Assert.Contains("ControlNet not found: canny", page.Notice, StringComparison.Ordinal);
        Assert.Contains("control image", page.Notice, StringComparison.Ordinal);
        Assert.False(page.ControlImage.HasImage);
        Assert.Equal(depth, page.ControlNet.Path);

        // Deleting the entry removes its control image copy too.
        File.WriteAllBytes(store.PathOfControlImage(stored), [1]);
        store.Delete(stored);
        Assert.False(File.Exists(store.PathOfControlImage(stored)));
    }

    [Fact]
    public void Canny_MatchesOpenCv()
    {
        // Fixtures/make_canny_reference.py: cv2.Canny(rgb, 100, 200) on an RGB image with shapes, gradients and noise.
        string folder = Path.Combine(AppContext.BaseDirectory, "Fixtures");
        var input = ImageCodec.Read(Path.Combine(folder, "canny-input.png"));
        var expected = ImageCodec.Read(Path.Combine(folder, "canny-opencv.png"));
        var edges = CannyEdges.Detect(input);
        Assert.Equal((expected.Width, expected.Height), (edges.Width, edges.Height));
        var want = expected.Rgb.Span;
        var got = edges.Rgb.Span;
        int differing = 0;
        for (int i = 0; i < want.Length; i += 3)
        {
            differing += want[i] != got[i] ? 1 : 0;
        }

        Assert.True(want.ToArray().Any(value => value == 255), "the reference has edges");
        Assert.Equal(0, differing);
    }

    [Fact]
    public void Canny_FindsTheOutlineOfASquare()
    {
        var rgb = new byte[32 * 32 * 3];
        for (int y = 8; y < 24; y++)
        {
            for (int x = 8; x < 24; x++)
            {
                rgb[3 * (y * 32 + x)] = rgb[3 * (y * 32 + x) + 1] = rgb[3 * (y * 32 + x) + 2] = 255;
            }
        }

        byte[] edges = CannyEdges.Detect(new ImageInput(32, 32, rgb)).Rgb.ToArray();
        bool At(int x, int y) => edges[3 * (y * 32 + x)] == 255;
        Assert.True(Enumerable.Range(10, 12).All(y => At(7, y) || At(8, y)), "left side");
        Assert.False(At(16, 16), "inside");
        Assert.False(At(2, 2), "outside");
    }

    [Fact]
    public async Task TinyFlux_WithItsTinyControlNet_ThroughTheLoadPanelAndThePage()
    {
        Assert.SkipUnless(Directory.Exists(s_tinyFlux) && Directory.Exists(s_tinyFluxControlNet), "tiny-random-flux or its ControlNet not found");
        using var fakes = new TestServices();
        using var runtime = new EngineModelRuntime(EngineServices.From(TestHost.Services), () => new ResidencySettings());
        Assert.SkipWhen(runtime.Devices.Count == 0, "no compute device");
        var services = fakes.Services with { Runtime = runtime };
        var ct = TestContext.Current.CancellationToken;

        var entry = new LibraryEntry { Id = "flux-tiny", DisplayName = "flux-tiny", Path = s_tinyFlux, Kind = ModelKinds.ImageGeneration };
        var controlNet = new LibraryEntry { Id = "controlnet", DisplayName = "controlnet", Path = s_tinyFluxControlNet, Kind = ModelKindCatalog.ControlNet };
        var panel = new LoadOptionsViewModel(new LibraryEntryViewModel(entry), services, _ => { }, () => { }, () => [entry, controlNet]);
        panel.ControlNet.UseLibraryCommand.Execute(controlNet);
        var settings = new LoadSettings { DeviceId = runtime.Devices[0].Id, ContextLength = 2048, BatchTokens = 256 };
        await runtime.LoadAsync(panel.ToRequest() with { Settings = settings }, null, ct);

        var page = new ImagePageViewModel(services, new FakeNavigator());
        await page.ActivateAsync();
        await page.ModelDefaults;
        await Task.Delay(100, ct);
        Assert.True(page.SupportsControlNet);
        Assert.Equal(s_tinyFluxControlNet, page.ControlNet.Path);
        page.Prompt = "a lighthouse";
        page.Panel.Parameters.OfType<NumberParameterViewModel>().Single(parameter => parameter.Key == "steps").Value = 2;
        page.Panel.Parameters.OfType<ChoiceParameterViewModel>().Single(parameter => parameter.Key == "size").Deserialize("64x64");
        page.Panel.Parameters.OfType<TextParameterViewModel>().Single(parameter => parameter.Key == "seed").Value = "5";
        byte[] plain = await RunAsync(page, ct);

        string control = Path.Combine(s_tinyFluxControlNet, "reference", "control.png");
        var image = File.Exists(control) ? ImageCodec.Read(control) : FakeImageGenerator.Gradient(64, 64, 3);
        page.ControlImage.Set(image, "control.png");
        byte[] controlled = await RunAsync(page, ct);
        Assert.NotEqual(ImageCodec.Decode(plain).Rgb.ToArray(), ImageCodec.Decode(controlled).Rgb.ToArray());
        Assert.Contains("controlnet: controlnet @ 1", page.ResultSummary, StringComparison.Ordinal);
        await runtime.UnloadAsync("flux-tiny");
    }

    private static async Task<byte[]> RunAsync(ImagePageViewModel page, CancellationToken ct)
    {
        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Last();
        await item.Completion.WaitAsync(TimeSpan.FromMinutes(3), ct);
        Assert.True(item.Status == RunStatus.Completed, item.Detail);
        return page.Images.Single().Png;
    }
}
