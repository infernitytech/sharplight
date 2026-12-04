using Sharplight.ImageCodecs;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Studio.Controls;
using Sharplight.Studio.Models;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Studio.ViewModels.ThreeD;
using Sharplight.ThreeD;
using Sharplight.Vision;

namespace Sharplight.Studio.Tests;

/// <summary>The 3D page over a fake generator: the input checks, the run and its options, the stored files, the history, failures, prompt models and the rasterizer.</summary>
public sealed class ThreeDPageTests
{
    private static FakeModel Generator(TestServices services, out FakeMeshGenerator client, MeshGenerationCapabilities? capabilities = null, string id = "triposr",
        MeshGenerationDefaults? defaults = null)
    {
        client = capabilities is null ? new FakeMeshGenerator() : new FakeMeshGenerator { Capabilities = capabilities, Defaults = defaults ?? new() };
        var model = new FakeModel(id) { Kind = ModelKinds.ThreeDGeneration };
        model.Clients[typeof(IMeshGenerator)] = client;
        services.Runtime.Add(model);
        return model;
    }

    private static FakeVision Remover(TestServices services, bool matte = true)
    {
        var fake = new FakeVision { Matte = matte };
        var model = new FakeModel("birefnet") { Kind = ModelKinds.SemanticSegmentation };
        model.Clients[typeof(ISemanticSegmenter)] = fake;
        services.Runtime.Add(model);
        return fake;
    }

    private static async Task<ThreeDPageViewModel> OpenAsync(TestServices services, bool withImage = true)
    {
        var page = new ThreeDPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await page.ModelProbe;
        if (withImage)
        {
            string path = services.Directory + "/chair.png";
            PngCodec.Write(path, FakeImageGenerator.Gradient(64, 48, 1));
            Assert.True(await page.Source.SetFileAsync(path));
        }

        return page;
    }

    private static async Task RunAsync(ThreeDPageViewModel page)
    {
        Assert.True(page.RunCommand.CanExecute(null), page.RunHint);
        page.RunCommand.Execute(null);
        await page.Queue.Items[^1].Completion.WaitAsync(TestContext.Current.CancellationToken);
    }

    private static void Set(ThreeDPageViewModel page, string key, string value)
        => page.Panel.Parameters.Single(parameter => parameter.Key == key).Deserialize(value);

    [Fact]
    public void Kind_HasAPage_AndIsRunnable()
    {
        Assert.True(ModelKindCatalog.For(ModelKinds.ThreeDGeneration).Runnable);
        using var services = new TestServices();
        var main = new MainWindowViewModel(services.Services);
        Assert.True(main.OpenKind(ModelKinds.ThreeDGeneration, null));
        Assert.Same(main.ThreeD, main.Navigation.ForKind(ModelKinds.ThreeDGeneration)!.Page);
        Assert.False(main.ThreeD.IsKindPlanned);
    }

    [Fact]
    public async Task RunHint_AsksForAModel_ThenForAnImage()
    {
        using var services = new TestServices();
        var page = await OpenAsync(services, withImage: false);
        Assert.Equal("Load a 3D model first.", page.RunHint);
        Assert.False(page.RunCommand.CanExecute(null));

        Generator(services, out _);
        page = await OpenAsync(services, withImage: false);
        Assert.Equal("image to mesh", page.ModelInfo);
        Assert.Equal("Choose an image first.", page.RunHint);
        Assert.False(page.AcceptsPrompt);
        // TripoSR-like models do not denoise: their diffusion settings are hidden.
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "steps").IsVisibleNow);
    }

    [Fact]
    public async Task Run_SendsTheImageAndOptions_ShowsTheMesh_AndKeepsItsFiles()
    {
        using var services = new TestServices();
        Generator(services, out var client);
        var page = await OpenAsync(services);
        Set(page, "resolution", "384");
        Set(page, "background", "false");
        Set(page, "foreground", "90");
        await RunAsync(page);

        Assert.Equal(RunStatus.Completed, page.Queue.Items[0].Status);
        var request = Assert.Single(client.Requests);
        Assert.Equal(64, Assert.Single(request.Views).Image.Width);
        Assert.Null(request.Prompt);
        var options = Assert.Single(client.Options)!;
        Assert.Equal(384, options.Resolution);
        Assert.False(options.RemoveBackground);
        Assert.Equal(0.9f, options.ForegroundRatio!.Value, 4);

        Assert.True(page.HasResult);
        Assert.Equal(48 * 24, page.Mesh!.VertexCount);
        Assert.False(page.Mesh.Normals.IsEmpty);
        Assert.Equal("chair", page.ResultName);
        Assert.StartsWith("1,152 vertices · 2,304 triangles · 2 × 0.7 × 2", page.ResultSummary, StringComparison.Ordinal);
        Assert.Contains("vertex colours", page.ResultSummary, StringComparison.Ordinal);

        var item = Assert.Single(page.Gallery.Items);
        Assert.Equal([ThreeDPageViewModel.PreviewName, ThreeDPageViewModel.GlbName, ThreeDPageViewModel.PlyName], item.Files.Select(file => file.Name));
        Assert.True(item.HasThumbnail);
        var stored = MeshFiles.ReadPly(File.ReadAllBytes(item.Files.Single(file => file.Name == ThreeDPageViewModel.PlyName).Path));
        Assert.Equal(page.Mesh.TriangleCount, stored.TriangleCount);
        Assert.Equal("1,152", page.History.Items.Single().Record.Metadata["vertices"]);
    }

    [Fact]
    public async Task MultiViewModel_TakesFurtherViews_AndItsPointCloudSettings()
    {
        using var services = new TestServices();
        Generator(services, out var client, new MeshGenerationCapabilities(SupportsImage: true, SupportsPrompt: false, MeshOutputKind.PointCloud, MaxImages: 3));
        Remover(services);
        var page = await OpenAsync(services);
        Assert.True(page.AcceptsViews);
        Assert.Equal("1 to 3 views to point cloud", page.ModelInfo);
        // Reconstruction keeps the whole scene: no background model, and the mesh settings give way to the point cloud's.
        Assert.False(page.CanUseBackgroundModel);
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "resolution").IsVisibleNow);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "confidence").IsVisibleNow);
        for (int i = 0; i < 3; i++)
        {
            string path = services.Directory + $"/view{i}.png";
            PngCodec.Write(path, FakeImageGenerator.Gradient(40 + i, 30, i));
            Assert.True(await page.AddViewAsync(path));
        }

        Assert.StartsWith("Views: 4 of up to 3.", page.ViewsSummary, StringComparison.Ordinal);
        Assert.Equal("The model takes at most 3 views.", page.RunHint);
        page.ExtraViews[^1].Clear();   // removing a view's image drops it from the list
        Assert.Equal(2, page.ExtraViews.Count);
        Assert.Equal("", page.RunHint);
        Set(page, "confidence", "30");
        Set(page, "points", "pointmap");
        Set(page, "fit", "pad");
        await RunAsync(page);

        var request = Assert.Single(client.Requests);
        Assert.Equal([64, 40, 41], request.Views.Select(v => v.Image.Width));
        Assert.All(request.Views, v => Assert.True(v.ForegroundAlpha.IsEmpty));
        var options = Assert.Single(client.Options)!;
        Assert.Equal(30f, options.Reconstruction!.ConfidencePercentile);
        Assert.Equal(ReconstructionPointSource.PointMap, options.Reconstruction.PointSource);
        Assert.Equal(ViewFit.Pad, options.Reconstruction.ViewFit);
        Assert.Equal(MeshOutputKind.PointCloud, page.Mesh!.Kind);
        var record = page.History.Items.Single().Record;
        Assert.Equal("3", record.Input["views"]);
        Assert.Equal("chair.png, view0.png, view1.png", record.Input["image"]);
        Assert.StartsWith("1,152 points", page.ResultSummary, StringComparison.Ordinal);

        page.ClearViewsCommand.Execute(null);
        Assert.Empty(page.ExtraViews);
    }

    [Fact]
    public async Task MultiViewShapeModel_SendsTheViewsAsSides_AndKeepsTheMeshSettings()
    {
        using var services = new TestServices();
        Generator(services, out var client, new MeshGenerationCapabilities(SupportsImage: true, SupportsPrompt: false, MeshOutputKind.TriangleMesh, SupportsColors: false,
            SupportsDenoising: true, MaxImages: 4), "hunyuan3d-2mv");
        var page = await OpenAsync(services);
        Assert.True(page.AcceptsViews);
        Assert.False(page.ReconstructsScene);
        Assert.Equal("1 to 4 views of an object to mesh", page.ModelInfo);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "resolution").IsVisibleNow);
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "confidence").IsVisibleNow);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "steps").IsVisibleNow);
        string left = services.Directory + "/left.png";
        PngCodec.Write(left, FakeImageGenerator.Gradient(40, 30, 1));
        string back = services.Directory + "/back.png";
        PngCodec.Write(back, FakeImageGenerator.Gradient(41, 30, 2));
        Assert.True(await page.AddViewAsync(left));
        Assert.True(await page.AddViewAsync(back));
        Assert.Equal(["Left", "Back"], page.ExtraViews.Select(v => v.Title));
        Assert.StartsWith("Views: 3 of up to 4, in the order front, left, back, right", page.ViewsSummary, StringComparison.Ordinal);
        await RunAsync(page);

        var request = Assert.Single(client.Requests);
        Assert.Equal([64, 40, 41], request.Views.Select(v => v.Image.Width));
        Assert.Equal([ObjectSide.Front, ObjectSide.Left, ObjectSide.Back], request.Views.Select(v => v.Side!.Value));
        Assert.All(request.Views, v => Assert.True(v.ForegroundAlpha.IsEmpty));   // the files are opaque: no cut-outs, the generator removes the background itself
        Assert.Equal(MeshOutputKind.TriangleMesh, page.Mesh!.Kind);
    }

    [Fact]
    public async Task Run_WithABackgroundModel_HandsItsMatteToTheGenerator_AndKeepsTheCutout()
    {
        using var services = new TestServices();
        Generator(services, out var client);
        var remover = Remover(services);
        var page = await OpenAsync(services);
        Assert.True(page.CanUseBackgroundModel);
        Assert.Equal("birefnet", page.BackgroundModels.SelectedModel!.Id);
        await RunAsync(page);

        Assert.Equal(RunStatus.Completed, page.Queue.Items[0].Status);
        Assert.Single(remover.Options);
        var request = Assert.Single(client.Requests);
        // The fake matte: the left half of the 64x48 image is the object.
        var alpha = Assert.Single(request.Views).ForegroundAlpha.Span;
        Assert.Equal(64 * 48, alpha.Length);
        Assert.Equal(255, alpha[0]);
        Assert.Equal(0, alpha[63]);
        Assert.True(Assert.Single(client.Options)!.RemoveBackground);
        var record = page.History.Items.Single().Record;
        Assert.Equal("birefnet", record.Metadata["background"]);
        Assert.Equal("birefnet", record.Input["background model"]);
        var item = Assert.Single(page.Gallery.Items);
        var cutout = item.Files.Single(file => file.Name == ThreeDPageViewModel.CutoutName);
        Assert.Equal(6, File.ReadAllBytes(cutout.Path)[25]);   // PNG colour type 6: RGBA
    }

    [Fact]
    public async Task Run_WithoutAMatteOrWithTheChoiceOff_LeavesTheBackgroundToTheGenerator()
    {
        using var services = new TestServices();
        Generator(services, out var client);
        var remover = Remover(services, matte: false);   // a SegFormer-like model: labels, no matte
        var page = await OpenAsync(services);
        await RunAsync(page);
        Assert.True(Assert.Single(client.Requests[^1].Views).ForegroundAlpha.IsEmpty);
        Assert.Contains("gives no matte", page.Notice, StringComparison.Ordinal);
        Assert.Equal("built-in (birefnet gives no matte)", page.History.Items[0].Record.Metadata["background"]);

        remover.Matte = true;
        page.UseBackgroundModel = false;
        await RunAsync(page);
        Assert.True(Assert.Single(client.Requests[^1].Views).ForegroundAlpha.IsEmpty);

        page.UseBackgroundModel = true;
        Set(page, "background", "false");
        await RunAsync(page);
        Assert.True(Assert.Single(client.Requests[^1].Views).ForegroundAlpha.IsEmpty);
        Assert.Single(remover.Options);   // only the first run asked the background model
    }

    [Fact]
    public async Task Run_WithAnRgbaFile_HandsTheFilesAlphaToTheGenerator_InsteadOfTheBackgroundModel()
    {
        using var services = new TestServices();
        Generator(services, out var client);
        var remover = Remover(services);
        var page = await OpenAsync(services, withImage: false);
        Assert.True(page.CanUseBackgroundModel);

        // A pre-cut 64x48 file: the object is the top half, the bottom half is transparent.
        var image = FakeImageGenerator.Gradient(64, 48, 1);
        var cut = new byte[64 * 48];
        cut.AsSpan(0, 64 * 24).Fill(255);
        cut[64 * 24] = 77;   // a soft edge pixel
        string path = services.Directory + "/cutout-chair.png";
        File.WriteAllBytes(path, PngCodec.EncodeRgba(image, cut).ToArray());
        Assert.True(await page.Source.SetFileAsync(path));
        Assert.True(page.Source.HasAlpha);
        Assert.True(page.UsesFileAlpha);
        Assert.False(page.CanUseBackgroundModel);   // the picker hides: the file is its own matte
        Assert.Equal(image.Rgb, page.Source.Image!.Rgb);

        Set(page, "background", "true");
        await RunAsync(page);
        Assert.Equal(RunStatus.Completed, page.Queue.Items[0].Status);
        Assert.Empty(remover.Options);   // the background model did not run
        var request = Assert.Single(client.Requests);
        Assert.Equal(cut, Assert.Single(request.Views).ForegroundAlpha.ToArray());
        var record = page.History.Items.Single().Record;
        Assert.Equal(ThreeDPageViewModel.FileAlphaNote, record.Metadata["background"]);
        Assert.False(record.Input.ContainsKey("background model"));
        var stored = page.Gallery.Items.Single().Files.Single(file => file.Name == ThreeDPageViewModel.CutoutName);
        ImageCodec.Decode(File.ReadAllBytes(stored.Path), out byte[]? storedAlpha);
        Assert.Equal(cut, storedAlpha);

        // Remove background off: the alpha is dropped, as run.py --no-remove-bg converts to RGB.
        Set(page, "background", "false");
        await RunAsync(page);
        Assert.True(Assert.Single(client.Requests[^1].Views).ForegroundAlpha.IsEmpty);

        // An all-opaque RGBA file has no alpha to use: the background model runs as for any photo.
        string opaque = services.Directory + "/opaque.png";
        File.WriteAllBytes(opaque, PngCodec.EncodeRgba(image, Enumerable.Repeat((byte)255, 64 * 48).ToArray()).ToArray());
        Assert.True(await page.Source.SetFileAsync(opaque));
        Assert.False(page.Source.HasAlpha);
        Assert.True(page.CanUseBackgroundModel);
        Set(page, "background", "true");
        await RunAsync(page);
        Assert.Single(remover.Options);
        Assert.Equal(64 * 48, Assert.Single(client.Requests[^1].Views).ForegroundAlpha.Length);
    }

    [Fact]
    public async Task History_RestoresTheObjectAndTheParameters()
    {
        using var services = new TestServices();
        Generator(services, out _);
        var page = await OpenAsync(services);
        Set(page, "resolution", "128");
        await RunAsync(page);

        var reopened = new ThreeDPageViewModel(services.Services, new FakeNavigator());
        reopened.Panel.ResetToDefaultsCommand.Execute(null);
        Assert.Equal(256, reopened.Panel.Options.Resolution);
        reopened.History.RestoreCommand.Execute(reopened.History.Items[0]);
        Assert.True(reopened.HasResult);
        Assert.Equal(48 * 24 * 2, reopened.Mesh!.TriangleCount);
        Assert.Equal(128, reopened.Panel.Options.Resolution);
        Assert.Equal("chair", reopened.ResultName);
    }

    [Fact]
    public async Task Run_ShowsAFailureInTheNotice_AndKeepsItInTheHistory()
    {
        using var services = new TestServices();
        Generator(services, out var client);
        client.Failure = new ArgumentException("The model needs an image.");
        var page = await OpenAsync(services);
        await RunAsync(page);

        Assert.Equal(RunStatus.Failed, page.Queue.Items[0].Status);
        Assert.Equal("The model needs an image.", page.Notice);
        Assert.False(page.HasResult);
        Assert.Equal("The model needs an image.", page.History.Items.Single().Record.Error);
        Assert.Empty(page.Gallery.Items);
    }

    [Fact]
    public async Task PromptModels_AskForAPrompt_AndShowTheDiffusionSettings()
    {
        using var services = new TestServices();
        Generator(services, out var client, new MeshGenerationCapabilities(SupportsImage: false, SupportsPrompt: true, MeshOutputKind.PointCloud, SupportsDenoising: true));
        var page = await OpenAsync(services, withImage: false);

        Assert.Equal("prompt to point cloud", page.ModelInfo);
        Assert.True(page.AcceptsPrompt);
        Assert.False(page.AcceptsImage);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "steps").IsVisibleNow);
        Assert.Equal("Write a prompt first.", page.RunHint);
        page.Prompt = "  a small wooden chair  ";
        Set(page, "seed", "7");
        await RunAsync(page);

        var request = Assert.Single(client.Requests);
        Assert.Empty(request.Views);
        Assert.Equal("a small wooden chair", request.Prompt);
        Assert.Equal(7, client.Options[0]!.Diffusion!.Seed);
        Assert.Equal(MeshOutputKind.PointCloud, page.Mesh!.Kind);
        Assert.StartsWith("1,152 points", page.ResultSummary, StringComparison.Ordinal);
        Assert.Equal("a small wooden chair", page.History.Items.Single().Record.Input["prompt"]);
    }

    private static string Value(ThreeDPageViewModel page, string key) => page.Panel.Parameters.Single(parameter => parameter.Key == key).Serialize();

    private static Dictionary<string, string> Preset(ThreeDPageViewModel page, string name) => page.Panel.Presets.Single(preset => preset.Name == name).Values;

    private static MeshGenerationCapabilities Turbo()
        => new(SupportsImage: true, SupportsPrompt: false, MeshOutputKind.TriangleMesh, SupportsColors: false, SupportsDenoising: true);

    private static MeshGenerationDefaults TurboDefaults(int? resolution = 384) => new(Steps: 5, GuidanceScale: 4.5f, Resolution: resolution);

    [Fact]
    public async Task ModelDefaults_SetTheParametersAndPresets_AndRunsSendThem()
    {
        using var services = new TestServices();
        Generator(services, out var client, Turbo(), "hunyuan3d-turbo", TurboDefaults());
        var page = await OpenAsync(services);

        Assert.Equal("5", Value(page, "steps"));
        Assert.Equal("4.5", Value(page, "guidance"));
        Assert.Equal("384", Value(page, "resolution"));
        Assert.False(page.Panel.IsModified);
        Assert.Equal(new Dictionary<string, string> { ["resolution"] = "256", ["steps"] = "3", ["guidance"] = "4.5" }, Preset(page, "Draft"));
        Assert.Equal(new Dictionary<string, string> { ["resolution"] = "384", ["steps"] = "5", ["guidance"] = "4.5" }, Preset(page, "Default"));
        Assert.Equal(new Dictionary<string, string> { ["resolution"] = "512", ["steps"] = "8", ["guidance"] = "4.5" }, Preset(page, "Fine"));

        await RunAsync(page);
        var options = Assert.Single(client.Options)!;
        Assert.Equal(5, options.Diffusion!.Steps);
        Assert.Equal(4.5f, options.Diffusion.GuidanceScale);
        Assert.Equal(384, options.Resolution);
    }

    [Fact]
    public async Task ModelDefaults_KeepValuesTheUserChanged_AndFallBackToThePagesOwn()
    {
        using var services = new TestServices();
        Generator(services, out _);
        Generator(services, out _, Turbo(), "hunyuan3d-turbo", TurboDefaults(resolution: 192));
        var page = await OpenAsync(services, withImage: false);
        page.Picker.SelectedModel = page.Picker.Models.Single(option => option.Id == "triposr");
        await page.ModelProbe;
        // A model without defaults of its own gets the page's.
        Assert.Equal("30", Value(page, "steps"));
        Assert.Equal("256", Value(page, "resolution"));
        Assert.Equal("15", Preset(page, "Draft")["steps"]);
        Assert.Equal("50", Preset(page, "Fine")["steps"]);

        Set(page, "guidance", "7");
        page.Picker.SelectedModel = page.Picker.Models.Single(option => option.Id == "hunyuan3d-turbo");
        await page.ModelProbe;
        Assert.Equal("5", Value(page, "steps"));
        Assert.Equal("7", Value(page, "guidance"));   // the user's
        // A grid that is not one of the page's is offered as the model's.
        var detail = page.Panel.Parameters.OfType<ChoiceParameterViewModel>().Single(parameter => parameter.Key == "resolution");
        Assert.Equal("192", detail.Value);
        Assert.Equal(["128", "192", "256", "384", "512"], detail.Choices.Select(choice => choice.Value));
        Assert.Equal("Model (192)", detail.Selected.Label);
        Assert.Equal("128", Preset(page, "Draft")["resolution"]);
        Assert.Equal("256", Preset(page, "Fine")["resolution"]);

        page.Panel.ResetToDefaultsCommand.Execute(null);
        Assert.Equal("4.5", Value(page, "guidance"));

        // Back to the model without defaults: the values follow, its grid goes.
        page.Picker.SelectedModel = page.Picker.Models.Single(option => option.Id == "triposr");
        await page.ModelProbe;
        Assert.Equal("30", Value(page, "steps"));
        Assert.Equal("5", Value(page, "guidance"));
        Assert.Equal("256", detail.Value);
        Assert.Equal(["128", "256", "384", "512"], detail.Choices.Select(choice => choice.Value));
    }

    [Fact]
    public void Rasterizer_DrawsTheObjectInTheMiddle_AndKeepsTheBackgroundAround()
    {
        const uint background = 0xFF101010u;
        var pixels = new uint[64 * 64];
        new MeshRasterizer(FakeMeshGenerator.Torus(24, 12)).Render(pixels, 64, 64, 0, 0.6f, 1, background);
        Assert.Equal(background, pixels[0]);
        Assert.Equal(background, pixels[^1]);
        // Seen from above, the ring covers a point halfway out from the centre; the hole in the middle shows the background.
        Assert.NotEqual(background, pixels[(32 * 64) + 32 + 18]);
        Assert.True(pixels.Count(pixel => pixel != background) > 600);

        var cloud = FakeMeshGenerator.Torus(24, 12);
        var points = new uint[64 * 64];
        new MeshRasterizer(new Mesh3D(cloud.Positions, ReadOnlyMemory<int>.Empty, cloud.Colors)).Render(points, 64, 64, 0, 0.6f, 1, background);
        Assert.InRange(points.Count(pixel => pixel != background), 50, 600);
    }

    private static async Task<ThreeDPageViewModel> OpenTrackingAsync(TestServices services, FakeSceneReconstructor client)
    {
        var model = new FakeModel("vggt") { Kind = ModelKinds.ThreeDGeneration };
        model.Clients[typeof(IMeshGenerator)] = client;
        services.Runtime.Add(model);
        return await OpenAsync(services);
    }

    [Fact]
    public async Task TrackingModel_TakesPointsOnTheFirstView_AndShowsTheirTracksInEveryView()
    {
        using var services = new TestServices();
        var client = new FakeSceneReconstructor();
        var page = await OpenTrackingAsync(services, client);
        Assert.True(page.ReconstructsScene);
        Assert.Equal(8, page.MaxTrackQueries);
        Assert.True(page.CanTrack);
        Assert.StartsWith("Click points on the first view", page.TrackHint, StringComparison.Ordinal);

        // Clicks are fractions of the first view (64 × 48): pixel centres count from 0.
        page.PlaceTrackPoint(0.5, 0.5, remove: false);
        page.PlaceTrackPoint(0.25, 0.75, remove: false);
        page.PlaceTrackPoint(0.9, 0.1, remove: false);
        Assert.Equal([new(31.5f, 23.5f), new(15.5f, 35.5f), new(57.1f, 4.3f)], page.TrackQueries);
        Assert.Equal([1, 2, 3], page.QueryMarkers.Select(marker => marker.Label));
        Assert.Equal(3, page.QueryMarkers.Select(marker => marker.Color).Distinct().Count());
        Assert.Contains("Add further views", page.TrackHint, StringComparison.Ordinal);
        // Right-click removes the nearest point, a click far from every point removes none.
        page.PlaceTrackPoint(0.91, 0.11, remove: true);
        page.PlaceTrackPoint(0.0, 1.0, remove: true);
        Assert.Equal(2, page.TrackQueries.Count);

        for (int i = 0; i < 2; i++)
        {
            string path = services.Directory + $"/view{i}.png";
            PngCodec.Write(path, FakeImageGenerator.Gradient(40 + i, 30, i));
            Assert.True(await page.AddViewAsync(path));
        }

        Assert.StartsWith("2 of up to 8 points", page.TrackHint, StringComparison.Ordinal);
        await RunAsync(page);

        var request = Assert.Single(client.Reconstructions);
        Assert.Empty(client.Generations);
        Assert.Equal(page.TrackQueries, request.TrackQueries);
        Assert.Equal(3, request.Views.Count);
        Assert.Equal(MeshOutputKind.PointCloud, page.Mesh!.Kind);

        Assert.True(page.HasTracks);
        Assert.Equal(3, page.TrackViews.Count);
        Assert.Equal(["View 1 · chair.png", "View 2 · view0.png", "View 3 · view1.png"], page.TrackViews.Select(view => view.Title));
        Assert.Equal([64, 40, 41], page.TrackViews.Select(view => view.Width));
        var last = page.TrackViews[2];
        Assert.Equal(31.5 + 20, last.Markers[0].X, 3);   // the view's input-image positions
        Assert.Equal(TrackDrawing.HiddenOpacity, last.Markers[0].Opacity);   // visibility 0.2: faded
        Assert.False(last.Markers[0].Dashed);
        Assert.True(last.Markers[1].Dashed);   // confidence 0.1: dashed
        Assert.Equal(1, last.Markers[1].Opacity);
        Assert.Equal(page.QueryMarkers.Select(marker => marker.Color), last.Markers.Select(marker => marker.Color));
        Assert.Equal("1 of 2 visible, 1 unsure", last.Summary);
        Assert.Equal("2 of 2 visible, 1 unsure", page.TrackViews[1].Summary);

        // The queries in the scene: the first view's depth unprojected through its camera, turned to +Y up.
        var markers = page.SceneMarkers!;
        Assert.Equal(2, markers.Count);
        Assert.Equal(new System.Numerics.Vector3(2, -2, -2), markers[0].Position);
        var record = page.History.Items.Single().Record;
        Assert.Equal("2", record.Input["track points"]);
        Assert.Equal("view 2: 2 of 2 visible, 1 unsure · view 3: 1 of 2 visible, 1 unsure", record.Metadata["tracked"]);
    }

    [Fact]
    public async Task TrackGrid_IsBoundByTheModel_AndANewFirstViewClearsThePoints()
    {
        using var services = new TestServices();
        var client = new FakeSceneReconstructor();
        var page = await OpenTrackingAsync(services, client);
        page.TrackGridSide = 3;
        page.TrackGridCommand.Execute(null);
        Assert.Equal(8, page.TrackQueries.Count);   // 9 grid points, the model tracks 8
        Assert.Equal(new System.Numerics.Vector2((64f / 6) - 0.5f, (48f / 6) - 0.5f), page.TrackQueries[0]);
        page.PlaceTrackPoint(0.5, 0.5, remove: false);
        Assert.Equal(8, page.TrackQueries.Count);
        Assert.Contains("at most 8 points", page.Notice, StringComparison.Ordinal);

        page.ClearTrackPointsCommand.Execute(null);
        Assert.Empty(page.TrackQueries);
        page.TrackGridCommand.Execute(null);
        string other = services.Directory + "/other.png";
        PngCodec.Write(other, FakeImageGenerator.Gradient(32, 32, 2));
        Assert.True(await page.Source.SetFileAsync(other));
        Assert.Empty(page.TrackQueries);
        Assert.Empty(page.QueryMarkers);

        // Without points (or without further views) the run reconstructs without tracking and shows no tracks.
        string path = services.Directory + "/view.png";
        PngCodec.Write(path, FakeImageGenerator.Gradient(40, 30, 1));
        Assert.True(await page.AddViewAsync(path));
        await RunAsync(page);
        Assert.Single(client.Generations);
        Assert.Null(client.Generations[0].TrackQueries);
        Assert.False(page.HasTracks);
        Assert.Null(page.SceneMarkers);
    }

    [Fact]
    public async Task ModelsWithoutTracking_OfferNoTrackPoints()
    {
        using var services = new TestServices();
        var client = new FakeSceneReconstructor { Capabilities = new(SupportsImage: true, SupportsPrompt: false, MeshOutputKind.PointCloud, MaxImages: 4) };
        var page = await OpenTrackingAsync(services, client);
        Assert.True(page.ReconstructsScene);
        Assert.Equal(0, page.MaxTrackQueries);
        Assert.False(page.CanTrack);
        page.PlaceTrackPoint(0.5, 0.5, remove: false);
        Assert.Empty(page.TrackQueries);
    }

    [Fact]
    public void Rasterizer_DrawsMarkersOverTheObject()
    {
        const uint background = 0xFF101010u;
        var torus = FakeMeshGenerator.Torus(24, 12);
        var rasterizer = new MeshRasterizer(torus);
        var pixels = new uint[64 * 64];
        rasterizer.Render(pixels, 64, 64, 0, 0.6f, 1, background);
        // A marker at the object's centre lands in the hole in the middle of the ring.
        Assert.Equal(background, pixels[(32 * 64) + 32]);
        rasterizer.RenderMarkers(pixels, 64, 64, 0, 0.6f, 1, [new MeshMarker(System.Numerics.Vector3.Zero, 0xFFFF0000u)]);
        Assert.Equal(0xFFFF0000u, pixels[(32 * 64) + 32]);
    }

    [Fact]
    public void TrackColors_DifferBetweenNeighbours()
    {
        var colors = Enumerable.Range(0, 64).Select(TrackDrawing.ColorOf).ToArray();
        Assert.Equal(64, colors.Distinct().Count());
        Assert.All(colors, color => Assert.Equal(0xFF000000u, color & 0xFF000000u));
    }
}
