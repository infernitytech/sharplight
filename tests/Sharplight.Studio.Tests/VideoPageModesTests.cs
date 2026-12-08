using System.Text;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Logging;
using Avalonia.Media.Imaging;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Sharplight.Audio;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Platform;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Studio.ViewModels.Models;
using Sharplight.Studio.ViewModels.Video;
using Sharplight.Studio.Views;
using Sharplight.Video;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The Video page over the two MiniMax H3 checkpoints (#2340), one fake generator per denoiser mode: the first / last frame checkpoint shows
/// the two keyframes, the reference checkpoint the reference list (tags, order, limits); both hide negative prompt, guidance, sampler and
/// frame count for a duration, and their result plays and exports with sound. Also the library's recognition of the transformer file and
/// its companion picker.
/// </summary>
public sealed class VideoPageModesTests
{
    private static readonly RgbImage[] s_clip = [.. Enumerable.Range(0, 6).Select(i => FakeImageGenerator.Gradient(32, 16, i * 30))];

    private static FakeModel Add(TestServices services, string id, FakeVideoGenerator client)
    {
        var model = new FakeModel(id) { Kind = ModelKinds.VideoGeneration };
        model.Clients[typeof(IVideoGenerator)] = client;
        services.Runtime.Add(model);
        return model;
    }

    private static async Task<VideoPageViewModel> OpenAsync(TestServices services, FakeVideoDecoder? decoder = null)
    {
        var page = new VideoPageViewModel(services.Services, new FakeNavigator(), decoders: decoder is null ? null : new VideoDecoderCatalog([decoder]));
        await page.ActivateAsync();
        await page.ModelDefaults;
        await Task.Yield();
        return page;
    }

    private static ParameterViewModel Parameter(VideoPageViewModel page, string key) => page.Panel.Parameters.Single(parameter => parameter.Key == key);

    private static NumberParameterViewModel Number(VideoPageViewModel page, string key) => (NumberParameterViewModel)Parameter(page, key);

    private static string Picture(TestServices services, string name)
    {
        string path = Path.Combine(services.Directory, name);
        PngCodec.Write(path, FakeImageGenerator.Gradient(48, 200, 3));
        return path;
    }

    private static string Sound(TestServices services, string name, double seconds = 1, int channels = 1)
    {
        string path = Path.Combine(services.Directory, name);
        var samples = new float[(int)(16000 * seconds) * channels];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = 0.5f * MathF.Sin(i * 0.02f);
        }

        TestAudioFiles.WavEncoder.Save(new AudioBuffer(samples, 16000, channels), path);
        return path;
    }

    private static async Task RunAsync(VideoPageViewModel page)
    {
        page.RunCommand.Execute(null);
        await page.Queue.Items[^1].Completion.WaitAsync(TestContext.Current.CancellationToken);
        await Task.Yield();
        Assert.True(page.Queue.Items[^1].Status == RunStatus.Completed, page.Notice);
    }

    [Fact]
    public async Task FirstLastFrameCheckpoint_ShowsTheKeyframes_ADurationInsteadOfFrames_AndNoGuidanceControls()
    {
        using var services = new TestServices();
        Add(services, "h3-fl2va", FakeVideoGenerator.FirstLastFrame());
        var page = await OpenAsync(services);

        Assert.True(page.SupportsImage);
        Assert.True(page.SupportsLastImage);
        Assert.False(page.SupportsReferences);
        Assert.False(page.ShowNegativePrompt);
        Assert.True(page.GeneratesAudio);
        Assert.Equal("", page.NegativePrompt);
        Assert.True(Parameter(page, "duration").IsVisibleNow);
        Assert.All(new[] { "frames", "fps", "guidance", "sampler" }, key => Assert.False(Parameter(page, key).IsVisibleNow, key));
        Assert.All(new[] { "width", "height", "steps", "seed" }, key => Assert.True(Parameter(page, key).IsVisibleNow, key));

        // The model's 124 frames at 24 fps show as 5 s, and the hint names the frame count a duration gives.
        Assert.Equal(5, Number(page, "duration").Value);
        Assert.Equal(1, Number(page, "duration").Minimum);
        Assert.Contains("124 frames = 5.2 s at 24 fps", Number(page, "duration").Hint, StringComparison.Ordinal);
        Number(page, "duration").Value = 2;
        Assert.Contains("56 frames = 2.3 s", Number(page, "duration").Hint, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(0.5, 22)]
    [InlineData(1, 22)]
    [InlineData(1.5, 39)]
    [InlineData(2, 56)]
    [InlineData(5, 124)]
    [InlineData(10, 243)]
    public void Duration_MapsToTheNearestOf17nPlus5Frames(double seconds, int frames)
    {
        int mapped = VideoPageViewModel.FramesOf(seconds, 24, 17, 22);
        Assert.Equal(frames, mapped);
        Assert.Equal(5, mapped % 17);
        Assert.Equal(81, VideoPageViewModel.SnapFrames(80, 4));
    }

    [Fact]
    public async Task FirstLastFrameCheckpoint_SendsALastFrameAlone_WithoutGuidanceOrNegativePrompt_AndTheResultHasSound()
    {
        using var services = new TestServices();
        var client = FakeVideoGenerator.FirstLastFrame();
        Add(services, "h3-fl2va", client);
        var page = await OpenAsync(services);
        page.Prompt = "the camera pulls back";
        page.NegativePrompt = "blurry";
        Number(page, "duration").Value = 1.5;
        Number(page, "guidance").Value = 7;
        Assert.True(await page.LastSource.SetFileAsync(Picture(services, "last.png")));

        await RunAsync(page);

        var (request, options) = Assert.Single(client.Requests);
        Assert.Null(request.Image);
        Assert.NotNull(request.LastImage);
        Assert.Empty(request.References);
        Assert.Null(request.NegativePrompt);
        Assert.Equal((39, null, null, null), (options.Frames, options.FramesPerSecond, options.GuidanceScale, options.Sampler));
        Assert.Equal((64, 32), (options.Width, options.Height));

        // The player has the stereo track, the summary names it and the export writes it.
        Assert.True(page.ResultHasAudio);
        Assert.True(page.Player.HasAudio);
        Assert.Equal(39, page.Player.Frames.Count);
        Assert.Contains("sound: stereo, 32 kHz", page.ResultSummary, StringComparison.Ordinal);
        Assert.Contains("mode: last frame", page.ResultSummary, StringComparison.Ordinal);
        Assert.NotNull(page.Result!.Video.Audio);
        if (BundledFfmpeg.IsAvailable)
        {
            string mp4 = Path.Combine(services.Directory, "with-sound.mp4");
            await page.ExportToAsync(mp4);
            Assert.Equal("", page.Notice);
            var info = await new FfmpegVideoDecoder().ProbeAsync(mp4, TestContext.Current.CancellationToken);
            Assert.NotNull(info.AudioCodec);
            Assert.Equal(2, info.AudioChannels);

            // The gallery's own file carries the track too: opening the stored video plays with sound.
            var entry = Assert.Single(page.Generations.Visible).Entry;
            var stored = await new FfmpegVideoDecoder().ProbeAsync(
                new Sharplight.Studio.Services.Gallery.ImageGalleryStore(services.Services.Pages.GenerationsDirectory("videos")).PathOfVideo(entry), TestContext.Current.CancellationToken);
            Assert.NotNull(stored.AudioCodec);
        }
    }

    [Fact]
    public async Task ReferenceCheckpoint_ShowsTheReferenceList_AndBuildsTheRequestInListOrder()
    {
        using var services = new TestServices();
        var client = FakeVideoGenerator.References();
        Add(services, "h3-ref2va", client);
        var decoder = new FakeVideoDecoder(s_clip, 24, new AudioBuffer(new float[8000], 16000, 1));
        var page = await OpenAsync(services, decoder);

        Assert.False(page.SupportsImage);
        Assert.False(page.SupportsLastImage);
        Assert.True(page.SupportsReferences);
        Assert.False(page.ShowNegativePrompt);
        Assert.Contains("Up to 9 pictures, 3 videos and 3 audio clips, 12 in total", page.References.LimitsText, StringComparison.Ordinal);
        Assert.Equal("No references yet.", page.References.CountText);

        string clip = Path.Combine(services.Directory, "dance.mp4").Touch();
        await page.References.AddFilesAsync([Picture(services, "woman.png"), Sound(services, "tune.wav", channels: 2), clip, Picture(services, "hat.png")]);
        Assert.Equal("", page.Notice);
        var items = page.References.Items;
        Assert.Equal(["woman.png", "tune.wav", "dance.mp4", "hat.png"], items.Select(item => item.Name));
        Assert.Equal(["<Picture 1>", "<Audio 1>", "<Video 1> <Audio 2>", "<Picture 2>"], items.Select(item => item.Tag));
        Assert.Equal("48 × 200", items[0].Summary);
        Assert.Equal("1.0 s · stereo", items[1].Summary);
        Assert.Equal("32 × 16 · 0.3 s · with sound", items[2].Summary);
        Assert.All(items, item => Assert.Equal((byte)0x89, item.Thumbnail[0]));
        Assert.True(Sharplight.Studio.Services.Imaging.ImageFiles.Decode(items[0].Thumbnail).Height <= 96);
        Assert.Equal("4 of 12 · pictures 2 / 9 · videos 1 / 3 · audio 1 / 3", page.References.CountText);
        Assert.True(items[0].IsFirst && items[^1].IsLast && !items[1].IsFirst && !items[1].IsLast);

        // Reorder and remove: the tags follow the order.
        var (tune, hat) = (items[1], items[3]);
        page.References.MoveUpCommand.Execute(hat);
        page.References.MoveUpCommand.Execute(hat);
        page.References.MoveUpCommand.Execute(hat);
        page.References.MoveUpCommand.Execute(hat);
        page.References.MoveDownCommand.Execute(tune);
        page.References.MoveDownCommand.Execute(tune);
        Assert.Equal(["hat.png", "woman.png", "dance.mp4", "tune.wav"], items.Select(item => item.Name));
        Assert.Equal(["<Picture 1>", "<Picture 2>", "<Video 1> <Audio 1>", "<Audio 2>"], items.Select(item => item.Tag));
        page.References.RemoveCommand.Execute(items[0]);
        Assert.Equal(["<Picture 1>", "<Video 1> <Audio 1>", "<Audio 2>"], items.Select(item => item.Tag));

        page.Prompt = "the woman from <Picture 1> dances as in <Video 1> to <Audio 2>";
        Number(page, "duration").Value = 2;
        await RunAsync(page);

        var (request, options) = Assert.Single(client.Requests);
        Assert.Null(request.Image);
        Assert.Null(request.LastImage);
        Assert.Equal([VideoReferenceKind.Image, VideoReferenceKind.Video, VideoReferenceKind.Audio], request.References.Select(reference => reference.Kind));
        Assert.Equal((48, 200), (request.References[0].Image!.Width, request.References[0].Image!.Height));
        Assert.Equal(6, request.References[1].Video!.Frames.Count);
        Assert.Equal((16000, 2), (request.References[2].Audio!.SampleRate, request.References[2].Audio!.Channels));
        Assert.Equal(56, options.Frames);

        // The video was read for the run only, and only about as much of it as the clip is long (56 frames at 24 fps + margin).
        var read = decoder.Reads[^1];
        Assert.InRange(read!.Duration!.Value.TotalSeconds, 2.3, 3.0);
        Assert.Contains("mode: reference to video", page.ResultSummary, StringComparison.Ordinal);
        Assert.Contains("references: woman.png, dance.mp4, tune.wav", page.ResultSummary, StringComparison.Ordinal);
        Assert.True(page.Player.HasAudio);

        // Another model takes no references: the list empties and the classic controls come back.
        Add(services, "wan-tiny", new FakeVideoGenerator());
        page.SelectModel(services.Runtime.LoadedModels.Single(model => model.Id == "wan-tiny"));
        await page.ModelDefaults;
        await Task.Yield();
        Assert.False(page.SupportsReferences);
        Assert.Empty(page.References.Items);
        Assert.True(page.SupportsImage);
        Assert.True(page.ShowNegativePrompt);
        Assert.False(Parameter(page, "duration").IsVisibleNow);
        Assert.All(new[] { "frames", "fps", "guidance", "sampler" }, key => Assert.True(Parameter(page, key).IsVisibleNow, key));
    }

    [Fact]
    public async Task ReferenceCheckpoint_EnforcesAndExplainsTheLimits()
    {
        using var services = new TestServices();
        var client = FakeVideoGenerator.References();
        Add(services, "h3-ref2va", client);
        var page = await OpenAsync(services, new FakeVideoDecoder(s_clip, 24));
        page.Prompt = "a tune";

        // Sound alone is no reference.
        await page.References.AddFilesAsync([.. Enumerable.Range(0, 4).Select(i => Sound(services, $"a{i}.wav", 0.2))]);
        Assert.Equal(3, page.References.Items.Count);
        Assert.Contains("a3.wav was not added: the model takes at most 3 reference audio clips.", page.Notice, StringComparison.Ordinal);
        Assert.False(page.RunCommand.CanExecute(null));
        Assert.Contains("Add a picture or a video beside the reference audio", page.RunHint, StringComparison.Ordinal);

        // Nine pictures, then the total of twelve.
        await page.References.AddFilesAsync([.. Enumerable.Range(0, 10).Select(i => Picture(services, $"p{i}.png"))]);
        Assert.Equal(12, page.References.Items.Count);
        Assert.Contains("p9.png was not added: the model takes at most 12 references.", page.Notice, StringComparison.Ordinal);
        Assert.True(page.RunCommand.CanExecute(null));
        Assert.Equal("", page.RunHint);
        page.References.RemoveCommand.Execute(page.References.Items[0]);
        page.References.RemoveCommand.Execute(page.References.Items[0]);
        await page.References.AddFilesAsync([Picture(services, "q.png")]);
        Assert.Contains("q.png was not added: the model takes at most 9 reference pictures.", page.Notice, StringComparison.Ordinal);

        // Three videos; files of no known kind and unreadable ones are named, the others still added.
        page.References.ClearCommand.Execute(null);
        Assert.False(page.References.HasItems);
        string[] videos = [.. Enumerable.Range(0, 4).Select(i => Path.Combine(services.Directory, $"v{i}.mp4").Touch())];
        await page.References.AddFilesAsync([Path.Combine(services.Directory, "notes.txt").Touch(), Path.Combine(services.Directory, "gone.png"), .. videos]);
        Assert.Equal(["v0.mp4", "v1.mp4", "v2.mp4"], page.References.Items.Select(item => item.Name));
        Assert.Equal(["<Video 1>", "<Video 2>", "<Video 3>"], page.References.Items.Select(item => item.Tag));
        Assert.Contains("notes.txt is not a picture, video or audio file", page.Notice, StringComparison.Ordinal);
        Assert.Contains("gone.png cannot be read", page.Notice, StringComparison.Ordinal);
        Assert.Contains("v3.mp4 was not added: the model takes at most 3 reference videos.", page.Notice, StringComparison.Ordinal);

        // A long sound is cut when it is added (the generator uses the generated duration of it at most).
        page.References.ClearCommand.Execute(null);
        await page.References.AddFilesAsync([Sound(services, "long.wav", VideoReferenceListViewModel.MaxAudioSeconds + 2)]);
        Assert.Equal(VideoReferenceListViewModel.MaxAudioSeconds, Assert.Single(page.References.Items).Audio!.Duration.TotalSeconds, 3);

        // The picker adds what was chosen, as the kind of each file.
        services.Platform.PickedFiles = [Picture(services, "picked.png")];
        await page.References.AddCommand.ExecuteAsync("picture");
        Assert.Equal(["*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp", "*.gif"], Assert.Single(services.Platform.LastFilters).Patterns);
        Assert.Equal(["<Audio 1>", "<Picture 1>"], page.References.Items.Select(item => item.Tag));
        Assert.Empty(client.Requests);
    }

    [Fact]
    public void Library_RecognizesTheMiniMaxH3Transformer_AsAVideoModelThatNeedsCompanions()
    {
        using var dir = new TempDir();
        const string names = """{"video_patch_proj.weight":{},"audio_patch_proj.weight":{},"blocks.0.adaln_proj.linear.weight":{},"blocks.0.attn.qkv_proj.weight":{}}""";
        string safetensors = dir.File("minimax_h3_fl2va_bf16.safetensors");
        File.WriteAllBytes(safetensors, [.. BitConverter.GetBytes((long)names.Length), .. Encoding.ASCII.GetBytes(names)]);
        string gguf = dir.File("minimax_h3_ref2va_pruned-Q4_K_M.gguf");
        File.WriteAllBytes(gguf, [.. "GGUF"u8, .. new byte[20], .. Encoding.ASCII.GetBytes(names)]);
        foreach (string file in new[] { safetensors, gguf })
        {
            Assert.Equal(ModelKinds.VideoGeneration, ImageModelProbe.KindOf(file));
            Assert.True(ImageModelProbe.NeedsCompanions(file));
        }

        // A FLUX transformer stays an image model, and H3's VAE files are no video models.
        const string flux = """{"double_blocks.0.img_attn.qkv.weight":{}}""";
        string image = dir.File("flux.safetensors");
        File.WriteAllBytes(image, [.. BitConverter.GetBytes((long)flux.Length), .. Encoding.ASCII.GetBytes(flux)]);
        Assert.Equal(ModelKinds.ImageGeneration, ImageModelProbe.KindOf(image));
        Assert.False(ImageModelProbe.IsMiniMaxH3Transformer(image));
        const string vae = """{"decoder.register_tokens":{},"post_quant_conv.weight":{},"audio_patch_proj.weight":{}}""";
        string videoVae = dir.File("minimax_h3_video_vae_fp16.safetensors");
        File.WriteAllBytes(videoVae, [.. BitConverter.GetBytes((long)vae.Length), .. Encoding.ASCII.GetBytes(vae)]);
        Assert.NotEqual(ModelKinds.VideoGeneration, ImageModelProbe.KindOf(videoVae));
    }

    [Fact]
    public async Task LoadPanel_PicksTheCompanionsOfASingleFileVideoModel_AndRemembersThem()
    {
        using var services = new TestServices();
        const string names = """{"video_patch_proj.weight":{},"audio_patch_proj.weight":{},"blocks.0.adaln_proj.linear.weight":{},"blocks.0.attn.qkv_proj.weight":{}}""";
        string folder = Path.Combine(services.Directory, "diffusion_models");
        Directory.CreateDirectory(folder);
        string transformer = Path.Combine(folder, "minimax_h3_ref2va_pruned-Q4_K_M.gguf");
        File.WriteAllBytes(transformer, [.. "GGUF"u8, .. new byte[20], .. Encoding.ASCII.GetBytes(names)]);
        string encoder = Path.Combine(folder, "qwen3vl_32b_minimax_h3-Q4_K_M.gguf").Touch();
        string smallEncoder = Path.Combine(folder, "qwen3vl_32b_minimax_h3-Q2_K_M.gguf").Touch();
        string videoVae = Path.Combine(folder, "minimax_h3_video_vae_fp16.safetensors").Touch();
        string audioVae = Path.Combine(folder, "minimax_h3_audio_vae_fp32.safetensors").Touch();
        services.Runtime.CompanionFiles[transformer] =
        [
            new CompanionFile(AuxiliaryRoles.TextEncoder, "Text encoder", "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"),
            new CompanionFile(AuxiliaryRoles.Vae, "Video VAE", "minimax_h3_video_vae_fp16.safetensors"),
            new CompanionFile(AuxiliaryRoles.AudioVae, "Audio VAE", "minimax_h3_audio_vae_fp32.safetensors"),
        ];

        // Found beside the transformer: the text encoder and the video VAE; the audio VAE is missing, so the model cannot load yet.
        services.Runtime.Companions[transformer] = new Dictionary<string, string> { [AuxiliaryRoles.TextEncoder] = encoder, [AuxiliaryRoles.Vae] = videoVae };
        var entry = new LibraryEntry { Id = "h3-ref2va", DisplayName = "h3-ref2va", Path = transformer, Kind = ModelKinds.VideoGeneration, SizeBytes = 1 };
        var panel = new LoadOptionsViewModel(new LibraryEntryViewModel(entry), services.Services, _ => { }, () => { });
        Assert.True(panel.NeedsCompanions);
        Assert.False(panel.SupportsLoras);
        Assert.Equal([encoder, videoVae, ""], panel.Companions.Select(companion => companion.Path));
        Assert.True(panel.NeedsChoices);
        await panel.LoadCommand.ExecuteAsync(null);
        Assert.Contains("Choose the Audio VAE file", panel.Status, StringComparison.Ordinal);
        Assert.Empty(services.Runtime.Requests);

        // The user picks the audio VAE and the smaller text encoder; the load carries the three roles.
        services.Platform.PickedFiles = [audioVae];
        await panel.Companions[2].BrowseCommand.ExecuteAsync(null);
        services.Platform.PickedFiles = [smallEncoder];
        await panel.Companions[0].BrowseCommand.ExecuteAsync(null);
        Assert.False(panel.NeedsChoices);
        await panel.LoadCommand.ExecuteAsync(null);
        var request = Assert.Single(services.Runtime.Requests);
        Assert.Equal(ModelKinds.VideoGeneration, request.Kind);
        Assert.Equal([(AuxiliaryRoles.TextEncoder, smallEncoder), (AuxiliaryRoles.Vae, videoVae), (AuxiliaryRoles.AudioVae, audioVae)], request.Auxiliary!);

        // The next panel of this file starts with the files it was loaded with, not with the ones found beside it ...
        var again = new LoadOptionsViewModel(new LibraryEntryViewModel(entry), services.Services, _ => { }, () => { });
        Assert.Equal([smallEncoder, videoVae, audioVae], again.Companions.Select(companion => companion.Path));
        Assert.False(again.NeedsChoices);
        again.CloseCommand.Execute(null);

        // The choice survives the settings file.
        string json = System.Text.Json.JsonSerializer.Serialize(services.Settings.Current, Sharplight.Studio.Services.StudioJsonContext.Default.AppSettings);
        var restored = System.Text.Json.JsonSerializer.Deserialize(json, Sharplight.Studio.Services.StudioJsonContext.Default.AppSettings)!;
        Assert.Equal(smallEncoder, restored.ModelCompanions[transformer][AuxiliaryRoles.TextEncoder]);

        // ... unless a remembered file is gone.
        File.Delete(smallEncoder);
        var later = new LoadOptionsViewModel(new LibraryEntryViewModel(entry), services.Services, _ => { }, () => { });
        Assert.Equal([encoder, videoVae, audioVae], later.Companions.Select(companion => companion.Path));
        later.CloseCommand.Execute(null);
    }

    /// <summary>With <c>SHARPLIGHT_STUDIO_SCREENSHOTS</c> set, saves the window as <c>&lt;name&gt;.png</c> there.</summary>
    private static void Screenshot(MainWindow window, string name)
    {
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_STUDIO_SCREENSHOTS") is { Length: > 0 } folder)
        {
            Directory.CreateDirectory(folder);
            using var frame = window.CaptureRenderedFrame();
            frame!.Save(Path.Combine(folder, name + ".png"), new PngBitmapEncoderOptions());
        }
    }

    [Fact]
    public Task Page_ShowsTheControlsOfEachMode_WithoutBindingErrors() => HeadlessApp.RunAsync(async () =>
    {
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var services = new TestServices(dispatcher: new AvaloniaDispatcher());
        var references = Add(services, "h3-ref2va", FakeVideoGenerator.References());
        var keyframes = Add(services, "h3-fl2va", FakeVideoGenerator.FirstLastFrame());
        new ThemeService(Application.Current!).Apply(AppTheme.Dark, "Violet");
        var viewModel = new MainWindowViewModel(services.Services);
        var window = new MainWindow { DataContext = viewModel, Width = 1440, Height = 900 };
        window.Show();
        try
        {
            Assert.True(viewModel.OpenKind(ModelKinds.VideoGeneration, references));
            var page = viewModel.Video;
            await page.ModelDefaults;
            await HeadlessApp.WaitForAsync(window, () => page.SupportsReferences);
            Assert.True(page.SupportsReferences);
            await page.References.AddFilesAsync([Picture(services, "woman.png"), Sound(services, "tune.wav")]);
            await HeadlessApp.RenderAsync(window);
            var view = window.GetVisualDescendants().OfType<VideoPage>().Single();
            Border list = view.GetVisualDescendants().OfType<Border>().Single(border => border.Name == "ReferenceDropArea");
            Assert.True(list.IsEffectivelyVisible);
            Assert.Contains(view.GetVisualDescendants().OfType<SelectableTextBlock>(), text => text.Text == "<Picture 1>" && text.IsEffectivelyVisible);
            Assert.Contains(view.GetVisualDescendants().OfType<SelectableTextBlock>(), text => text.Text == "<Audio 1>" && text.IsEffectivelyVisible);
            Assert.DoesNotContain(view.GetVisualDescendants().OfType<TextBox>(), box => box.PlaceholderText?.StartsWith("Negative prompt", StringComparison.Ordinal) == true && box.IsEffectivelyVisible);
            Assert.DoesNotContain(view.GetVisualDescendants().OfType<TextBlock>(), text => text.Text is "Start image" or "Last image" && text.IsEffectivelyVisible);
            Assert.Contains(view.GetVisualDescendants().OfType<TextBlock>(), text => text.Text == "Duration (seconds)" && text.IsEffectivelyVisible);
            Assert.DoesNotContain(view.GetVisualDescendants().OfType<TextBlock>(), text => text.Text is "Guidance" or "Sampler" or "Frames" && text.IsEffectivelyVisible);

            page.Prompt = "the woman from <Picture 1> sings the tune of <Audio 1>";
            page.RunCommand.Execute(null);
            await page.Queue.Items[^1].Completion;
            await HeadlessApp.WaitForAsync(window, () => page.HasResult);
            await HeadlessApp.RenderAsync(window);
            Assert.True(page.ResultHasAudio);
            Screenshot(window, "studio-video-references");
            Assert.Contains(view.GetVisualDescendants().OfType<TextBlock>(), text => text.Text?.StartsWith("The video has a sound track", StringComparison.Ordinal) == true && text.IsEffectivelyVisible);

            page.SelectModel(keyframes);
            await page.ModelDefaults;
            await HeadlessApp.WaitForAsync(window, () => page.SupportsLastImage);
            await HeadlessApp.RenderAsync(window);
            Assert.False(list.IsEffectivelyVisible);
            Screenshot(window, "studio-video-keyframes");
            Assert.Contains(view.GetVisualDescendants().OfType<TextBlock>(), text => text.Text == "Start image" && text.IsEffectivelyVisible);
            Assert.Contains(view.GetVisualDescendants().OfType<TextBlock>(), text => text.Text == "Last image" && text.IsEffectivelyVisible);
            Assert.DoesNotContain(view.GetVisualDescendants().OfType<TextBox>(), box => box.PlaceholderText?.StartsWith("Negative prompt", StringComparison.Ordinal) == true && box.IsEffectivelyVisible);
            Assert.Empty(sink.Messages);
        }
        finally
        {
            window.Close();
            Dispatcher.UIThread.RunJobs();
        }
    });
}
