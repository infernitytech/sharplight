using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Logging;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Platform;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.ViewModels.Chat;
using Sharplight.Studio.ViewModels.Speech;
using Sharplight.Studio.ViewModels.Vision;
using Sharplight.Studio.Views;

namespace Sharplight.Studio.Tests;

/// <summary>*Load from library* on the task pages (#1364): the page's library models that are not resident, loaded in one click.</summary>
public sealed class LibraryLoaderTests
{
    // The fake runtime's models live at /models/<id>.slm, so a library entry there is resident once loaded under its id.
    private static LibraryEntry Entry(string id, string kind, ModelCapabilities capabilities = ModelCapabilities.None)
        => new() { Id = id, DisplayName = id, Path = $"/models/{id}.slm", Format = "SLM", Kind = kind, Capabilities = capabilities, SizeBytes = 1L << 20 };

    private static async Task WaitFor(Func<bool> condition)
    {
        for (int i = 0; i < 400 && !condition(); i++)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.True(condition());
    }

    [Fact]
    public async Task TaskPage_ListsOnlyItsKindsLibraryModels_AndLoadChoosesTheLoadedModel()
    {
        using var services = new TestServices();
        services.Library.Entries.Add(Entry("whisper-tiny", ModelKinds.SpeechRecognition));
        services.Library.Entries.Add(Entry("whisper-base", ModelKinds.SpeechRecognition));
        services.Library.Entries.Add(Entry("qwen3-0.6b", ModelKinds.TextGeneration));
        services.Library.Entries.Add(Entry("kokoro", ModelKinds.SpeechSynthesis));
        services.Usage.Record("/models/whisper-base.slm", DateTimeOffset.UtcNow);
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await WaitFor(() => page.Loader.HasEntries);

        Assert.False(page.HasModels);
        // Most recently used first, and chosen.
        Assert.Equal(["whisper-base", "whisper-tiny"], page.Loader.Entries.Select(entry => entry.Id));
        Assert.Equal("whisper-base", page.Loader.SelectedEntry?.Id);

        page.Loader.SelectedEntry = page.Loader.Entries[1];
        await page.Loader.LoadCommand.ExecuteAsync(null);

        var request = Assert.Single(services.Runtime.Requests);
        Assert.Equal("/models/whisper-tiny.slm", request.Path);
        Assert.Equal(ModelKinds.SpeechRecognition, request.Kind);
        Assert.Equal(services.Settings.Current.DefaultLoad.DeviceId ?? services.Runtime.Devices[0].Id, request.Settings.DeviceId);
        Assert.Equal("whisper-tiny", page.SelectedModel?.Id);
        Assert.False(page.Loader.IsLoading);
        Assert.False(page.Loader.HasStatus);
        // The resident model leaves the drop-down.
        await WaitFor(() => page.Loader.Entries.Count == 1);
        Assert.Equal("whisper-base", page.Loader.SelectedEntry?.Id);
    }

    [Fact]
    public async Task Options_OpensTheLibraryLoadPanel_ForTheChosenModel()
    {
        using var services = new TestServices();
        services.Library.Entries.Add(Entry("whisper-tiny", ModelKinds.SpeechRecognition));
        var navigator = new FakeNavigator();
        var page = new TranscribePageViewModel(services.Services, navigator);
        await page.ActivateAsync();
        await WaitFor(() => page.Loader.HasEntries);

        page.Loader.OptionsCommand.Execute(null);

        Assert.Contains("load-panel:/models/whisper-tiny.slm", navigator.Visited);
        Assert.Empty(services.Runtime.Requests);
    }

    [Fact]
    public async Task AFailedLoad_ShowsWhy_UntilDismissed()
    {
        using var services = new TestServices();
        services.Library.Entries.Add(Entry("whisper-tiny", ModelKinds.SpeechRecognition));
        services.Runtime.Customize = _ => throw new InvalidOperationException("the device ran out of memory");
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await WaitFor(() => page.Loader.HasEntries);

        await page.Loader.LoadCommand.ExecuteAsync(null);

        Assert.True(page.Loader.HasError);
        Assert.Contains("ran out of memory", page.Loader.Status, StringComparison.Ordinal);
        Assert.Null(page.SelectedModel);
        page.Loader.DismissCommand.Execute(null);
        Assert.False(page.Loader.HasStatus);
        Assert.True(page.Loader.LoadCommand.CanExecute(null));
    }

    [Fact]
    public async Task OcrPage_OffersChatModelsThatReadText_AndTheChatOffersChatModels()
    {
        using var services = new TestServices();
        services.Library.Entries.Add(Entry("glm-ocr", ModelKinds.TextGeneration, ModelCapabilities.TextRecognition));
        services.Library.Entries.Add(Entry("qwen3-0.6b", ModelKinds.TextGeneration));
        services.Library.Entries.Add(Entry("vit", ModelKinds.ImageClassification));
        var vision = new VisionPageViewModel(services.Services, new FakeNavigator());
        await vision.ActivateAsync();
        await WaitFor(() => vision.Loader.HasEntries);
        Assert.Contains("glm-ocr", vision.Loader.Entries.Select(entry => entry.Id));
        Assert.Contains("vit", vision.Loader.Entries.Select(entry => entry.Id));
        Assert.DoesNotContain("qwen3-0.6b", vision.Loader.Entries.Select(entry => entry.Id));

        var chat = new ChatPageViewModel(services.Services, new FakeNavigator());
        await chat.ActivateAsync();
        await WaitFor(() => chat.Loader.HasEntries);
        Assert.Equal(["glm-ocr", "qwen3-0.6b"], chat.Loader.Entries.Select(entry => entry.Id).Order());
        chat.Loader.SelectedEntry = chat.Loader.Entries.Single(entry => entry.Id == "qwen3-0.6b");
        await chat.Loader.LoadCommand.ExecuteAsync(null);
        Assert.Equal("qwen3-0.6b", chat.SelectedModel?.Id);
    }

    [Fact]
    public Task TranscribePage_ShowsLoadFromLibrary_AndOptionsOpensTheLoadPanel() => HeadlessApp.RunAsync(async () =>
    {
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var services = new TestServices(dispatcher: new AvaloniaDispatcher());
        services.Library.Entries.Add(Entry("whisper-tiny", ModelKinds.SpeechRecognition));
        new ThemeService(Application.Current!).Apply(AppTheme.Dark, "Violet");
        var main = new MainWindowViewModel(services.Services);
        var window = new MainWindow { DataContext = main, Width = 1440, Height = 900 };
        window.Show();
        try
        {
            await main.NavigateAsync(main.Transcribe);
            await HeadlessApp.WaitForAsync(window, () => main.Transcribe.Loader.HasEntries);
            await HeadlessApp.RenderAsync(window);
            var load = window.GetVisualDescendants().OfType<Button>().Single(button => button.Name == "LoadFromLibrary");
            Assert.True(load.IsEffectivelyVisible);
            Assert.True(load.Bounds.Width > 0, $"{load.Bounds}");
            Assert.True(window.GetVisualDescendants().OfType<ComboBox>().Single(box => box.Name == "LibraryModels").IsEffectivelyVisible);
            if (Environment.GetEnvironmentVariable("SHARPLIGHT_STUDIO_SCREENSHOTS") is { } screenshots)
            {
                using var frame = window.CaptureRenderedFrame();
                Directory.CreateDirectory(screenshots);
                frame!.Save(Path.Combine(screenshots, "studio-task-load-from-library.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            }

            // The empty picker gives way to the library drop-down; at the narrowest window the header still holds it.
            Assert.False(window.GetVisualDescendants().OfType<Sharplight.Studio.Views.Inference.ModelPickerView>().Single().IsEffectivelyVisible);
            window.Width = 980;
            await HeadlessApp.RenderAsync(window);
            var loader = window.GetVisualDescendants().OfType<Sharplight.Studio.Views.Inference.LibraryLoaderView>().Single(view => view.IsEffectivelyVisible);
            var header = loader.GetVisualAncestors().OfType<Border>().First(border => border.Padding.Left > 0);
            var right = loader.TranslatePoint(new Point(loader.Bounds.Width, 0), header)!.Value.X;
            Assert.True(right <= header.Bounds.Width, $"loader ends at {right}, header is {header.Bounds.Width} wide");
            window.Width = 1440;

            main.Transcribe.Loader.OptionsCommand.Execute(null);
            await HeadlessApp.WaitForAsync(window, () => main.Models.Library.LoadPanel is not null);
            Assert.Same(main.Models, main.CurrentPage);
            Assert.Equal("/models/whisper-tiny.slm", main.Models.Library.LoadPanel?.Entry.Entry.Path);
            main.Models.Library.LoadPanel?.CloseCommand.Execute(null);

            await main.NavigateAsync(main.Transcribe);
            await main.Transcribe.Loader.LoadCommand.ExecuteAsync(null);
            await HeadlessApp.RenderAsync(window);
            Assert.Equal("whisper-tiny", main.Transcribe.SelectedModel?.Id);
            Assert.False(main.Transcribe.Loader.IsVisible);
        }
        finally
        {
            window.Close();
            Dispatcher.UIThread.RunJobs();
            Logger.Sink = null;
        }

        Assert.True(sink.Messages.Count == 0, string.Join("\n", sink.Messages.Distinct()));
    });
}
