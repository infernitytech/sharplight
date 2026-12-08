using Avalonia;
using Avalonia.Headless;
using Avalonia.Logging;
using Avalonia.Media.Imaging;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Tests.FirstRun;
using Sharplight.Studio.Platform;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.ViewModels.Models;
using Sharplight.Studio.ViewModels.Settings;
using Sharplight.Studio.Views;

namespace Sharplight.Studio.Tests;

/// <summary>
/// One screenshot test per page and per Settings tab and Discover source, in the light and the dark theme at 1440 and 900 pixels wide. The pages
/// are filled with demo data, and each test checks that the page binds without errors and that no control is clipped or painted over its
/// neighbours (<see cref="LayoutChecker"/>), then saves the frame as a PNG. There are no golden images: the PNGs are test artifacts that CI
/// uploads (<c>studio.yml</c>) for a human to look at, into <c>SHARPLIGHT_STUDIO_SCREENSHOTS</c> (default: <c>page-screenshots</c> in the test output).
/// </summary>
public sealed class PageScreenshotTests
{
    private static readonly (double Width, double Height)[] s_sizes = [(1440, 900), (900, 600)];

    private static readonly (string Name, Func<MainWindowViewModel, MainWindow, Task> Show)[] s_pages =
    [
        ("chat", (model, _) => model.NavigateAsync(model.Chat)),
        ("welcome", async (model, window) =>
        {
            await model.NavigateAsync(model.Welcome);
            await model.Welcome.Loading;
            await HeadlessApp.WaitForAsync(window, () => model.Welcome.HasItems);
        }),
        ("chat-get-model", async (model, _) =>
        {
            await model.NavigateAsync(model.Chat);
            model.Chat.NewChatCommand.Execute(null);
        }),
        ("transcribe", (model, _) => model.NavigateAsync(model.Transcribe)),
        ("speak", (model, _) => model.NavigateAsync(model.Speak)),
        ("converse", (model, _) => model.NavigateAsync(model.Converse)),
        ("search", (model, _) => model.NavigateAsync(model.Search)),
        ("audio", (model, _) => model.NavigateAsync(model.Audio)),
        ("image", (model, _) => model.NavigateAsync(model.Image)),
        ("video", (model, _) => model.NavigateAsync(model.Video)),
        ("vision", (model, _) => model.NavigateAsync(model.Vision)),
        ("enhance", (model, _) => model.NavigateAsync(model.Enhance)),
        ("3d", (model, _) => model.NavigateAsync(model.ThreeD)),
        ("3d-result", async (model, _) =>
        {
            await model.NavigateAsync(model.ThreeD);
            model.ThreeD.Show(Fakes.FakeMeshGenerator.Torus(96, 48).WithNormals(), "torus");
        }),
        ("3d-tracks", async (model, window) =>
        {
            await model.NavigateAsync(model.ThreeD);
            var torus = Fakes.FakeMeshGenerator.Torus(96, 48);
            var cloud = new Sharplight.ThreeD.Mesh3D(torus.Positions, ReadOnlyMemory<int>.Empty, torus.Colors);
            var queries = ViewModels.ThreeD.TrackDrawing.Grid(160, 120, 3);
            ViewModels.ThreeD.TrackViewViewModel View(int v)
            {
                var track = new Sharplight.ThreeD.TrackedPoints(queries.ToArray(), queries.Select(q => q + new System.Numerics.Vector2(8 * v, 3 * v)).ToArray(),
                    queries.Select((_, i) => v > 0 && i % 4 == 0 ? 0.2f : 0.9f).ToArray(), queries.Select((_, i) => v > 0 && i % 3 == 1 ? 0.1f : 0.8f).ToArray());
                return new ViewModels.ThreeD.TrackViewViewModel($"View {v + 1} · view{v}.png", Sharplight.Studio.Services.Imaging.ImageFiles.ToPng(Fakes.FakeImageGenerator.Gradient(160, 120, v)),
                    160, 120, ViewModels.ThreeD.TrackDrawing.Markers(track), ViewModels.ThreeD.TrackDrawing.Summarize(track));
            }

            model.ThreeD.Show(cloud, "scene", [View(0), View(1), View(2)],
                [.. Enumerable.Range(0, 9).Select(i => new ViewModels.ThreeD.MeshMarker(cloud.Position(i * 120), ViewModels.ThreeD.TrackDrawing.ColorOf(i)))]);
            // The tracks sit under the viewer: scroll the workspace down to them.
            await HeadlessApp.WaitForAsync(window, () => window.GetVisualDescendants().OfType<Controls.TrackPointsView>().Any(view => view.Markers is { Count: > 0 }));
            window.UpdateLayout();
            var scroller = window.GetVisualDescendants().OfType<ThreeDPage>().Single().GetVisualDescendants().OfType<Avalonia.Controls.ScrollViewer>()
                .MaxBy(viewer => viewer.Extent.Height - viewer.Viewport.Height)!;
            scroller.ScrollToEnd();
            window.UpdateLayout();
        }),
        ("tasks", (model, _) => model.NavigateAsync(model.Tasks)),
        ("server", (model, _) => model.NavigateAsync(model.Server)),
        ("stats", (model, _) => model.NavigateAsync(model.Stats)),
        ("nav-collapsed-groups", async (model, _) =>
        {
            await model.NavigateAsync(model.Chat);
            foreach (var group in model.Navigation.Groups.Where(group => group.Id != "text"))
            {
                group.IsExpanded = false;
            }
        }),
        ("models-discover-verified", async (model, window) => await ShowDiscoverAsync(model, window, discover => discover.ShowVerifiedCommand.Execute(null))),
        ("models-discover-hub", async (model, window) => await ShowDiscoverAsync(model, window, discover => discover.ShowHubSearchCommand.Execute(null))),
        ("models-discover-feed", async (model, window) =>
        {
            await ShowDiscoverAsync(model, window, discover => discover.ShowFeedCommand.Execute(null));
            await model.Models.Discover.Feed.LoadAsync();
            await HeadlessApp.WaitForAsync(window, () => model.Models.Discover.Feed.Entries.Count > 0);
        }),
        ("models-library", async (model, _) =>
        {
            await model.NavigateAsync(model.Models);
            model.Models.SelectedTab = ModelsPageViewModel.LibraryTab;
        }),
        ("models-library-cleanup", async (model, window) =>
        {
            await model.NavigateAsync(model.Models);
            model.Models.SelectedTab = ModelsPageViewModel.LibraryTab;
            var library = model.Models.Library;
            await library.RefreshAsync();
            library.IsSelecting = true;
            library.SelectAllCommand.Execute(null);
            foreach (var entry in library.Entries.Take(2))
            {
                entry.FeedUpdateVersion = "1.1.0";
            }

            if (library.Entries.FirstOrDefault() is { } first)
            {
                first.ShowBreakdown(new Services.Maintenance.ModelSizeBreakdown(5_000_000_000, 4_600_000_000, 12_000_000, [new("vulkan", "NVIDIA RTX PRO 4500", "spirv, pipeline-cache", 310_000_000, 640), new("cuda", "sm_120", "ptx, cubin", 60_000_000, 120)], 8_000_000, true));
                first.IsBreakdownOpen = true;
            }

            library.Confirmation = new ConfirmationViewModel("Delete 3 models? This frees 12.4 GB. 1 model is skipped because it is in use: qwen3.", "Delete", true, () => Task.CompletedTask, _ => { },
                "Unload qwen3", () => Task.CompletedTask);
            await HeadlessApp.RenderAsync(window);
        }),
        ("models-library-importing", async (model, window) =>
        {
            await model.NavigateAsync(model.Models);
            model.Models.SelectedTab = ModelsPageViewModel.LibraryTab;
            model.Models.Library.Confirmation = new ConfirmationViewModel("Import 2 packages (3.1 GB) into the model store? They were checked and are valid: a, b. Not imported: broken.slm: Not a valid package.", "Import", false, () => Task.CompletedTask, _ => { });
            await HeadlessApp.RenderAsync(window);
        }),
        ("models-storage", async (model, window) =>
        {
            await model.NavigateAsync(model.Models);
            model.Models.SelectedTab = ModelsPageViewModel.StorageTab;
            await HeadlessApp.WaitForAsync(window, () => model.Models.Storage.IsMeasured);
        }),
        ("models-resident", async (model, _) =>
        {
            await model.NavigateAsync(model.Models);
            model.Models.SelectedTab = ModelsPageViewModel.ResidentTab;
        }),
        ("models-downloads", async (model, _) =>
        {
            await model.NavigateAsync(model.Models);
            model.Models.SelectedTab = ModelsPageViewModel.DownloadsTab;
        }),
        ("settings-general", (model, _) => ShowSettingsAsync(model, SettingsTab.General)),
        ("settings-storage", (model, _) => ShowSettingsAsync(model, SettingsTab.Storage)),
        ("settings-models", (model, _) => ShowSettingsAsync(model, SettingsTab.Models)),
        ("settings-engine", (model, _) => ShowSettingsAsync(model, SettingsTab.Engine)),
        ("settings-updates", (model, _) => ShowSettingsAsync(model, SettingsTab.Updates)),
        ("settings-data", (model, _) => ShowSettingsAsync(model, SettingsTab.DataAndAbout)),
    ];

    public static TheoryData<string, string, int> Cases
    {
        get
        {
            var data = new TheoryData<string, string, int>();
            foreach (var (name, _) in s_pages)
            {
                foreach (string theme in new[] { "light", "dark" })
                {
                    foreach (var (width, _) in s_sizes)
                    {
                        data.Add(name, theme, (int)width);
                    }
                }
            }

            return data;
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public Task Page_RendersWithoutBindingErrorsOrClippedControls(string page, string theme, int width) => HeadlessApp.RunAsync(async () =>
    {
        double height = s_sizes.Single(size => (int)size.Width == width).Height;
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var rig = new FeedCatalogTests.Rig();
        await FeedCatalogTests.PublishAlphaAsync(rig);
        await WelcomeFeed.PublishAsync(rig);
        await DemoData.FillAsync(rig.Services);
        if (page == "chat-get-model")
        {
            foreach (var resident in rig.Services.Runtime.LoadedModels.ToList())
            {
                await rig.Services.Runtime.UnloadAsync(resident.Id);
            }
        }

        new ThemeService(Application.Current!).Apply(theme == "dark" ? AppTheme.Dark : AppTheme.Light, "Violet");
        var viewModel = new MainWindowViewModel(rig.All);
        var window = new MainWindow { DataContext = viewModel, Width = width, Height = height };
        window.Show();
        try
        {
            await s_pages.Single(entry => entry.Name == page).Show(viewModel, window);
            await HeadlessApp.RenderAsync(window);
            await HeadlessApp.RenderAsync(window);

            var problems = LayoutChecker.Find(window, IsChecked).Distinct().Take(8).ToList();
            Save(window, $"{page}-{theme}-{width}");
            Assert.True(problems.Count == 0, $"{page} ({theme}, {width} px):\n" + string.Join("\n", problems));
        }
        finally
        {
            window.Close();
            Dispatcher.UIThread.RunJobs();
            Logger.Sink = null;
        }

        Assert.True(sink.Messages.Count == 0, string.Join("\n", sink.Messages.Distinct()));
    });

    public static TheoryData<string, int, string> EngineCudaCases
    {
        get
        {
            var data = new TheoryData<string, int, string>();
            foreach (string variant in new[] { "cuda-chosen", "cuda-fallback", "cuda-unavailable" })
            {
                foreach (string theme in new[] { "light", "dark" })
                {
                    foreach (var (width, _) in s_sizes)
                    {
                        data.Add(theme, (int)width, variant);
                    }
                }
            }

            return data;
        }
    }

    /// <summary>
    /// Settings &gt; Engine on an NVIDIA GPU that Vulkan and CUDA both drive: the provider picker with CUDA chosen, the same with a driver too old for
    /// CUDA (the note and Vulkan in use), and a machine where CUDA is not available at all (no picker, the note).
    /// </summary>
    [Theory]
    [MemberData(nameof(EngineCudaCases))]
    public Task EngineSettings_WithCudaDevices_RendersWithoutBindingErrorsOrClippedControls(string theme, int width, string variant) => HeadlessApp.RunAsync(async () =>
    {
        double height = s_sizes.Single(size => (int)size.Width == width).Height;
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var rig = new FeedCatalogTests.Rig();
        var discovery = variant switch
        {
            "cuda-fallback" => ProviderFixtures.Discover(cudaDriver: "12.8"),
            "cuda-unavailable" => ProviderFixtures.Discover(cudaAvailability: ProviderAvailability.Unavailable("libcuda.so.1 was not found: no NVIDIA driver is installed"), cudaListed: false),
            _ => ProviderFixtures.Discover(),
        };
        ProviderFixtures.Wire(rig.Services, discovery);
        if (variant != "cuda-unavailable")
        {
            string key = rig.Services.Runtime.Gpus[0].Key;
            rig.Services.Settings.Update(current => current with { DeviceProviders = new Dictionary<string, ProviderChoice> { [key] = ProviderChoice.Cuda } });
        }

        new ThemeService(Application.Current!).Apply(theme == "dark" ? AppTheme.Dark : AppTheme.Light, "Violet");
        var viewModel = new MainWindowViewModel(rig.All);
        var window = new MainWindow { DataContext = viewModel, Width = width, Height = height };
        window.Show();
        try
        {
            await ShowSettingsAsync(viewModel, SettingsTab.Engine);
            await HeadlessApp.RenderAsync(window);
            await HeadlessApp.RenderAsync(window);

            var texts = window.GetVisualDescendants().OfType<Avalonia.Controls.TextBlock>().Where(block => block.IsEffectivelyVisible).Select(block => block.Text ?? "").ToList();
            Assert.Contains("Compute devices", texts);
            Assert.Equal(variant != "cuda-chosen", texts.Any(text => text.Contains("Vulkan is used", StringComparison.Ordinal)));
            // The closed provider picker names the choice and, where it differs, the provider that runs; with nothing to pick it is disabled (#731).
            string expected = variant switch
            {
                "cuda-chosen" => "CUDA",
                "cuda-fallback" => "CUDA (not available, using Vulkan)",
                _ => "Automatic (Vulkan)",
            };
            var picker = window.GetVisualDescendants().OfType<Avalonia.Controls.ComboBox>().Single(box => box.Name == "ProviderBox");
            Assert.True(picker.IsEffectivelyVisible);
            Assert.Equal(variant != "cuda-unavailable", picker.IsEnabled);
            Assert.Contains(picker.GetVisualDescendants().OfType<Avalonia.Controls.TextBlock>(), block => block.Text == expected);
            var problems = LayoutChecker.Find(window, IsChecked).Distinct().Take(8).ToList();
            Save(window, $"settings-engine-{variant}-{theme}-{width}");
            Assert.True(problems.Count == 0, $"settings-engine {variant} ({theme}, {width} px):\n" + string.Join("\n", problems));
        }
        finally
        {
            window.Close();
            Dispatcher.UIThread.RunJobs();
            Logger.Sink = null;
        }

        Assert.True(sink.Messages.Count == 0, string.Join("\n", sink.Messages.Distinct()));
    });

    public static TheoryData<string, int> SearchCases
    {
        get
        {
            var data = new TheoryData<string, int>();
            foreach (string theme in new[] { "light", "dark" })
            {
                foreach (var (width, _) in s_sizes)
                {
                    data.Add(theme, (int)width);
                }
            }

            return data;
        }
    }

    /// <summary>The Search page after a hybrid Ask: highlighted passages with their places, the answer with its citations, the watch switch and the chat model picker.</summary>
    [Theory]
    [MemberData(nameof(SearchCases))]
    public Task SearchPage_WithResultsAndAnAnswer_RendersWithoutBindingErrorsOrClippedControls(string theme, int width) => HeadlessApp.RunAsync(async () =>
    {
        double height = s_sizes.Single(size => (int)size.Width == width).Height;
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var rig = new FeedCatalogTests.Rig();
        await DemoData.FillAsync(rig.Services);
        rig.Services.Runtime.Add(new Fakes.FakeModel("fake-embed") { Kind = ModelKindCatalog.Embeddings, Embedder = new Fakes.FakeTextEmbedder() });
        var chat = rig.Services.Runtime.LoadedModels.First(model => model.Id == "qwen3-0.6b");
        string folder = Path.Combine(rig.Services.Directory, "docs");
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "harbour.md"), "# Harbour\nThe ship engine roared as the ship left the harbour. The cat watched the ship from the quay.\n");
        DocumentFixtures.Pdf(Path.Combine(folder, "manual.pdf"), "Page one is about taxes.", "Engine maintenance: check the ship engine every week.");
        File.WriteAllText(Path.Combine(folder, "pets.txt"), "The dog barks. The cat sleeps.\n");

        new ThemeService(Application.Current!).Apply(theme == "dark" ? AppTheme.Dark : AppTheme.Light, "Violet");
        var viewModel = new MainWindowViewModel(rig.All with { Dispatcher = new AvaloniaDispatcher() });
        var window = new MainWindow { DataContext = viewModel, Width = width, Height = height };
        window.Show();
        try
        {
            await viewModel.NavigateAsync(viewModel.Search);
            var page = viewModel.Search;
            await HeadlessApp.WaitForAsync(window, () => page.HasModel && page.CanAskModel);
            page.SetFolder(folder);
            page.WatchFolder = true;
            page.IndexCommand.Execute(null);
            await page.Queue.Items.Last().Completion.WaitAsync(TimeSpan.FromSeconds(30));
            await HeadlessApp.WaitForAsync(window, () => page.HasIndex);
            page.Panel.Apply(new Dictionary<string, string> { ["mode"] = "hybrid", ["topk"] = "3" });
            page.Query = "how do I look after the ship engine";
            await HeadlessApp.WaitForAsync(window, () => page.AskCommand.CanExecute(null));
            ((Fakes.FakeModel)chat).Script.Clear();
            ((Fakes.FakeModel)chat).Script.AddRange([Services.Runtime.ChatStreamUpdate.Content("Check the ship engine every week [1], and watch it when the ship leaves the harbour [2]."),
                Services.Runtime.ChatStreamUpdate.Finished(new MessageStats())]);
            page.AskCommand.Execute(null);
            var ask = page.Queue.Items.Last();
            await ask.Completion.WaitAsync(TimeSpan.FromSeconds(30));
            // HasResults and HasAnswer already hold mid-run (the passages and the streamed answer are shown while the model writes); the
            // citations only come with the final post of the run. The item's status is posted on the same dispatcher after that, so once
            // it is finished the page shows the whole answer (#2403: waiting for HasAnswer alone could see the streamed text without citations).
            await HeadlessApp.WaitForAsync(window, () => ask.IsFinished);
            Assert.True(ask.Status == Sharplight.Studio.ViewModels.Inference.RunStatus.Completed, $"the Ask run ended {ask.Status}: {ask.Detail} (notice: {page.Notice})");
            Assert.True(page.HasResults && page.HasAnswer, $"results {page.Results.Count}, answer \"{page.Answer}\"");
            Assert.NotEmpty(page.AnswerCitations);
            page.FocusResultCommand.Execute(page.Results[0]);
            await HeadlessApp.RenderAsync(window);
            await HeadlessApp.RenderAsync(window);

            var problems = LayoutChecker.Find(window, IsChecked).Distinct().Take(8).ToList();
            Save(window, $"search-results-{theme}-{width}");
            Assert.True(problems.Count == 0, $"search results ({theme}, {width} px):\n" + string.Join("\n", problems));
            page.WatchFolder = false;
        }
        finally
        {
            window.Close();
            Dispatcher.UIThread.RunJobs();
            Logger.Sink = null;
        }

        Assert.True(sink.Messages.Count == 0, string.Join("\n", sink.Messages.Distinct()));
    });

    public static TheoryData<string, string, string, int> LibraryLoaderCases
    {
        get
        {
            var data = new TheoryData<string, string, string, int>();
            foreach (string page in new[] { "chat", "transcribe" })
            {
                foreach (string state in new[] { "loading", "error" })
                {
                    foreach (string theme in new[] { "light", "dark" })
                    {
                        foreach (var (width, _) in s_sizes)
                        {
                            data.Add(page, state, theme, (int)width);
                        }
                    }
                }
            }

            return data;
        }
    }

    /// <summary>
    /// *Load from library* (#1364) while a load runs (progress, a long status, Cancel) and after one failed (the error, Dismiss), on the chat page
    /// and a task page (InferenceFrame): next to the drop-down, Load and Options… the status line must not clip anything, also at 900 px (#1370).
    /// </summary>
    [Theory]
    [MemberData(nameof(LibraryLoaderCases))]
    public Task LibraryLoader_LoadingOrFailed_RendersWithoutBindingErrorsOrClippedControls(string page, string state, string theme, int width) => HeadlessApp.RunAsync(async () =>
    {
        double height = s_sizes.Single(size => (int)size.Width == width).Height;
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var rig = new FeedCatalogTests.Rig();
        await DemoData.FillAsync(rig.Services);
        string kind = page == "chat" ? ModelKinds.TextGeneration : ModelKinds.SpeechRecognition;
        const string name = "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL-with-a-long-variant-name";
        rig.Services.Library.Entries.Add(new Services.Library.LibraryEntry
        {
            Id = name,
            DisplayName = name,
            Path = "/models/library-loader-1370/model.slm",
            Format = "SLM",
            Kind = kind,
            SizeBytes = 17_700_000_000,
        });
        using var release = new SemaphoreSlim(0);
        var cancellation = TestContext.Current.CancellationToken;
        rig.Services.Runtime.Customize = state == "loading"
            ? _ => release.Wait(cancellation)
            : _ => throw new InvalidOperationException(
                "The device ran out of memory while uploading blk.47.ffn_down_exps.weight (2.1 GB): 23.4 GB of 24.0 GB are in use by other models; unload one or choose a smaller quantization.");
        new ThemeService(Application.Current!).Apply(theme == "dark" ? AppTheme.Dark : AppTheme.Light, "Violet");
        var viewModel = new MainWindowViewModel(rig.All with { Dispatcher = new AvaloniaDispatcher() });
        var window = new MainWindow { DataContext = viewModel, Width = width, Height = height };
        window.Show();
        Task? load = null;
        try
        {
            Sharplight.Studio.ViewModels.Inference.LibraryLoaderViewModel loader;
            if (page == "chat")
            {
                await viewModel.NavigateAsync(viewModel.Chat);
                loader = viewModel.Chat.Loader;
            }
            else
            {
                await viewModel.NavigateAsync(viewModel.Transcribe);
                loader = viewModel.Transcribe.Loader;
            }

            await HeadlessApp.WaitForAsync(window, () => loader.Entries.Any(entry => entry.Entry.DisplayName == name));
            loader.SelectedEntry = loader.Entries.Single(entry => entry.Entry.DisplayName == name);
            load = loader.LoadCommand.ExecuteAsync(null);
            if (state == "loading")
            {
                // The fake reports its progress, then holds the load; a status as long as a real one (tensor names) replaces the short one.
                await HeadlessApp.WaitForAsync(window, () => loader.IsLoading && loader.Progress > 0);
                loader.Status = $"Loading {name}… uploading blk.47.ffn_down_exps.weight (2.1 GB) to NVIDIA GeForce RTX 4090";
            }
            else
            {
                await load;
                Assert.True(loader.HasError);
            }

            await HeadlessApp.RenderAsync(window);
            await HeadlessApp.RenderAsync(window);

            var problems = LayoutChecker.Find(window, IsChecked).Distinct().Take(8).ToList();
            Save(window, $"{page}-library-{state}-{theme}-{width}");
            Assert.True(problems.Count == 0, $"{page} library {state} ({theme}, {width} px):\n" + string.Join("\n", problems));

            // Every part of the loader is shown, with room, inside the page's header.
            var view = window.GetVisualDescendants().OfType<Sharplight.Studio.Views.Inference.LibraryLoaderView>().Single(candidate => candidate.IsEffectivelyVisible);
            var header = view.GetVisualAncestors().OfType<Avalonia.Controls.Border>().First(border => border.Padding.Left > 0);
            string[] parts = ["LibraryModels", "LoadFromLibrary", "LoadOptions", "LibraryLoadStatusText", state == "loading" ? "CancelLibraryLoad" : "DismissLoadError"];
            foreach (string part in parts)
            {
                var control = view.GetVisualDescendants().OfType<Avalonia.Controls.Control>().Single(candidate => candidate.Name == part);
                Assert.True(control.IsEffectivelyVisible, $"{part} is hidden");
                var bounds = LayoutChecker.BoundsIn(control, header);
                // Buttons whole; the drop-down and the status may trim, but keep some room.
                double wanted = control.DesiredSize.Width - control.Margin.Left - control.Margin.Right;
                double least = control is Avalonia.Controls.Button ? wanted : Math.Min(wanted, 100);
                Assert.True(bounds.Width >= least - 0.5 && bounds.X >= 0 && bounds.Right <= header.Bounds.Width - header.Padding.Right + 0.5,
                    $"{part} at {bounds} in a header {header.Bounds.Width} px wide ({page} library {state}, {width} px)");
            }
        }
        finally
        {
            release.Release();
            if (load is not null)
            {
                await load;
            }

            window.Close();
            Dispatcher.UIThread.RunJobs();
            Logger.Sink = null;
        }

        Assert.True(sink.Messages.Count == 0, string.Join("\n", sink.Messages.Distinct()));
    });

    private static readonly string[] s_audioModelStates = ["audio-music-ace-step", "speak-vibevoice-script", "speak-csm-script", "speak-omnivoice-design", "transcribe-speakers", "speak-license-notice", "converse-live",
        "converse-reply"];

    public static TheoryData<string, string, int> AudioModelCases
    {
        get
        {
            var data = new TheoryData<string, string, int>();
            foreach (string state in s_audioModelStates)
            {
                foreach (string theme in new[] { "light", "dark" })
                {
                    foreach (var (width, _) in s_sizes)
                    {
                        data.Add(state, theme, (int)width);
                    }
                }
            }

            return data;
        }
    }

    /// <summary>
    /// The pages of the audio models of 2026-11-19: ACE-Step music with lyrics, VibeVoice and CSM scripts with a voice per speaker, OmniVoice languages and voice design, diarized
    /// transcripts and the licence notice; and the Converse page (#871) in a live conversation and with a reply that fell behind real time.
    /// </summary>
    [Theory]
    [MemberData(nameof(AudioModelCases))]
    public Task AudioModelPage_RendersWithoutBindingErrorsOrClippedControls(string state, string theme, int width) => HeadlessApp.RunAsync(async () =>
    {
        double height = s_sizes.Single(size => (int)size.Width == width).Height;
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var rig = new FeedCatalogTests.Rig();
        await DemoData.FillAsync(rig.Services);
        new ThemeService(Application.Current!).Apply(theme == "dark" ? AppTheme.Dark : AppTheme.Light, "Violet");
        var viewModel = new MainWindowViewModel(rig.All with { Dispatcher = new AvaloniaDispatcher() });
        var window = new MainWindow { DataContext = viewModel, Width = width, Height = height };
        window.Show();
        try
        {
            string wav = rig.Services.Directory + "/talk.wav";
            TestWav.Write(wav, new Sharplight.Audio.AudioBuffer(new float[16000 * 8], 16000));
            switch (state)
            {
                case "audio-music-ace-step":
                {
                    var generator = new Fakes.FakeAudioGenerator();
                    var model = new Fakes.FakeModel("ace-step-1.5-turbo") { Kind = ModelKinds.AudioGeneration };
                    model.Clients[typeof(Sharplight.Audio.IAudioGenerator)] = generator;
                    rig.Services.Runtime.Add(model);
                    viewModel.OpenKind(ModelKinds.AudioGeneration, model);
                    await HeadlessApp.RenderAsync(window);
                    viewModel.Audio.Prompt = "upbeat synth pop, 120 bpm";
                    viewModel.Audio.Lyrics = "[verse]\nWalking down the neon street\n[chorus]\nWe are alive tonight";
                    viewModel.Audio.Panel.Apply(new Dictionary<string, string> { ["musiclanguage"] = "en", ["musicsteps"] = "8", ["shift"] = "3" });
                    viewModel.Audio.RunCommand.Execute(null);
                    await viewModel.Audio.Queue.Items.Single().Completion;
                    await HeadlessApp.WaitForAsync(window, () => viewModel.Audio.HasResult);
                    break;
                }

                case "speak-vibevoice-script":
                case "speak-csm-script":
                {
                    bool csm = state == "speak-csm-script";
                    var synthesizer = new Fakes.FakeSynthesizer(csm ? "csm" : "vibevoice") { Voices = csm ? ["0", "1"] : [] };
                    var model = new Fakes.FakeModel(csm ? "csm-1b" : "vibevoice-1.5b") { Kind = ModelKinds.SpeechSynthesis };
                    model.Clients[typeof(Sharplight.Speech.ISpeechSynthesizer)] = synthesizer;
                    rig.Services.Runtime.Add(model);
                    viewModel.OpenKind(ModelKinds.SpeechSynthesis, model);
                    await HeadlessApp.WaitForAsync(window, () => viewModel.Speak.IsMultiSpeaker);
                    viewModel.Speak.InputText = csm ? "Speaker 0: Did you hear that?\nSpeaker 1: Hear what?" : "Speaker 1: Welcome to the show.\nSpeaker 2: Thanks for having me.\nSpeaker 1: Let us begin.";
                    break;
                }

                case "speak-omnivoice-design":
                case "speak-license-notice":
                {
                    var synthesizer = new Fakes.FakeSynthesizer("omnivoice") { SupportedLanguages = ["abkhazian", "english", "german", "japanese"] };
                    var model = new Fakes.FakeModel("omnivoice") { Kind = ModelKinds.SpeechSynthesis };
                    model.Clients[typeof(Sharplight.Speech.ISpeechSynthesizer)] = synthesizer;
                    // The library entry and the catalog first: adding the model to the runtime selects it on the page, which looks up its licence notice.
                    rig.Services.Library.Entries.Add(new Services.Library.LibraryEntry
                    {
                        Id = "omnivoice",
                        DisplayName = "k2-fsa/OmniVoice",
                        Path = model.Path,
                        Kind = ModelKinds.SpeechSynthesis,
                        Manifest = new Sharplight.Hub.ModelManifest { Repository = "k2-fsa/OmniVoice", Tag = "latest", Alias = "omnivoice", Commit = "abc", Catalog = "omnivoice/safetensors" },
                    });
                    rig.Services.Hub.Catalog = new Sharplight.Hub.Catalog.VerifiedCatalog
                    {
                        Updated = "2026-11-19",
                        Entries = [new Sharplight.Hub.Catalog.CatalogEntry
                        {
                            Id = "omnivoice",
                            Name = "OmniVoice",
                            Kind = ModelKinds.SpeechSynthesis,
                            License = "other",
                            Notes = "LICENSE TERMS, read before use: the weights are CC-BY-NC (non-commercial use only); the bundled audio tokenizer is under the Boson Higgs Audio 2 Community License.",
                        }],
                    };
                    rig.Services.Runtime.Add(model);
                    viewModel.OpenKind(ModelKinds.SpeechSynthesis, model);
                    await HeadlessApp.WaitForAsync(window, () => viewModel.Speak.HasLicenseNotice && viewModel.Speak.Panel.Parameters.First(parameter => parameter.Key == "language").IsVisibleNow);
                    Assert.True(viewModel.Speak.HasLicenseNotice, "the licence notice of the catalog entry is shown");
                    viewModel.Speak.InputText = "Guten Tag, wie geht es Ihnen?";
                    viewModel.Speak.Panel.Apply(new Dictionary<string, string> { ["language"] = "german", ["design"] = "female, young adult, british accent" });
                    break;
                }

                case "converse-live":
                {
                    // Mid-conversation: the microphone open, the model's first words shown, its next update held back.
                    var conversation = new Fakes.FakeSpeechConversation("moshiko") { Hold = new TaskCompletionSource() };
                    var model = new Fakes.FakeModel("moshiko") { Kind = ModelKinds.SpeechToSpeech };
                    model.Clients[typeof(Sharplight.Speech.ISpeechConversation)] = conversation;
                    rig.Services.Runtime.Add(model);
                    viewModel.OpenKind(ModelKinds.SpeechToSpeech, model);
                    await HeadlessApp.RenderAsync(window);
                    viewModel.Converse.RunCommand.Execute(null);
                    await HeadlessApp.WaitForAsync(window, () => rig.Services.Audio.LastStream is not null && viewModel.Converse.IsTalking);
                    rig.Services.Audio.LastStream!.Speak(1.0);
                    await HeadlessApp.WaitForAsync(window, () => viewModel.Converse.HasText);
                    Assert.True(viewModel.Converse.IsTalking);
                    break;
                }

                case "converse-reply":
                {
                    // A clip answered on a device slower than real time: the reply, its text and the warning.
                    var conversation = new Fakes.FakeSpeechConversation("moshiko") { UpdateDelay = TimeSpan.FromSeconds(0.6) };
                    var model = new Fakes.FakeModel("moshiko") { Kind = ModelKinds.SpeechToSpeech };
                    model.Clients[typeof(Sharplight.Speech.ISpeechConversation)] = conversation;
                    rig.Services.Runtime.Add(model);
                    viewModel.OpenKind(ModelKinds.SpeechToSpeech, model);
                    string clip = rig.Services.Directory + "/hello.wav";
                    TestWav.Write(clip, new Sharplight.Audio.AudioBuffer(new float[3200], 16000));
                    await viewModel.Converse.SetAudioAsync(clip);
                    viewModel.Converse.Panel.Apply(new Dictionary<string, string> { ["listen"] = "0" });
                    viewModel.Converse.RunCommand.Execute(null);
                    await viewModel.Converse.Queue.Items.Single().Completion;
                    await HeadlessApp.WaitForAsync(window, () => viewModel.Converse.HasResult && viewModel.Converse.IsFallingBehind);
                    Assert.True(viewModel.Converse.IsFallingBehind);
                    break;
                }

                case "transcribe-speakers":
                {
                    var recognizer = new Fakes.FakeRecognizer();
                    recognizer.Script.Clear();
                    recognizer.Script.AddRange(
                    [
                        new() { Start = TimeSpan.Zero, End = TimeSpan.FromSeconds(2), Text = " Hello, how are you?", Speaker = "0" },
                        new() { Start = TimeSpan.FromSeconds(2), End = TimeSpan.FromSeconds(4), Text = " Fine, thanks. And you?", Speaker = "1" },
                        new() { Start = TimeSpan.FromSeconds(4), End = TimeSpan.FromSeconds(7), Text = " Great, let us get started.", Speaker = "0" },
                    ]);
                    var model = new Fakes.FakeModel("vibevoice-asr") { Kind = ModelKinds.SpeechRecognition };
                    model.Clients[typeof(Sharplight.Speech.ISpeechRecognizer)] = recognizer;
                    rig.Services.Runtime.Add(model);
                    viewModel.OpenKind(ModelKinds.SpeechRecognition, model);
                    await viewModel.Transcribe.SetAudioAsync(wav);
                    viewModel.Transcribe.RunCommand.Execute(null);
                    await viewModel.Transcribe.Queue.Items.Single().Completion;
                    await HeadlessApp.WaitForAsync(window, () => viewModel.Transcribe.Segments.Count == 3 && viewModel.Transcribe.HasSpeakers);
                    break;
                }
            }

            await HeadlessApp.RenderAsync(window);
            await HeadlessApp.RenderAsync(window);

            var problems = LayoutChecker.Find(window, IsChecked).Distinct().Take(8).ToList();
            Save(window, $"{state}-{theme}-{width}");
            Assert.True(problems.Count == 0, $"{state} ({theme}, {width} px):\n" + string.Join("\n", problems));
        }
        finally
        {
            viewModel.Converse.CancelCommand.Execute(null);
            window.Close();
            Dispatcher.UIThread.RunJobs();
            Logger.Sink = null;
        }

        Assert.True(sink.Messages.Count == 0, string.Join("\n", sink.Messages.Distinct()));
    });

    /// <summary>
    /// Everything except sliders (their template overlaps the row's caption by design), bare text (its line boxes overlap by a pixel or two) and the sliding
    /// indicators of an indeterminate progress bar (animated across and out of the track while a run is live: the Converse page's live conversation).
    /// </summary>
    private static bool IsChecked(Avalonia.Visual visual) => visual is not (Avalonia.Controls.Slider or Avalonia.Controls.TextBlock)
        && !(visual is Avalonia.Controls.Control { Name: { } name } && name.StartsWith("IndeterminateProgressBarIndicator", StringComparison.Ordinal));

    private static async Task ShowDiscoverAsync(MainWindowViewModel model, MainWindow window, Action<HubSearchViewModel> choose)
    {
        await model.NavigateAsync(model.Models);
        model.Models.SelectedTab = ModelsPageViewModel.DiscoverTab;
        await HeadlessApp.WaitForAsync(window, () => !model.Models.Discover.IsLoadingHighlights);
        choose(model.Models.Discover);
    }

    private static async Task ShowSettingsAsync(MainWindowViewModel model, SettingsTab tab)
    {
        await model.NavigateAsync(model.Settings);
        model.Settings.ShowTab(tab);
    }

    private static void Save(MainWindow window, string name)
    {
        string directory = Environment.GetEnvironmentVariable("SHARPLIGHT_STUDIO_SCREENSHOTS") is { Length: > 0 } configured
            ? configured
            : Path.Combine(AppContext.BaseDirectory, "page-screenshots");
        Directory.CreateDirectory(directory);
        using var frame = window.CaptureRenderedFrame();
        Assert.NotNull(frame);
        frame.Save(Path.Combine(directory, $"studio-page-{name}.png"), new PngBitmapEncoderOptions());
    }
}
