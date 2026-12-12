using Avalonia.Controls;
using Avalonia.Logging;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Sharplight.Hub;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Platform;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Services.Settings;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Models;
using Sharplight.Studio.Views;
using Sharplight.Tensors;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The load panel's engine options (experts on disk, FP8 and FP4 tensor-core modes, the KV cache type, the step budget and KV admission of several slots): each is enabled only
/// where it applies to the device and the model, says why otherwise, and reaches the load request; the view binds them. Also the task pages
/// every runnable kind opens.
/// </summary>
public sealed class LoadOptionsFeaturesTests
{
    private const long GiB = 1L << 30;

    /// <summary>A GPU with the block-scaled FP8 and FP4 MMAs.</summary>
    private static readonly ComputeDeviceOption s_blockScaledGpu = new("cuda:0", "Test Blackwell", "Cuda", true, 32 * GiB,
        ["fp16", DeviceFeatures.BlockScaledFp8, DeviceFeatures.BlockScaledFp4]);

    static LoadOptionsFeaturesTests() => LoadOptionsViewModel.EstimateDelay = TimeSpan.FromMilliseconds(1);

    private static LibraryEntry Entry(string kind = Sharplight.Models.ModelKinds.TextGeneration) => new()
    {
        Id = "llm",
        DisplayName = "llm",
        Path = "/models/llm/model.slm",
        SizeBytes = 4 * GiB,
        Kind = kind,
        Manifest = new ModelManifest { Repository = "org/llm", Tag = "", Alias = "llm", Commit = "abc" },
    };

    private static async Task<LoadOptionsViewModel> OpenAsync(TestServices services, LibraryEntry? entry = null)
    {
        var panel = new LoadOptionsViewModel(new LibraryEntryViewModel(entry ?? Entry()), services.Services, _ => { }, () => { });
        await panel.WeightProbe.WaitAsync(TestContext.Current.CancellationToken);
        await panel.Estimate.WaitAsync(TestContext.Current.CancellationToken);
        return panel;
    }

    [Fact]
    public async Task ImageTokens_ReachTheLoadAndServiceOptions_AndNonPositiveValuesAreUnset()
    {
        using var services = new TestServices();
        var panel = await OpenAsync(services);

        Assert.Null(panel.ToRequest().Settings.ImageTokens);
        Assert.Null(panel.ToRequest().Settings.DefaultImageTokens);

        panel.ImageTokens = 1536;
        panel.DefaultImageTokens = 512;
        var settings = panel.ToRequest().Settings;
        Assert.Equal(1536, settings.ImageTokens);
        Assert.Equal(512, settings.DefaultImageTokens);
        Assert.Equal(new Sharplight.Vision.ImageTokenLimits(null, 1536), EngineModelRuntime.ImageTokensOf(settings));
        Assert.Equal(512, EngineModelRuntime.ServiceOptions(settings, null).DefaultImageTokens);

        panel.ImageTokens = -5;
        panel.DefaultImageTokens = 0;
        settings = panel.ToRequest().Settings;
        Assert.Null(settings.ImageTokens);
        Assert.Null(settings.DefaultImageTokens);
        Assert.Null(EngineModelRuntime.ImageTokensOf(settings));
        Assert.Null(EngineModelRuntime.ServiceOptions(settings, null).DefaultImageTokens);

        // The settings file remembers both.
        var path = Path.Combine(Path.GetTempPath(), $"image-tokens-{Guid.NewGuid():N}.json");
        try
        {
            JsonSettingsService.Save(path, new AppSettings { DefaultLoad = new LoadSettings { ImageTokens = 640, DefaultImageTokens = 320 } });
            var remembered = JsonSettingsService.Load(path).DefaultLoad;
            Assert.Equal(640, remembered.ImageTokens);
            Assert.Equal(320, remembered.DefaultImageTokens);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task MaxSequenceLength_ReachesTheTaskLoad_ForTextEncodersOnly_AndNonPositiveValuesAreUnset()
    {
        using var services = new TestServices();
        var language = await OpenAsync(services);
        Assert.False(language.IsTextEncoder);
        language.MaxSequenceLength = 4096;
        Assert.Null(language.ToRequest().Settings.MaxSequenceLength);

        foreach (var kind in new[] { ModelKindCatalog.Embeddings, ModelKindCatalog.Reranker })
        {
            var panel = await OpenAsync(services, Entry(kind));
            Assert.True(panel.IsTextEncoder);
            Assert.False(panel.IsLanguageModel);
            Assert.Null(panel.ToRequest().Settings.MaxSequenceLength);
            Assert.Equal(0, EngineModelRuntime.MaxSequenceLengthOf(panel.ToRequest().Settings));

            panel.MaxSequenceLength = 32768;
            var settings = panel.ToRequest().Settings;
            Assert.Equal(32768, settings.MaxSequenceLength);
            Assert.Equal(32768, EngineModelRuntime.MaxSequenceLengthOf(settings));

            panel.MaxSequenceLength = -3;
            settings = panel.ToRequest().Settings;
            Assert.Null(settings.MaxSequenceLength);
            Assert.Equal(0, EngineModelRuntime.MaxSequenceLengthOf(settings));
        }

        // A non-positive remembered value means the model's maximum too.
        Assert.Equal(0, EngineModelRuntime.MaxSequenceLengthOf(new LoadSettings { MaxSequenceLength = -1 }));

        // The settings file remembers it, and the panel opens with it.
        var path = Path.Combine(Path.GetTempPath(), $"max-sequence-{Guid.NewGuid():N}.json");
        try
        {
            JsonSettingsService.Save(path, new AppSettings { DefaultLoad = new LoadSettings { MaxSequenceLength = 2048 } });
            Assert.Equal(2048, JsonSettingsService.Load(path).DefaultLoad.MaxSequenceLength);
        }
        finally
        {
            File.Delete(path);
        }

        services.Services.Settings.Update(current => current with { DefaultLoad = current.DefaultLoad with { MaxSequenceLength = 1024 } });
        var reopened = await OpenAsync(services, Entry(ModelKindCatalog.Embeddings));
        Assert.Equal(1024, reopened.MaxSequenceLength);
        Assert.Equal(1024, reopened.ToRequest().Settings.MaxSequenceLength);
    }

    [Fact]
    public async Task LowPrecisionModes_AreOff_OnADeviceWithoutTheTensorCoreFeatures()
    {
        using var services = new TestServices();
        services.Runtime.WeightFormats = new ModelWeightFormats(BlockScaledFp8: true, Nvfp4: true);
        var panel = await OpenAsync(services);

        Assert.Equal(FakeRuntime.Gpu, panel.SelectedDevice);
        Assert.False(panel.CanUseBlockScaledFp8);
        Assert.False(panel.CanUseFp4Activations);
        Assert.StartsWith("Not available on this device", panel.BlockScaledFp8Hint, StringComparison.Ordinal);
        Assert.StartsWith("Not available on this device", panel.Fp4ActivationsHint, StringComparison.Ordinal);

        // A choice that does not apply is sent as the engine's default.
        panel.BlockScaledFp8 = false;
        panel.Fp4Activations = false;
        var settings = panel.ToRequest().Settings;
        Assert.True(settings.BlockScaledFp8);
        Assert.True(settings.Fp4Activations);
    }

    [Fact]
    public async Task LowPrecisionModes_FollowTheModelsWeights_AndReachTheRequest()
    {
        using var services = new TestServices();
        services.Runtime.Devices = [s_blockScaledGpu, FakeRuntime.Cpu];
        services.Runtime.WeightFormats = new ModelWeightFormats(BlockScaledFp8: true, Nvfp4: false);
        var panel = await OpenAsync(services);

        Assert.NotNull(panel.WeightFormats);
        Assert.True(panel.CanUseBlockScaledFp8);
        Assert.True(panel.BlockScaledFp8);
        Assert.DoesNotContain("Not available", panel.BlockScaledFp8Hint, StringComparison.Ordinal);
        Assert.False(panel.CanUseFp4Activations);
        Assert.StartsWith("Does not apply: this model has no NVFP4 weights", panel.Fp4ActivationsHint, StringComparison.Ordinal);

        panel.BlockScaledFp8 = false;
        Assert.False(panel.ToRequest().Settings.BlockScaledFp8);

        // The CPU has neither MMA.
        panel.SelectedDevice = FakeRuntime.Cpu;
        Assert.False(panel.CanUseBlockScaledFp8);
        Assert.True(panel.ToRequest().Settings.BlockScaledFp8);
    }

    [Fact]
    public async Task Fp4Activations_ApplyToNvfp4Models_UnlessTurnedOffInTheSettings()
    {
        using var services = new TestServices();
        services.Runtime.Devices = [s_blockScaledGpu, FakeRuntime.Cpu];
        services.Runtime.WeightFormats = new ModelWeightFormats(BlockScaledFp8: false, Nvfp4: true);
        var panel = await OpenAsync(services);
        Assert.True(panel.CanUseFp4Activations);
        Assert.StartsWith("Does not apply: this model has no block-scaled FP8 weights", panel.BlockScaledFp8Hint, StringComparison.Ordinal);
        panel.Fp4Activations = false;
        Assert.False(panel.ToRequest().Settings.Fp4Activations);

        using var disabled = new TestServices(new AppSettings { DisabledFeatures = [DeviceFeatures.BlockScaledFp4] });
        disabled.Runtime.Devices = [s_blockScaledGpu, FakeRuntime.Cpu];
        disabled.Runtime.WeightFormats = new ModelWeightFormats(BlockScaledFp8: false, Nvfp4: true);
        var off = await OpenAsync(disabled);
        Assert.False(off.CanUseFp4Activations);
        Assert.StartsWith("Turned off for every model in Settings", off.Fp4ActivationsHint, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Fp8KvCache_IsOffered_AndReachesTheRequest_OnEveryDevice()
    {
        using var services = new TestServices();
        var panel = await OpenAsync(services);
        var fp8 = panel.KvCacheChoices.Single(choice => choice.Value == "f8e4m3_b32");
        Assert.Contains("FP8", fp8.Name, StringComparison.Ordinal);
        Assert.Equal(LoadSettings.AutoKvCacheType, panel.KvCache.Value);

        panel.KvCache = fp8;
        Assert.Equal("f8e4m3_b32", panel.ToRequest().Settings.KvCacheType);
        panel.SelectedDevice = FakeRuntime.Cpu;
        Assert.Equal("f8e4m3_b32", panel.ToRequest().Settings.KvCacheType);
        Assert.Equal(DataType.F8E4M3_B32, DataType.Get(fp8.Value));
    }

    [Fact]
    public async Task ExpertsOnDisk_NeedsCpuOffload_OnAGpu()
    {
        using var services = new TestServices();
        var panel = await OpenAsync(services);
        Assert.True(panel.CanOffload);
        panel.ExpertsOnDisk = true;
        Assert.False(panel.ToRequest().Settings.ExpertsOnDisk);
        panel.CpuOffload = true;
        var settings = panel.ToRequest().Settings;
        Assert.True(settings.CpuOffload);
        Assert.True(settings.ExpertsOnDisk);

        panel.SelectedDevice = FakeRuntime.Cpu;
        Assert.False(panel.CanOffload);
        Assert.False(panel.ToRequest().Settings.ExpertsOnDisk);
    }

    [Fact]
    public async Task PackageGraphs_ReachTheRequest_ForPackagesOnly()
    {
        using var services = new TestServices();
        var panel = await OpenAsync(services);
        Assert.True(panel.IsPackage);
        Assert.Equal(Sharplight.Models.PackageGraphs.Auto, panel.ToRequest().Settings.PackageGraphs);

        panel.PackageGraphs = panel.PackageGraphsChoices.Single(choice => choice.Value == Sharplight.Models.PackageGraphs.Rebuild);
        Assert.Equal(Sharplight.Models.PackageGraphs.Rebuild, panel.ToRequest().Settings.PackageGraphs);

        // Other model files have no stored graphs: the choice is hidden and sent as the default.
        var gguf = await OpenAsync(services, Entry() with { Path = "/models/llm/model.gguf" });
        Assert.False(gguf.IsPackage);
        gguf.PackageGraphs = gguf.PackageGraphsChoices.Single(choice => choice.Value == Sharplight.Models.PackageGraphs.Stored);
        Assert.Equal(Sharplight.Models.PackageGraphs.Auto, gguf.ToRequest().Settings.PackageGraphs);
    }

    [Fact]
    public async Task AudioFeatures_ReachTheRequest_ForSpeechRecognizersOnly()
    {
        using var services = new TestServices();
        var speech = await OpenAsync(services, Entry() with { Path = "/models/speech/whisper.slm", Kind = Sharplight.Models.ModelKinds.SpeechRecognition });
        Assert.True(speech.IsSpeechRecognizer);
        Assert.Equal(Sharplight.Tasks.AudioFeatureExtraction.Auto, speech.ToRequest().Settings.AudioFeatureExtraction);

        speech.AudioFeatures = speech.AudioFeaturesChoices.Single(choice => choice.Value == Sharplight.Tasks.AudioFeatureExtraction.Host);
        Assert.Equal(Sharplight.Tasks.AudioFeatureExtraction.Host, speech.ToRequest().Settings.AudioFeatureExtraction);

        // Other models have no log-mel front end: the choice is hidden and sent as the default.
        var llm = await OpenAsync(services);
        Assert.False(llm.IsSpeechRecognizer);
        llm.AudioFeatures = llm.AudioFeaturesChoices.Single(choice => choice.Value == Sharplight.Tasks.AudioFeatureExtraction.Graph);
        Assert.Equal(Sharplight.Tasks.AudioFeatureExtraction.Auto, llm.ToRequest().Settings.AudioFeatureExtraction);
    }

    [Fact]
    public async Task WarmUp_ReachesTheRequest_ForSpeechRecognizersOnly()
    {
        using var services = new TestServices();
        var speech = await OpenAsync(services, Entry() with { Path = "/models/speech/whisper.slm", Kind = Sharplight.Models.ModelKinds.SpeechRecognition });
        Assert.True(speech.WarmUp);
        Assert.True(speech.ToRequest().Settings.WarmUp);

        speech.WarmUp = false;
        Assert.False(speech.ToRequest().Settings.WarmUp);

        // Other models have nothing to warm up: the choice is hidden and sent as the default.
        var llm = await OpenAsync(services);
        llm.WarmUp = false;
        Assert.True(llm.ToRequest().Settings.WarmUp);
    }

    [Fact]
    public async Task OwnVoice_IsOnByDefault_AndReachesTheRequest_ForLanguageModels()
    {
        using var services = new TestServices();
        var llm = await OpenAsync(services, Entry() with { Path = "/models/llm/model.gguf" });
        Assert.True(llm.IsLanguageModel);
        Assert.True(llm.OwnVoice);
        Assert.True(llm.ToRequest().Settings.OwnVoice);

        llm.OwnVoice = false;
        Assert.False(llm.ToRequest().Settings.OwnVoice);

        // Other kinds have no own voice: the switch is hidden and sent as the default.
        var speech = await OpenAsync(services, Entry() with { Path = "/models/speech/whisper.slm", Kind = Sharplight.Models.ModelKinds.SpeechRecognition });
        Assert.False(speech.IsLanguageModel);
        speech.OwnVoice = false;
        Assert.True(speech.ToRequest().Settings.OwnVoice);
    }

    [Fact]
    public async Task MatrixPrecisionAndExpertReads_ReachTheRequest()
    {
        using var services = new TestServices();
        var panel = await OpenAsync(services);
        var settings = panel.ToRequest().Settings;
        Assert.Equal(Sharplight.Runtime.MatrixPrecision.Strict, settings.MatrixPrecision);
        Assert.Null(settings.ExpertReadDepth);
        Assert.Equal(1, settings.ExpertPredictionLayers);

        panel.MatrixPrecision = panel.MatrixPrecisionChoices.Single(choice => choice.Value == Sharplight.Runtime.MatrixPrecision.Fast);
        panel.ExpertReadDepth = 24;
        panel.ExpertPredictionLayers = 2;
        settings = panel.ToRequest().Settings;
        Assert.Equal(Sharplight.Runtime.MatrixPrecision.Fast, settings.MatrixPrecision);
        Assert.Equal(24, settings.ExpertReadDepth);
        Assert.Equal(2, settings.ExpertPredictionLayers);
    }

    [Fact]
    public async Task PerformanceOverrides_DefaultToTheEngine_AndReachTheRequestAndTheSettingsFile()
    {
        using var services = new TestServices();
        var panel = await OpenAsync(services);
        Assert.Equal(PerformanceOptions.Default, panel.ToRequest().Settings.Performance);

        panel.Bf16ResidualStream = TriStateChoice.For(true);
        panel.Bf16GatedActivations = TriStateChoice.For(false);
        panel.FusedAttentionGate = TriStateChoice.For(true);
        panel.F16RerankerAttention = TriStateChoice.For(false);
        panel.QuantizedDenoiserActivations = TriStateChoice.For(true);
        var settings = panel.ToRequest().Settings;
        Assert.True(settings.Performance.Bf16ResidualStream);
        Assert.False(settings.Performance.Bf16GatedActivations);
        Assert.Null(settings.Performance.Bf16ProjectionOutputs);
        Assert.True(settings.Performance.FusedAttentionGate);
        Assert.False(settings.Performance.F16RerankerAttention);
        Assert.True(settings.Performance.QuantizedDenoiserActivations);

        using var dir = new TempDir();
        var path = dir.File("settings.json");
        JsonSettingsService.Save(path, new AppSettings { DefaultLoad = settings });
        var loaded = JsonSettingsService.Load(path).DefaultLoad;
        Assert.Equal(settings.Performance, loaded.Performance);

        // A panel opened on saved settings shows them.
        using var saved = new TestServices(new AppSettings { DefaultLoad = loaded });
        var reopened = await OpenAsync(saved);
        Assert.Equal(true, reopened.Bf16ResidualStream.Value);
        Assert.Equal(false, reopened.Bf16GatedActivations.Value);
        Assert.Null(reopened.Bf16ProjectionOutputs.Value);
        Assert.Equal(false, reopened.F16RerankerAttention.Value);
        Assert.Equal(true, reopened.QuantizedDenoiserActivations.Value);

        // A settings file of an earlier version has none.
        File.WriteAllText(path, """{ "DefaultLoad": { "ContextLength": 4096 } }""");
        Assert.Equal(PerformanceOptions.Default, JsonSettingsService.Load(path).DefaultLoad.Performance);
    }

    [Fact]
    public async Task TaskModels_DoNotProbeWeights_OrShowTheLanguageModelOptions()
    {
        using var services = new TestServices();
        var panel = await OpenAsync(services, Entry(Sharplight.Models.ModelKinds.VideoEnhancement));
        Assert.False(panel.IsLanguageModel);
        Assert.Null(panel.WeightFormats);
    }

    [Fact]
    public Task View_BindsTheOptions_AndEnablesThemByApplicability() => HeadlessApp.RunAsync(async () =>
    {
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var services = new TestServices(dispatcher: new AvaloniaDispatcher());
        services.Runtime.Devices = [s_blockScaledGpu, FakeRuntime.Cpu];
        services.Runtime.WeightFormats = new ModelWeightFormats(BlockScaledFp8: true, Nvfp4: false);
        var panel = new LoadOptionsViewModel(new LibraryEntryViewModel(Entry()), services.Services, _ => { }, () => { });
        var window = new Window { Content = new LoadOptionsView { DataContext = panel }, Width = 520, Height = 1400 };
        window.Show();
        try
        {
            await panel.WeightProbe;
            await HeadlessApp.RenderAsync(window);
            var view = window.GetVisualDescendants().OfType<LoadOptionsView>().Single();
            var fp8 = view.FindControl<ToggleSwitch>("BlockScaledFp8Toggle")!;
            var fp4 = view.FindControl<ToggleSwitch>("Fp4ActivationsToggle")!;
            var kv = view.FindControl<ComboBox>("KvCachePicker")!;
            Assert.True(fp8.IsEffectivelyEnabled);
            Assert.True(fp8.IsChecked);
            Assert.False(fp4.IsEffectivelyEnabled);
            Assert.Equal(panel.Fp4ActivationsHint, ToolTip.GetTip(fp4));
            kv.SelectedItem = panel.KvCacheChoices.Single(choice => choice.Value == "f8e4m3_b32");
            Assert.Equal("f8e4m3_b32", panel.KvCache.Value);

            fp8.IsChecked = false;
            Assert.False(panel.BlockScaledFp8);
            panel.Slots = 4;
            await HeadlessApp.RenderAsync(window);

            panel.SelectedDevice = FakeRuntime.Cpu;
            await HeadlessApp.RenderAsync(window);
            Assert.False(fp8.IsEffectivelyEnabled);
        }
        finally
        {
            panel.CloseCommand.Execute(null);
            window.Close();
            Dispatcher.UIThread.RunJobs();
            Logger.Sink = null;
        }

        Assert.True(sink.Messages.Count == 0, string.Join("\n", sink.Messages.Distinct()));
    });

    [Fact]
    public Task View_ShowsTheLongestInput_ForTextEncodersOnly() => HeadlessApp.RunAsync(async () =>
    {
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var services = new TestServices(dispatcher: new AvaloniaDispatcher());
        foreach (var (kind, shown) in new[] { (ModelKindCatalog.Embeddings, true), (Sharplight.Models.ModelKinds.TextGeneration, false) })
        {
            var panel = new LoadOptionsViewModel(new LibraryEntryViewModel(Entry(kind)), services.Services, _ => { }, () => { });
            var window = new Window { Content = new LoadOptionsView { DataContext = panel }, Width = 520, Height = 1400 };
            window.Show();
            try
            {
                await panel.WeightProbe;
                await HeadlessApp.RenderAsync(window);
                var view = window.GetVisualDescendants().OfType<LoadOptionsView>().Single();
                var box = view.FindControl<NumericUpDown>("MaxSequenceLengthBox")!;
                Assert.Equal(shown, box.IsEffectivelyVisible);
                if (shown)
                {
                    box.Value = 4096;
                    Assert.Equal(4096, panel.MaxSequenceLength);
                    Assert.Equal(4096, panel.ToRequest().Settings.MaxSequenceLength);
                }
            }
            finally
            {
                panel.CloseCommand.Execute(null);
                window.Close();
                Dispatcher.UIThread.RunJobs();
            }
        }

        Logger.Sink = null;
        Assert.True(sink.Messages.Count == 0, string.Join("\n", sink.Messages.Distinct()));
    });

    [Fact]
    public void EveryRunnableKind_OpensATaskPage_ThatConstructsWithItsViewModels()
    {
        using var services = new TestServices();
        var window = new MainWindowViewModel(services.Services);
        var pages = window.Pages.OfType<InferencePageViewModel>().ToList();
        Assert.Contains(pages, page => page is ViewModels.Video.VideoEnhancementPageViewModel);
        foreach (var page in pages)
        {
            Assert.False(string.IsNullOrEmpty(page.Title));
            Assert.False(string.IsNullOrEmpty(page.KindNoun));
            Assert.NotNull(page.Parameters);
            Assert.NotNull(page.Queue);
            Assert.False(page.HasModel);
        }

        foreach (var kind in ModelKindCatalog.All.Where(kind => kind.Runnable))
        {
            Assert.True(window.OpenKind(kind.Id, null), kind.Id);
        }
    }
}
