using Sharplight.Hub;
using Sharplight.Hosting.Fit;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Fit;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Settings;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Models;
using Sharplight.Studio.ViewModels.Settings;
using Sharplight.Tensors;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The "Auto (model's default)" KV cache choice (#1056): the default of new settings, sent to the engine as no type (so checkpoints that declare
/// an FP8 KV cache build f8e4m3_b32), sized with the type the model gets, and shown as the type the loaded model built.
/// </summary>
public sealed class AutoKvCacheTests
{
    private const long GiB = 1L << 30;

    static AutoKvCacheTests() => LoadOptionsViewModel.EstimateDelay = TimeSpan.FromMilliseconds(1);

    [Fact]
    public void NewSettings_AreAuto_AndTheEngineGetsNoType()
    {
        var settings = new LoadSettings();
        Assert.Equal(LoadSettings.AutoKvCacheType, settings.KvCacheType);
        Assert.True(settings.IsAutoKvCache);
        Assert.Null(settings.EngineKvCacheType);
        Assert.Equal("f16", settings.ConcreteKvCacheType());
        Assert.Equal("f8e4m3_b32", settings.ConcreteKvCacheType("f8e4m3_b32"));

        var q8 = settings with { KvCacheType = "q8_0" };
        Assert.False(q8.IsAutoKvCache);
        Assert.Equal(DataType.Q8_0, q8.EngineKvCacheType);
        Assert.Equal("q8_0", q8.ConcreteKvCacheType("f8e4m3_b32"));
        Assert.True((settings with { KvCacheType = null }).IsAutoKvCache);
        Assert.Null((settings with { KvCacheType = "" }).EngineKvCacheType);
    }

    [Fact]
    public void SettingsFile_KeepsAuto_AndSavedExplicitChoices()
    {
        using var dir = new TempDir();
        var path = dir.File("settings.json");
        JsonSettingsService.Save(path, new AppSettings());
        Assert.True(JsonSettingsService.Load(path).DefaultLoad.IsAutoKvCache);

        JsonSettingsService.Save(path, new AppSettings { DefaultLoad = new LoadSettings { KvCacheType = "f16" } });
        Assert.Equal("f16", JsonSettingsService.Load(path).DefaultLoad.KvCacheType);

        // A file of an earlier version without the key, or with a null, is Auto.
        File.WriteAllText(path, """{ "DefaultLoad": { "ContextLength": 4096 } }""");
        var missing = JsonSettingsService.Load(path).DefaultLoad;
        Assert.Equal(4096, missing.ContextLength);
        Assert.True(missing.IsAutoKvCache);
        File.WriteAllText(path, """{ "DefaultLoad": { "KvCacheType": null } }""");
        var none = JsonSettingsService.Load(path).DefaultLoad;
        Assert.True(none.IsAutoKvCache);
        Assert.Same(KvCacheChoice.All[0], KvCacheChoice.For(none.KvCacheType));
    }

    [Fact]
    public void Choices_StartWithAuto_AndMapStoredValues()
    {
        Assert.Equal(LoadSettings.AutoKvCacheType, KvCacheChoice.All[0].Value);
        Assert.StartsWith("Auto", KvCacheChoice.All[0].Name, StringComparison.Ordinal);
        Assert.Equal("f16", KvCacheChoice.For("f16").Value);
        Assert.Equal("f8e4m3_b32", KvCacheChoice.For("f8e4m3_b32").Value);
        Assert.Equal(LoadSettings.AutoKvCacheType, KvCacheChoice.For(null).Value);
        Assert.Equal(LoadSettings.AutoKvCacheType, KvCacheChoice.For("AUTO").Value);
    }

    [Fact]
    public Task SettingsPage_DefaultsToAuto_AndSavesTheChoice() => HeadlessApp.RunAsync(() =>
    {
        using var services = new TestServices();
        var page = new SettingsPageViewModel(services.Services);
        Assert.Equal(LoadSettings.AutoKvCacheType, page.KvCache.Value);

        page.KvCache = KvCacheChoice.For("q8_0");
        Assert.Equal("q8_0", services.Services.Settings.Current.DefaultLoad.KvCacheType);
        Assert.Equal("q8_0", new SettingsPageViewModel(services.Services).KvCache.Value);

        page.KvCache = KvCacheChoice.All[0];
        Assert.True(services.Services.Settings.Current.DefaultLoad.IsAutoKvCache);
        return Task.CompletedTask;
    });

    [Fact]
    public async Task LoadPanel_DefaultsToAuto_AndItsRequestCarriesNoEngineType()
    {
        using var services = new TestServices();
        var panel = await OpenAsync(services);
        Assert.Equal(LoadSettings.AutoKvCacheType, panel.KvCache.Value);
        var settings = panel.ToRequest().Settings;
        Assert.True(settings.IsAutoKvCache);
        Assert.Null(settings.EngineKvCacheType);
        // The footprint estimate went to the runtime with Auto too (the engine sizes the model's own cache).
        Assert.Contains(services.Runtime.Estimates, request => request.Settings.IsAutoKvCache);

        // An explicit choice saved as the default opens as that choice.
        services.Services.Settings.Update(current => current with { DefaultLoad = current.DefaultLoad with { KvCacheType = "f16" } });
        var explicitPanel = await OpenAsync(services);
        Assert.Equal("f16", explicitPanel.KvCache.Value);
        Assert.Equal(DataType.F16, explicitPanel.ToRequest().Settings.EngineKvCacheType);
    }

    [Fact]
    public void FitApply_KeepsAuto_UnlessTheTypeChanges()
    {
        var settings = new LoadSettings { ContextLength = 8192 };
        var fit = FitAdvisor.ToFit(settings, "f8e4m3_b32");
        Assert.Equal("f8e4m3_b32", fit.KvCacheType);
        Assert.Equal("f16", FitAdvisor.ToFit(settings).KvCacheType);

        var shorter = FitAdvisor.Apply(settings, fit with { ContextLength = 4096 }, "f8e4m3_b32");
        Assert.True(shorter.IsAutoKvCache);
        Assert.Equal(4096, shorter.ContextLength);
        Assert.Equal("q4_0", FitAdvisor.Apply(settings, fit with { KvCacheType = "q4_0" }, "f8e4m3_b32").KvCacheType);
        // The f16 the model's own FP8 cache is compared with is an explicit choice.
        Assert.Equal("f16", FitAdvisor.Apply(settings, fit with { KvCacheType = "f16" }, "f8e4m3_b32").KvCacheType);
        // Explicit settings stay explicit.
        Assert.Equal("f16", FitAdvisor.Apply(settings with { KvCacheType = "f16" }, FitAdvisor.ToFit(settings with { KvCacheType = "f16" })).KvCacheType);
    }

    [Fact]
    public async Task Sizing_OfAnFp8CheckpointOnAuto_ComparesWithF16_AndKeepsAuto()
    {
        using var services = new TestServices();
        services.Runtime.ModelKvCacheType = "f8e4m3_b32";
        services.Runtime.Memory = Card32;
        // 10 GiB of weights, 128 KiB per token of a 16-bit cache (an Auto load of this model builds FP8: 36 / 64 of that).
        services.Runtime.Estimator = request =>
        {
            var settings = request.Settings;
            double kv = settings.ContextLength * (128.0 * 1024) * DownloadEstimate.KvBytesPerElement(settings.ConcreteKvCacheType("f8e4m3_b32")) / 2;
            return new ModelFootprint(10 * GiB, (long)kv, GiB / 2);
        };
        var panel = new LoadOptionsViewModel(new LibraryEntryViewModel(Entry()), services.Services, _ => { }, () => { });
        panel.ContextLength = 32768;
        await Settle(panel);

        var fit = panel.Fit!;
        Assert.Equal(LoadSettings.AutoKvCacheType, panel.KvCache.Value);
        // The model's own cache is FP8, so the other type shown is F16, larger.
        var other = Assert.Single(fit.Sizing, row => row.Text.Contains("KV cache", StringComparison.Ordinal));
        Assert.StartsWith("F16 KV cache", other.Text, StringComparison.Ordinal);
        Assert.Contains("more", other.Text, StringComparison.Ordinal);

        // A longer context keeps the Auto choice.
        var longer = fit.Sizing.First(row => row.Text.StartsWith("Up to", StringComparison.Ordinal));
        longer.ApplyCommand.Execute(null);
        Assert.Equal(LoadSettings.AutoKvCacheType, panel.KvCache.Value);
        Assert.NotEqual(32768, panel.ContextLength);
    }

    [Fact]
    public void LoadedModel_ShowsTheBuiltType()
    {
        var model = new FakeModel("m") { Settings = new LoadSettings() };
        Assert.Equal("auto", LoadedModelViewModel.KvCacheText(model));
        Assert.Contains("KV auto", new LoadedModelViewModel(model).Detail, StringComparison.Ordinal);

        model.KvCacheType = "f8e4m3_b32";
        Assert.Contains("KV f8e4m3_b32", new LoadedModelViewModel(model).Detail, StringComparison.Ordinal);
        Assert.Equal("q8_0", LoadedModelViewModel.KvCacheText(new FakeModel("e") { Settings = new LoadSettings { KvCacheType = "q8_0" } }));
    }

    private static LibraryEntry Entry() => new()
    {
        Id = "fp8",
        DisplayName = "org/model-FP8",
        Path = "/models/fp8/model.slm",
        SizeBytes = 10 * GiB,
        TrainedContextLength = 262144,
        Manifest = new ModelManifest { Repository = "org/model-FP8", Tag = "", Alias = "fp8", Commit = "abc" },
    };

    private static async Task<LoadOptionsViewModel> OpenAsync(TestServices services)
    {
        var panel = new LoadOptionsViewModel(new LibraryEntryViewModel(Entry()), services.Services, _ => { }, () => { });
        await panel.WeightProbe.WaitAsync(TestContext.Current.CancellationToken);
        // Not just the first estimate: a newer one (the memory watch's figures, the runtime changed) supersedes it before it reaches the runtime,
        // and waiting for the superseded one alone left Runtime.Estimates empty in a loaded full-suite run (#1647).
        await Settle(panel);
        return panel;
    }

    /// <summary>A 32 GB card with 30.5 GiB free, 48 GiB of system memory.</summary>
    private static IReadOnlyList<DeviceMemory> Card32() =>
    [
        new DeviceMemory(FakeRuntime.Gpu.Id, FakeRuntime.Gpu.Name, true, 32 * GiB, (long)(30.5 * GiB), true),
        new DeviceMemory(FakeRuntime.Cpu.Id, FakeRuntime.Cpu.Name, false, 62 * GiB, 48 * GiB, true),
    ];

    /// <summary>Waits until the latest estimate is done (an estimate can be superseded by a newer one) and asserts it produced a verdict.</summary>
    private static async Task Settle(LoadOptionsViewModel panel)
    {
        for (int i = 0; i < 50; i++)
        {
            var estimate = panel.Estimate;
            await estimate.WaitAsync(TestContext.Current.CancellationToken);
            if (ReferenceEquals(estimate, panel.Estimate))
            {
                break;
            }
        }

        Assert.True(panel.Fit is not null, $"no estimate: {panel.FitError}");
    }
}
