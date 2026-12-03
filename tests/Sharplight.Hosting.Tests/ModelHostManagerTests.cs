using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary><see cref="ModelHostManager"/> over fake models: registration from options, one memory budget for every kind, status.</summary>
public sealed class ModelHostManagerTests
{
    private const long GiB = 1L << 30;

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    [Fact]
    public async Task ChatEmbeddingAndRerankerShareOneBudgetWithLeastRecentlyUsedEviction()
    {
        var pool = new FakePool("gpu:0", 10 * GiB);
        var factory = new FakeLoaderFactory(pool);
        using var services = TestServices.Create(factory, options =>
        {
            options.ReserveBytes = GiB;
            options.Defaults.Lazy = true;
            options.Models.Add(new HostedModelOptions { Name = "chat", Path = "fake://5G" });
            options.Models.Add(new HostedModelOptions { Name = "embed", Path = "fake://2G", Kind = HostedModelKind.Embedding });
            options.Models.Add(new HostedModelOptions { Name = "rerank", Path = "fake://3G", Kind = HostedModelKind.Reranker });
        });
        var manager = services.GetRequiredService<IModelHostManager>();

        foreach (var name in new[] { "chat", "embed", "rerank" })
        {
            using var lease = await manager.Host.AcquireAsync(name, cancellationToken: Ct);
        }

        // 5 + 2 + 3 = 10 GiB does not fit 10 GiB minus the 1 GiB reserve: the least recently used one (chat) made room.
        var status = manager.GetStatus();
        Assert.Equal(["chat", "embed", "rerank"], factory.Loaded);
        Assert.Equal(ModelState.Unloaded, status.Models.Single(model => model.Name == "chat").State);
        Assert.Equal(2, status.LoadedModels);

        using (await manager.Host.AcquireAsync("embed", cancellationToken: Ct))
        {
            // embed is now the most recently used, so loading chat again evicts rerank.
        }

        using (await manager.Host.AcquireAsync("chat", cancellationToken: Ct))
        {
            status = manager.GetStatus();
        }

        Assert.Equal(ModelState.Unloaded, status.Models.Single(model => model.Name == "rerank").State);
        Assert.Equal([HostedModelKind.Chat, HostedModelKind.Embedding], status.Models.Where(model => model.State == ModelState.Loaded).Select(model => model.Kind));
    }

    [Fact]
    public async Task StatusReportsDevicesModelsAndTheirMemory()
    {
        var pool = new FakePool("gpu:0", 16 * GiB);
        using var services = TestServices.Create(new FakeLoaderFactory(pool), options =>
        {
            options.ReserveBytes = 2 * GiB;
            options.MaxLoadedModels = 4;
            options.Models.Add(new HostedModelOptions { Name = "chat", Path = "fake://6G", Pinned = true });
            options.Models.Add(new HostedModelOptions { Name = "embed", Path = "fake://1G", Kind = HostedModelKind.Embedding, Lazy = true });
        });
        var manager = services.GetRequiredService<IModelHostManager>();
        await manager.Host.LoadStartupModelsAsync(Ct);

        var status = manager.GetStatus();
        var device = Assert.Single(status.Devices);
        Assert.Equal("gpu:0", device.Id);
        Assert.Equal(16 * GiB, device.TotalBytes);
        Assert.Equal(10 * GiB, device.FreeBytes);
        Assert.Equal(8 * GiB, device.AvailableBytes);
        Assert.Equal(6 * GiB, device.ModelBytes);
        Assert.Equal(["chat"], device.Models);
        Assert.Equal(4, status.MaxLoadedModels);
        Assert.Equal(2 * GiB, status.ReserveBytes);
        var chat = status.Models[0];
        Assert.Equal(ModelState.Loaded, chat.State);
        Assert.True(chat.Pinned);
        Assert.Equal(["gpu:0"], chat.Devices);
        Assert.Equal(ModelState.Unloaded, status.Models[1].State);

        var again = HostStatus.FromJson(status.ToJson());
        Assert.Equal(status.Models.Select(model => (model.Name, model.State)), again.Models.Select(model => (model.Name, model.State)));
        Assert.Contains("\"availableBytes\"", status.ToJson(), StringComparison.Ordinal);

        // The loaded model's load statistics travel with the status; an unloaded model has none.
        Assert.Null(status.Models[1].LoadStatistics);
        var statistics = Assert.IsType<ModelLoadStatistics>(again.Models[0].LoadStatistics);
        Assert.Equal(TimeSpan.FromSeconds(3), statistics.TimeOf(LoadStage.Compiling));
        Assert.Equal(TimeSpan.Zero, statistics.TimeOf(LoadStage.Uploading));
        var gpu = Assert.Single(statistics.Devices);
        Assert.Equal(("Fake GPU", "fake"), (gpu.Device, gpu.Provider));
        Assert.Equal(new DeviceCodeStatistics(10, 4, 8, 6, 1, TimeSpan.FromMilliseconds(250)), gpu.Code);
        Assert.Equal(3, statistics.ModelArtifactEntries);
        Assert.Contains("\"Compiling\"", status.ToJson(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task ModelsCanBeAddedUnloadedAndRemovedAtRunTime()
    {
        var pool = new FakePool("gpu:0", 16 * GiB);
        using var services = TestServices.Create(new FakeLoaderFactory(pool), _ => { });
        var manager = services.GetRequiredService<IModelHostManager>();

        var settings = manager.Register(new HostedModelOptions { Name = "late", Path = "fake://1G", Kind = HostedModelKind.Reranker, ContextLength = 512 });
        Assert.Equal(512, settings.ContextLength);
        Assert.Same(settings, manager.Find("late"));
        Assert.Throws<InvalidOperationException>(() => manager.Register(new HostedModelOptions { Name = "late", Path = "fake://1G" }));

        await manager.LoadAsync("late", Ct);
        Assert.Equal(GiB, pool.GetMemoryInfo().UsedByUs);
        Assert.True(await manager.UnloadAsync("late", cancellationToken: Ct));
        Assert.Equal(0, pool.GetMemoryInfo().UsedByUs);
        Assert.True(await manager.UnregisterAsync("late", cancellationToken: Ct));
        Assert.Null(manager.Find("late"));
        Assert.False(manager.Host.Contains("late"));
    }

    [Fact]
    public void ModelsWithoutALoaderAreRejected()
    {
        using var services = TestServices.Create(new FakeLoaderFactory(new FakePool("gpu:0", GiB)), _ => { });
        var manager = services.GetRequiredService<IModelHostManager>();
        // A task model without a task kind registers: the built-in task factory detects the kind from the loaded graphs (#833).
        manager.Register(new HostedModelOptions { Name = "t", Path = "/m.slm", Kind = HostedModelKind.TaskModel });
        Assert.Throws<ArgumentException>(() => manager.Register(new HostedModelOptions { Name = "", Path = "/m.slm" }));
    }

    [Fact]
    public async Task OnDemandModelsComeFromTheResolver()
    {
        var pool = new FakePool("gpu:0", 16 * GiB);
        var resolver = new FakeResolver();
        var services = new ServiceCollection();
        services.AddSingleton(new ExecutionProviderCatalog([]));
        services.AddSingleton<IHostedModelResolver>(resolver);
        services.AddSharplightHosting(options => options.OnDemand = true);
        services.AddSingleton<Loaders.IHostedModelLoaderFactory>(new FakeLoaderFactory(pool));
        using var provider = services.BuildServiceProvider();
        var manager = provider.GetRequiredService<IModelHostManager>();

        Assert.True(manager.Host.Contains("listed"));
        Assert.False(manager.Host.Contains("store/other"));
        using (var lease = await manager.Host.AcquireAsync("store/other", cancellationToken: Ct))
        {
            Assert.Equal("store/other", lease.Name);
        }

        Assert.True(manager.Find("store/other")!.Lazy);
        await Assert.ThrowsAsync<ModelNotFoundException>(() => manager.Host.AcquireAsync("missing", cancellationToken: Ct));
    }

    [Fact]
    public async Task PlanFitCountsEvictableModels()
    {
        var pool = new FakePool("gpu:0", 10 * GiB);
        using var services = TestServices.Create(new FakeLoaderFactory(pool), options =>
        {
            options.ReserveBytes = GiB;
            options.Models.Add(new HostedModelOptions { Name = "a", Path = "fake://6G" });
        });
        var manager = services.GetRequiredService<IModelHostManager>();
        await manager.Host.LoadStartupModelsAsync(Ct);

        // 7 GiB do not fit the 3 GiB free beyond the reserve, but do once the idle model is evicted.
        var report = manager.PlanFit(new ModelFootprint(5 * GiB, GiB, GiB), new() { Device = "gpu:0" });
        Assert.Equal(Fit.FitVerdict.FitsAfterUnloading, report.Verdict);
        Assert.Equal(["a"], report.Unload);
        Assert.True(report.UnloadIsAutomatic);
        Assert.Equal(Fit.FitVerdict.Fits, manager.PlanFit(new ModelFootprint(GiB, GiB, GiB)).Verdict);
    }

    [Fact]
    public async Task WithoutAConfiguredReserve_EachPoolKeepsItsDevicesOwnReserve()
    {
        // #1333: a unified-memory Metal device asks for 512 MiB; 9.5 GiB + 512 MiB fit its 10 GiB, which the old flat 1 GiB refused.
        var pool = new FakePool("gpu:0", 10 * GiB, placementReserve: GiB / 2);
        using var services = TestServices.Create(new FakeLoaderFactory(pool), options =>
            options.Models.Add(new HostedModelOptions { Name = "big", Path = "fake://9728M", Lazy = true }));
        var manager = services.GetRequiredService<IModelHostManager>();
        using (await manager.Host.AcquireAsync("big", cancellationToken: Ct))
        {
            var status = manager.GetStatus();
            Assert.Null(status.ReserveBytes);
            var device = Assert.Single(status.Devices);
            Assert.Equal(GiB / 2, device.ReserveBytes);
            Assert.Equal(0, device.AvailableBytes);
        }

        var report = manager.PlanFit(new ModelFootprint(9 * GiB + GiB / 2, 0, 0), new() { Device = "gpu:0" });
        Assert.Equal(Fit.FitVerdict.FitsAfterUnloading, report.Verdict);
        Assert.Equal(GiB / 2, Assert.Single(report.Devices).ReserveBytes);
    }

    [Fact]
    public async Task AConfiguredReserve_OverridesTheDevicesOwn()
    {
        var pool = new FakePool("gpu:0", 10 * GiB, placementReserve: GiB / 2);
        using var services = TestServices.Create(new FakeLoaderFactory(pool), options =>
        {
            options.ReserveBytes = GiB;
            options.Models.Add(new HostedModelOptions { Name = "big", Path = "fake://9728M", Lazy = true });
        });
        var manager = services.GetRequiredService<IModelHostManager>();
        await Assert.ThrowsAsync<ModelDoesNotFitException>(() => manager.Host.AcquireAsync("big", cancellationToken: Ct));
        Assert.Equal(GiB, manager.GetStatus().ReserveBytes);
    }

    [Fact]
    public void ReserveFor_TakesTheConfiguredValue_ElseTheDevicesEstimate_ElseOneGiB()
    {
        var metal = new DeviceInfo { Provider = "metal", Index = 0, Name = "Apple GPU", Kind = DeviceKind.IntegratedGpu, TotalMemory = 16 * GiB, PlacementReserveBytes = GiB / 2 };
        var cuda = new DeviceInfo { Provider = "cuda", Index = 0, Name = "GPU", Kind = DeviceKind.DiscreteGpu, TotalMemory = 32 * GiB };
        var unset = new SharplightHostingOptions();
        Assert.Equal(GiB / 2, unset.ReserveFor(metal));
        Assert.Equal(GiB, unset.ReserveFor(cuda));
        Assert.Equal(GiB, unset.ReserveFor(null));
        var configured = new SharplightHostingOptions { ReserveBytes = 0 };
        Assert.Equal(0, configured.ReserveFor(metal));
        Assert.Equal(0, configured.ReserveFor(null));

        Assert.Equal(GiB / 2, new ModelHostOptions().ReserveFor(new FakePool("metal:0", 16 * GiB, GiB / 2)));
        Assert.Equal(GiB, new ModelHostOptions().ReserveFor(new FakePool("cuda:0", 32 * GiB)));
        Assert.Equal(2 * GiB, new ModelHostOptions { ReserveBytes = 2 * GiB }.ReserveFor(new FakePool("metal:0", 16 * GiB, GiB / 2)));
    }
}
