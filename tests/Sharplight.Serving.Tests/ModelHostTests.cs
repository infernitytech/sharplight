using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

public class ModelHostTests
{
    private const long GiB = 1L << 30;

    private static ModelRegistration Reg(string name, FakeLoader l, bool eager = false, bool pinned = false, TimeSpan? idle = null)
        => new() { Name = name, Loader = l, Lazy = !eager, Pinned = pinned, IdleTimeout = idle };

    private static ModelHost Host(long reserve = 0, int max = 0, TimeProvider? time = null, TimeSpan? idle = null)
        => new(new ModelHostOptions { ReserveBytes = reserve, MaxLoadedModels = max, Time = time ?? TimeProvider.System, IdleTimeout = idle, IdleCheckInterval = TimeSpan.FromHours(1) });

    [Fact]
    public async Task Lazy_ModelLoadsOnFirstAcquire_AndOnlyOnce()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var l = new FakeLoader(pool, 2 * GiB);
        using var host = Host();
        host.Register(Reg("a", l));
        Assert.Equal(ModelState.Unloaded, host.Get("a")!.State);
        Assert.Equal(0, l.Prepares);

        // Many concurrent first requests cause exactly one load.
        var leases = await Task.WhenAll(Enumerable.Range(0, 12).Select(_ => Task.Run(() => host.AcquireAsync("a"))));
        Assert.Equal(1, l.Prepares);
        Assert.Equal(1, l.Loads);
        Assert.Equal(12, host.Get("a")!.ActiveLeases);
        Assert.Equal(ModelState.Loaded, host.Get("a")!.State);
        Assert.Equal(2 * GiB, pool.Ours);
        foreach (var x in leases)
        {
            x.Dispose();
        }

        Assert.Equal(0, host.Get("a")!.ActiveLeases);
        using (await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken))
        {
        }

        Assert.Equal(1, l.Loads);
    }

    [Fact]
    public async Task Eager_ModelsLoadAtStartup()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var a = new FakeLoader(pool, GiB);
        var b = new FakeLoader(pool, GiB);
        using var host = Host();
        host.Register(Reg("a", a, eager: true));
        host.Register(Reg("b", b));
        await host.LoadStartupModelsAsync(TestContext.Current.CancellationToken);
        Assert.Equal(ModelState.Loaded, host.Get("a")!.State);
        Assert.Equal(ModelState.Unloaded, host.Get("b")!.State);
    }

    [Fact]
    public async Task UnknownModel_AndWrongKind_Throw()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        using var host = Host();
        host.Register(Reg("emb", new FakeLoader(pool, GiB) { Kind = HostedModelKind.Embedding }));
        await Assert.ThrowsAsync<ModelNotFoundException>(() => host.AcquireAsync("nope", cancellationToken: TestContext.Current.CancellationToken));
        await Assert.ThrowsAsync<ModelKindMismatchException>(() => host.AcquireAsync("emb", HostedModelKind.Chat, TestContext.Current.CancellationToken));
        Assert.Equal("emb", host.DefaultName(HostedModelKind.Embedding));
        Assert.Null(host.DefaultName(HostedModelKind.Chat));
        using var lease = await host.AcquireAsync("emb", HostedModelKind.Embedding, TestContext.Current.CancellationToken);   // non-chat kinds register and load the same way
        Assert.Equal(HostedModelKind.Embedding, lease.Model.Kind);
    }

    [Fact]
    public async Task OverBudget_IsRefused_WithClearError_AndNothingIsLoaded()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var big = new FakeLoader(pool, 9 * GiB);
        using var host = Host(reserve: 2 * GiB);   // 10 - 2 reserve = 8 usable < 9
        host.Register(Reg("big", big));
        var ex = await Assert.ThrowsAsync<ModelDoesNotFitException>(() => host.AcquireAsync("big", cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal("insufficient_memory", ex.Code);
        Assert.Contains("9216 MiB", ex.Message);
        Assert.Contains("8192 MiB", ex.Message);
        Assert.Contains("2048 MiB in reserve", ex.Message);
        Assert.Equal(0, big.Loads);
        var info = host.Get("big")!;
        Assert.Equal(ModelState.Failed, info.State);
        Assert.NotNull(info.Error);
        Assert.Equal(0, pool.Ours);
    }

    [Fact]
    public async Task ExternalUsage_ReducesWhatFits()
    {
        var pool = new FakePool("gpu", 10 * GiB) { External = 7 * GiB };   // another application holds 7 GiB
        using var host = Host(reserve: 0);
        host.Register(Reg("m", new FakeLoader(pool, 4 * GiB)));
        await Assert.ThrowsAsync<ModelDoesNotFitException>(() => host.AcquireAsync("m", cancellationToken: TestContext.Current.CancellationToken));
        pool.External = 2 * GiB;   // it frees memory; the retry succeeds
        using var lease = await host.AcquireAsync("m", cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(ModelState.Loaded, host.Get("m")!.State);
    }

    [Fact]
    public async Task OverBudget_Offloads_WhenLoaderCan()
    {
        var pool = new FakePool("gpu", 10 * GiB) { External = 8 * GiB };
        var l = new FakeLoader(pool, 6 * GiB, offload: true);
        using var host = Host(reserve: 0);
        host.Register(Reg("m", l));
        using var lease = await host.AcquireAsync("m", cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(2 * GiB, l.LastLimit);          // got only what is free
        Assert.Equal(2 * GiB, lease.Model.ResidentBytes);
    }

    [Fact]
    public async Task OverBudget_ShrinksDefaultCaches_InsteadOfRefusing()
    {
        var pool = new FakePool("gpu", 10 * GiB) { External = 5 * GiB };
        var l = new FakeLoader(pool, 8 * GiB) { ShrinkableTo = 4 * GiB };
        using var host = Host(reserve: 0);
        host.Register(Reg("m", l));
        using var lease = await host.AcquireAsync("m", cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(5 * GiB, l.LastLimit);          // loaded into what is free, no offload needed
        Assert.Equal(5 * GiB, lease.Model.ResidentBytes);
    }

    [Fact]
    public async Task OverBudget_Refuses_WhenEvenShrunkCachesDoNotFit()
    {
        var pool = new FakePool("gpu", 10 * GiB) { External = 7 * GiB };
        using var host = Host(reserve: 0);
        host.Register(Reg("m", new FakeLoader(pool, 8 * GiB) { ShrinkableTo = 4 * GiB }));
        await Assert.ThrowsAsync<ModelDoesNotFitException>(() => host.AcquireAsync("m", cancellationToken: TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task PlacementReserve_RefusesAModelThatFitsOnlyWithoutIt()
    {
        // #2414: the host keeps nothing in reserve, but the load's compilations keep 1 GiB free; 8.5 of 9 GiB free would fail in placement.
        var pool = new FakePool("gpu", 10 * GiB) { External = GiB };
        var l = new FakeLoader(pool, 8 * GiB + (GiB / 2)) { PlacementReserve = GiB };
        using var host = Host(reserve: 0);
        host.Register(Reg("m", l));
        var ex = await Assert.ThrowsAsync<ModelDoesNotFitException>(() => host.AcquireAsync("m", cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal("insufficient_memory", ex.Code);
        Assert.Contains("8704 MiB", ex.Message);
        Assert.Contains("8192 MiB are free after keeping 1024 MiB in reserve", ex.Message);
        Assert.Equal(8 * GiB, ex.Available);
        Assert.Equal(0, l.Loads);

        pool.External = GiB / 2;   // 9.5 GiB free: 8.5 GiB with the placement reserve kept
        using var lease = await host.AcquireAsync("m", cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(1, l.Loads);
        Assert.Null(l.LastLimit);
    }

    [Fact]
    public async Task PlacementReserve_EvictsAnIdleModelToKeepIt()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var a = new FakeLoader(pool, GiB);
        var b = new FakeLoader(pool, 8 * GiB + (GiB / 2)) { PlacementReserve = GiB };
        using var host = Host(reserve: 0);
        host.Register(Reg("a", a));
        host.Register(Reg("b", b));
        using (await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken))
        {
        }

        // 9 GiB free fits b's estimate but not with its placement reserve: the idle model makes room.
        using var lease = await host.AcquireAsync("b", cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(ModelState.Unloaded, host.Get("a")!.State);
        Assert.Equal(ModelState.Loaded, host.Get("b")!.State);
        Assert.Null(b.LastLimit);
    }

    [Fact]
    public async Task PlacementReserve_BelowTheHostReserve_ChangesNothing()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var l = new FakeLoader(pool, 8 * GiB) { PlacementReserve = GiB };
        using var host = Host(reserve: 2 * GiB);
        host.Register(Reg("m", l));
        using var lease = await host.AcquireAsync("m", cancellationToken: TestContext.Current.CancellationToken);
        Assert.Null(l.LastLimit);
    }

    [Fact]
    public async Task PlacementReserve_ShrinkableModel_LoadsWithTheFreeMemoryAsItsLimit()
    {
        // A limited load sizes its caches to the limit and keeps no placement reserve of its own, so the host's figure stays the limit.
        var pool = new FakePool("gpu", 10 * GiB) { External = GiB };
        var l = new FakeLoader(pool, 8 * GiB + (GiB / 2)) { ShrinkableTo = 4 * GiB, PlacementReserve = GiB };
        using var host = Host(reserve: 0);
        host.Register(Reg("m", l));
        using var lease = await host.AcquireAsync("m", cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(9 * GiB, l.LastLimit);
    }

    [Fact]
    public async Task Eviction_UnloadsLeastRecentlyUsedIdleModel()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var t = new ManualTime();
        using var host = Host(time: t);
        var ls = new[] { "a", "b", "c" }.ToDictionary(n => n, _ => new FakeLoader(pool, 4 * GiB));
        foreach (var (n, l) in ls)
        {
            host.Register(Reg(n, l));
        }

        (await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken)).Dispose();
        t.Advance(TimeSpan.FromSeconds(1));
        (await host.AcquireAsync("b", cancellationToken: TestContext.Current.CancellationToken)).Dispose();
        t.Advance(TimeSpan.FromSeconds(1));
        (await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken)).Dispose();   // a is now more recent than b
        t.Advance(TimeSpan.FromSeconds(1));
        Assert.Equal(8 * GiB, pool.Ours);

        (await host.AcquireAsync("c", cancellationToken: TestContext.Current.CancellationToken)).Dispose();   // needs 4 GiB, 2 free -> evicts b (LRU)
        Assert.Equal(ModelState.Unloaded, host.Get("b")!.State);
        Assert.Equal(ModelState.Loaded, host.Get("a")!.State);
        Assert.Equal(ModelState.Loaded, host.Get("c")!.State);
        Assert.True(ls["b"].Instances[0].Disposed);
        Assert.Equal(8 * GiB, pool.Ours);

        (await host.AcquireAsync("b", cancellationToken: TestContext.Current.CancellationToken)).Dispose();   // comes back on demand, evicting the now-LRU a
        Assert.Equal(2, ls["b"].Loads);
        Assert.Equal(ModelState.Unloaded, host.Get("a")!.State);
    }

    [Fact]
    public async Task Eviction_SkipsModelsInUse_AndPinned_ThenRefuses()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        using var host = Host();
        host.Register(Reg("a", new FakeLoader(pool, 4 * GiB)));
        host.Register(Reg("b", new FakeLoader(pool, 4 * GiB), pinned: true));
        host.Register(Reg("c", new FakeLoader(pool, 4 * GiB)));
        var la = await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken);       // in use
        (await host.AcquireAsync("b", cancellationToken: TestContext.Current.CancellationToken)).Dispose();    // pinned
        var ex = await Assert.ThrowsAsync<ModelDoesNotFitException>(() => host.AcquireAsync("c", cancellationToken: TestContext.Current.CancellationToken));
        Assert.Contains("a 4096 MiB [in use]", ex.Message);
        Assert.Equal(ModelState.Loaded, host.Get("a")!.State);
        Assert.Equal(ModelState.Loaded, host.Get("b")!.State);
        la.Dispose();
        (await host.AcquireAsync("c", cancellationToken: TestContext.Current.CancellationToken)).Dispose();    // a is idle now and gets evicted
        Assert.Equal(ModelState.Unloaded, host.Get("a")!.State);
        Assert.Equal(ModelState.Loaded, host.Get("b")!.State);
    }

    [Fact]
    public async Task MaxLoadedModels_EvictsEvenWhenMemoryIsPlentiful()
    {
        var pool = new FakePool("gpu", 100 * GiB);
        var t = new ManualTime();
        using var host = Host(max: 2, time: t);
        foreach (var n in new[] { "a", "b", "c" })
        {
            host.Register(Reg(n, new FakeLoader(pool, GiB)));
        }

        foreach (var n in new[] { "a", "b", "c" })
        {
            (await host.AcquireAsync(n, cancellationToken: TestContext.Current.CancellationToken)).Dispose();
            t.Advance(TimeSpan.FromSeconds(1));
        }
        Assert.Equal(ModelState.Unloaded, host.Get("a")!.State);
        Assert.Equal(2, host.List().Count(m => m.State == ModelState.Loaded));

        using var l1 = await host.AcquireAsync("b", cancellationToken: TestContext.Current.CancellationToken);
        using var l2 = await host.AcquireAsync("c", cancellationToken: TestContext.Current.CancellationToken);
        var ex = await Assert.ThrowsAsync<ModelBusyException>(() => host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal("model_busy", ex.Code);
    }

    [Fact]
    public async Task IdleModels_AreUnloaded_AfterTheTimeout()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var t = new ManualTime();
        using var host = Host(time: t, idle: TimeSpan.FromMinutes(5));
        host.Register(Reg("a", new FakeLoader(pool, GiB)));
        host.Register(Reg("b", new FakeLoader(pool, GiB)));
        host.Register(Reg("keep", new FakeLoader(pool, GiB), pinned: true));
        host.Register(Reg("short", new FakeLoader(pool, GiB), idle: TimeSpan.FromSeconds(10)));
        var busy = await host.AcquireAsync("b", cancellationToken: TestContext.Current.CancellationToken);
        foreach (var n in new[] { "a", "keep", "short" })
        {
            (await host.AcquireAsync(n, cancellationToken: TestContext.Current.CancellationToken)).Dispose();
        }

        t.Advance(TimeSpan.FromSeconds(30));
        Assert.Equal(1, host.SweepIdle());
        Assert.Equal(ModelState.Unloaded, host.Get("short")!.State);
        t.Advance(TimeSpan.FromMinutes(10));
        Assert.Equal(1, host.SweepIdle());   // a: idle 10 min; b is leased, keep is pinned
        Assert.Equal(ModelState.Unloaded, host.Get("a")!.State);
        Assert.Equal(ModelState.Loaded, host.Get("b")!.State);
        Assert.Equal(ModelState.Loaded, host.Get("keep")!.State);
        busy.Dispose();
        t.Advance(TimeSpan.FromMinutes(6));
        Assert.Equal(1, host.SweepIdle());
        Assert.Equal(GiB, pool.Ours);   // only the pinned model remains
    }

    [Fact]
    public async Task Unload_FreesMemory_WaitsForRunningRequests_AndCanBeForced()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var l = new FakeLoader(pool, 3 * GiB);
        using var host = Host();
        host.Register(Reg("a", l));
        var lease = await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(3 * GiB, pool.Ours);

        var ex = await Assert.ThrowsAsync<ModelBusyException>(() => host.UnloadAsync("a", TimeSpan.FromMilliseconds(50), cancellationToken: TestContext.Current.CancellationToken));
        Assert.Contains("1 request", ex.Message);
        Assert.Equal(ModelState.Loaded, host.Get("a")!.State);   // stays loaded and usable
        using (await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken))
        {
        }

        var unload = host.UnloadAsync("a", TimeSpan.FromSeconds(5), cancellationToken: TestContext.Current.CancellationToken);
        await Task.Delay(30, TestContext.Current.CancellationToken);
        Assert.False(unload.IsCompleted);
        lease.Dispose();                                          // the last request ends -> the unload completes
        Assert.True(await unload);
        Assert.Equal(0, pool.Ours);
        Assert.Equal(ModelState.Unloaded, host.Get("a")!.State);
        Assert.False(await host.UnloadAsync("a", cancellationToken: TestContext.Current.CancellationToken));

        var again = await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken);                 // loads again on demand
        Assert.Equal(2, l.Loads);
        Assert.True(await host.UnloadAsync("a", TimeSpan.FromMilliseconds(20), force: true, cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal(0, pool.Ours);
        again.Dispose();
    }

    /// <summary>
    /// The process stops (the host is disposed) while a model is still unloading, as a server stopped seconds after deactivating a large
    /// offloaded model: the host must wait for that unload instead of disposing the same model again on another thread (which freed the
    /// offloaded CPU layers' native memory twice: <c>free(): invalid pointer</c>).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Dispose_WhileAModelIsUnloading_WaitsForIt_AndDisposesItOnce(bool idleSweep)
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var l = new FakeLoader(pool, 2 * GiB);
        var host = Host(time: new ManualTime());
        host.Register(Reg("a", l, idle: idleSweep ? TimeSpan.Zero : null));
        (await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken)).Dispose();
        var model = l.Instances[0];
        using var release = new ManualResetEventSlim();
        model.DisposeGate = release;
        var unload = idleSweep ? Task.Run(() => host.SweepIdle() == 1) : host.UnloadAsync("a", cancellationToken: TestContext.Current.CancellationToken);
        Assert.True(model.DisposeStarted.Wait(TimeSpan.FromSeconds(10), cancellationToken: TestContext.Current.CancellationToken));

        var dispose = Task.Run(host.Dispose, TestContext.Current.CancellationToken);
        await Task.WhenAny(dispose, Task.Delay(TimeSpan.FromMilliseconds(300), TestContext.Current.CancellationToken));
        Assert.False(dispose.IsCompleted, "The host returned while the model was still freeing its memory.");
        release.Set();
        Assert.True(await unload.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken));
        await dispose.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
        Assert.Equal(1, model.DisposeCalls);
        Assert.Equal(0, pool.Ours);
        Assert.Equal(ModelState.Unloaded, host.Get("a")!.State);
    }

    /// <summary>An unload that is still waiting for running requests when the host is disposed returns false; the host unloads the model once.</summary>
    [Fact]
    public async Task Dispose_WhileAnUnloadDrains_UnloadsOnce()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var l = new FakeLoader(pool, 2 * GiB);
        var host = Host();
        host.Register(Reg("a", l));
        var lease = await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken);
        var unload = host.UnloadAsync("a", TimeSpan.FromSeconds(10), cancellationToken: TestContext.Current.CancellationToken);
        await Task.Delay(30, TestContext.Current.CancellationToken);
        Assert.False(unload.IsCompleted);
        host.Dispose();
        lease.Dispose();
        Assert.False(await unload.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken));
        Assert.Equal(1, l.Instances[0].DisposeCalls);
        Assert.Equal(0, pool.Ours);
    }

    [Fact]
    public async Task FailedLoad_CanBeRetried()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var l = new FakeLoader(pool, GiB) { MakeDecoder = () => throw new InvalidOperationException("boom") };
        using var host = Host();
        host.Register(Reg("a", l));
        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal("boom", ex.Message);
        Assert.Equal(ModelState.Failed, host.Get("a")!.State);
        l.MakeDecoder = null;
        using var lease = await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(ModelState.Loaded, host.Get("a")!.State);
    }

    [Fact]
    public async Task CancelLoad_StopsTheLoad_WaitersGetLoadCanceled_AndALaterRequestLoadsAgain()
    {
        var ct = TestContext.Current.CancellationToken;
        var pool = new FakePool("gpu", 10 * GiB);
        using var gate = new ManualResetEventSlim();
        var l = new FakeLoader(pool, GiB) { LoadGate = gate };
        using var host = Host();
        host.Register(Reg("a", l));
        Assert.False(host.CancelLoad("a"));   // nothing loading
        var first = host.AcquireAsync("a", cancellationToken: ct);
        var second = host.AcquireAsync("a", cancellationToken: ct);
        Assert.True(l.LoadStarted.Wait(TimeSpan.FromSeconds(10), ct));
        Assert.Equal(ModelState.Loading, host.Get("a")!.State);

        Assert.True(host.CancelLoad("a"));
        var e1 = await Assert.ThrowsAsync<ModelLoadCanceledException>(() => first);
        await Assert.ThrowsAsync<ModelLoadCanceledException>(() => second);
        Assert.Equal("model_load_canceled", e1.Code);
        Assert.Equal(1, l.CanceledLoads);
        var info = host.Get("a")!;
        Assert.Equal(ModelState.Unloaded, info.State);
        Assert.Null(info.Error);
        Assert.Equal(0, pool.Ours);

        gate.Set();
        using var lease = await host.AcquireAsync("a", cancellationToken: ct);
        Assert.Equal(ModelState.Loaded, host.Get("a")!.State);
        Assert.Equal(2, l.Loads);
        Assert.False(host.CancelLoad("a"));   // loaded: nothing to cancel
    }

    [Fact]
    public async Task CancelLoad_RightAfterTheLoadFinished_DiscardsTheInstanceInsteadOfPublishingACancelledModel()
    {
        // #647: the cancel sees Loading, the load finishes before it lands. The host must not publish an instance whose token is cancelled.
        var ct = TestContext.Current.CancellationToken;
        var pool = new FakePool("gpu", 10 * GiB);
        using var host = Host();
        var l = new FakeLoader(pool, GiB);
        bool? canceled = null;
        l.AfterLoad = () =>
        {
            canceled ??= host.CancelLoad("a");
        };
        host.Register(Reg("a", l));

        await Assert.ThrowsAsync<ModelLoadCanceledException>(() => host.AcquireAsync("a", cancellationToken: ct));
        Assert.True(canceled);
        var instance = Assert.Single(l.Instances);
        Assert.True(instance.Disposed);
        Assert.Equal(ModelState.Unloaded, host.Get("a")!.State);
        Assert.Equal(0, pool.Ours);

        using var lease = await host.AcquireAsync("a", cancellationToken: ct);   // the next request loads it again
        Assert.Equal(ModelState.Loaded, host.Get("a")!.State);
        Assert.False(l.Instances[1].Disposed);
    }

    [Fact]
    public async Task LoadAsync_TokenOfTheOnlyWaiter_CancelsTheLoad()
    {
        var ct = TestContext.Current.CancellationToken;
        var pool = new FakePool("gpu", 10 * GiB);
        using var gate = new ManualResetEventSlim();
        var l = new FakeLoader(pool, GiB) { LoadGate = gate };
        using var host = Host();
        host.Register(Reg("a", l));
        using var caller = new CancellationTokenSource();
        var load = host.LoadAsync("a", caller.Token);
        Assert.True(l.LoadStarted.Wait(TimeSpan.FromSeconds(10), ct));

        caller.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => load);
        // The gate never opens: the load ends only because the caller's token cancelled it.
        await WaitForStateAsync(host, "a", ModelState.Unloaded, ct);
        Assert.Equal(1, l.CanceledLoads);
        Assert.Equal(0, pool.Ours);
    }

    [Fact]
    public async Task LoadAsync_Token_KeepsALoadOthersStillWaitFor()
    {
        var ct = TestContext.Current.CancellationToken;
        var pool = new FakePool("gpu", 10 * GiB);
        using var gate = new ManualResetEventSlim();
        var l = new FakeLoader(pool, GiB) { LoadGate = gate };
        using var host = Host();
        host.Register(Reg("a", l));
        var request = host.AcquireAsync("a", cancellationToken: ct);
        Assert.True(l.LoadStarted.Wait(TimeSpan.FromSeconds(10), ct));
        using var caller = new CancellationTokenSource();
        var load = host.LoadAsync("a", caller.Token);

        caller.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => load);
        Assert.Equal(ModelState.Loading, host.Get("a")!.State);

        gate.Set();
        using var lease = await request;
        Assert.Equal(ModelState.Loaded, host.Get("a")!.State);
        Assert.Equal(0, l.CanceledLoads);
    }

    [Fact]
    public async Task Acquire_Token_OnlyEndsTheWait()
    {
        // A request that gives up does not throw the load away: the next request would need it again.
        var ct = TestContext.Current.CancellationToken;
        var pool = new FakePool("gpu", 10 * GiB);
        using var gate = new ManualResetEventSlim();
        var l = new FakeLoader(pool, GiB) { LoadGate = gate };
        using var host = Host();
        host.Register(Reg("a", l));
        using var client = new CancellationTokenSource();
        var request = host.AcquireAsync("a", cancellationToken: client.Token);
        Assert.True(l.LoadStarted.Wait(TimeSpan.FromSeconds(10), ct));

        client.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => request);
        Assert.Equal(ModelState.Loading, host.Get("a")!.State);
        gate.Set();
        await WaitForStateAsync(host, "a", ModelState.Loaded, ct);
        Assert.Equal(0, l.CanceledLoads);
    }

    private static async Task WaitForStateAsync(ModelHost host, string name, ModelState state, CancellationToken ct)
    {
        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(10);
        while (host.Get(name)!.State != state)
        {
            Assert.True(DateTime.UtcNow < deadline, $"'{name}' stayed {host.Get(name)!.State}, expected {state}.");
            await Task.Delay(10, ct);
        }
    }

    [Fact]
    public async Task Unload_WhileLoading_CancelsTheLoad()
    {
        var ct = TestContext.Current.CancellationToken;
        var pool = new FakePool("gpu", 10 * GiB);
        using var gate = new ManualResetEventSlim();
        var l = new FakeLoader(pool, GiB) { LoadGate = gate };
        using var host = Host();
        host.Register(Reg("a", l));
        var acquire = host.AcquireAsync("a", cancellationToken: ct);
        Assert.True(l.LoadStarted.Wait(TimeSpan.FromSeconds(10), ct));

        // The gate never opens: the unload returns only because it cancelled the load.
        Assert.False(await host.UnloadAsync("a", cancellationToken: ct).WaitAsync(TimeSpan.FromSeconds(10), ct));
        await Assert.ThrowsAsync<ModelLoadCanceledException>(() => acquire);
        Assert.Equal(ModelState.Unloaded, host.Get("a")!.State);
        Assert.Equal(1, l.CanceledLoads);
        Assert.Empty(l.Instances);
    }

    [Fact]
    public async Task Unload_WhileAPinnedModelLoads_WaitsForTheLoad_UnlessForced()
    {
        var ct = TestContext.Current.CancellationToken;
        var pool = new FakePool("gpu", 10 * GiB);
        using var gate = new ManualResetEventSlim();
        var l = new FakeLoader(pool, GiB) { LoadGate = gate };
        using var host = Host();
        host.Register(Reg("a", l, pinned: true));
        var acquire = host.AcquireAsync("a", cancellationToken: ct);
        Assert.True(l.LoadStarted.Wait(TimeSpan.FromSeconds(10), ct));
        var unload = host.UnloadAsync("a", cancellationToken: ct);
        await Task.Delay(100, ct);
        Assert.False(unload.IsCompleted);
        Assert.Equal(0, l.CanceledLoads);
        gate.Set();
        (await acquire).Dispose();
        await Assert.ThrowsAsync<ModelBusyException>(() => unload);   // pinned

        Assert.True(await host.UnloadAsync("a", force: true, cancellationToken: ct));
        gate.Reset();
        l.LoadStarted.Reset();
        acquire = host.AcquireAsync("a", cancellationToken: ct);
        Assert.True(l.LoadStarted.Wait(TimeSpan.FromSeconds(10), ct));
        Assert.False(await host.UnloadAsync("a", force: true, cancellationToken: ct).WaitAsync(TimeSpan.FromSeconds(10), ct));
        await Assert.ThrowsAsync<ModelLoadCanceledException>(() => acquire);
        Assert.Equal(1, l.CanceledLoads);
    }

    [Fact]
    public async Task Dispose_CancelsALoadInProgress_AndOneWaitingForIt()
    {
        var ct = TestContext.Current.CancellationToken;
        var pool = new FakePool("gpu", 10 * GiB);
        using var gate = new ManualResetEventSlim();
        var a = new FakeLoader(pool, GiB) { LoadGate = gate };
        var b = new FakeLoader(pool, GiB);
        var host = Host();
        host.Register(Reg("a", a));
        host.Register(Reg("b", b));
        var loadingA = host.AcquireAsync("a", cancellationToken: ct);
        Assert.True(a.LoadStarted.Wait(TimeSpan.FromSeconds(10), ct));
        var queuedB = host.AcquireAsync("b", cancellationToken: ct);   // waits for a's load (one load at a time)
        await Task.Delay(50, ct);

        await Task.Run(host.Dispose, ct).WaitAsync(TimeSpan.FromSeconds(10), ct);
        await Assert.ThrowsAsync<ModelLoadCanceledException>(() => loadingA);
        await Assert.ThrowsAsync<ModelLoadCanceledException>(() => queuedB);
        Assert.Equal(0, b.Loads);
        Assert.Equal(0, pool.Ours);
    }

    [Fact]
    public async Task ConcurrentRequests_ToTwoModels_RunInParallel_AndStayIsolated()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var step = TimeSpan.FromMilliseconds(15);
        var a = new FakeLoader(pool, GiB) { Reply = "alpha alpha alpha alpha", MakeDecoder = () => new FakeBatchDecoder(2) { StepDelay = step } };
        var b = new FakeLoader(pool, GiB) { Reply = "bravo bravo bravo bravo", MakeDecoder = () => new FakeBatchDecoder(2) { StepDelay = step } };
        using var host = Host();
        host.Register(Reg("a", a));
        host.Register(Reg("b", b));

        async Task<string> Ask(string model)
        {
            using var lease = await host.AcquireAsync(model);
            var svc = ((FakeLoaded)lease.Model).Service;
            var res = await svc.Submit(new ChatRequest { Messages = [new ChatTurn("user", "hi")], Sampling = SamplingOptions.Greedy, MaxTokens = 60 }).CompleteAsync();
            return res.Choices[0].Text;
        }
        await Ask("a"); await Ask("b");   // load both (and warm up)

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var solo = await Ask("a");
        var soloMs = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        var both = await Task.WhenAll(Enumerable.Range(0, 8).Select(i => Task.Run(() => Ask(i % 2 == 0 ? "a" : "b"))));
        var bothMs = sw.Elapsed.TotalMilliseconds;

        Assert.Equal("alpha alpha alpha alpha", solo);
        for (int i = 0; i < both.Length; i++)
        {
            Assert.Equal(i % 2 == 0 ? "alpha alpha alpha alpha" : "bravo bravo bravo bravo", both[i]);
        }
        // 8 requests over two sequential engines (one request at a time each) = ~4x a single request when the models run side by side;
        // run serially on one thread they would take ~8x.
        Assert.True(bothMs < soloMs * 6.5, $"models did not run concurrently: single {soloMs:F0} ms, 8 mixed {bothMs:F0} ms");
        Assert.True(a.Instances[0].Decoder.Steps.Count > 0 && b.Instances[0].Decoder.Steps.Count > 0);
    }

    [Fact]
    public async Task Dispose_UnloadsEverything()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var host = Host();
        host.Register(Reg("a", new FakeLoader(pool, GiB)));
        host.Register(Reg("b", new FakeLoader(pool, GiB)));
        (await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken)).Dispose();
        (await host.AcquireAsync("b", cancellationToken: TestContext.Current.CancellationToken)).Dispose();
        Assert.Equal(2 * GiB, pool.Ours);
        host.Dispose();
        Assert.Equal(0, pool.Ours);
    }

    [Fact]
    public async Task Resolve_RegistersUnknownNamesOnDemand()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var loader = new FakeLoader(pool, GiB);
        var asked = new List<string>();
        using var host = new ModelHost(new ModelHostOptions
        {
            ReserveBytes = 0,
            Resolve = name =>
            {
                lock (asked)
                {
                    asked.Add(name);
                }

                return name == "stored" ? Reg(name, loader) : null;
            },
        });

        Assert.False(host.Contains("stored"));
        using (var lease = await host.AcquireAsync("stored", cancellationToken: TestContext.Current.CancellationToken))
        {
            Assert.Equal("stored", lease.Name);
        }

        Assert.True(host.Contains("stored"));
        Assert.Equal(ModelState.Loaded, host.Get("stored")!.State);
        await Assert.ThrowsAsync<ModelNotFoundException>(() => host.AcquireAsync("missing", cancellationToken: TestContext.Current.CancellationToken));
        using (await host.AcquireAsync("stored", cancellationToken: TestContext.Current.CancellationToken))
        {
        }

        Assert.Equal(["stored", "missing"], asked);   // a registered name is not resolved again
        Assert.Equal(1, loader.Loads);
    }

    [Fact]
    public async Task Unregister_UnloadsAndForgetsTheModel()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var loader = new FakeLoader(pool, 2 * GiB);
        using var host = Host();
        host.Register(Reg("a", loader, pinned: true));
        await host.LoadAsync("a", TestContext.Current.CancellationToken);
        Assert.Equal(2 * GiB, pool.Ours);

        Assert.True(await host.UnregisterAsync("a", cancellationToken: TestContext.Current.CancellationToken));
        Assert.False(host.Contains("a"));
        Assert.Equal(0, pool.Ours);
        Assert.Empty(host.List());
        Assert.False(await host.UnregisterAsync("a", cancellationToken: TestContext.Current.CancellationToken));
        host.Register(Reg("a", loader));   // the name is free again
    }

    [Fact]
    public async Task ModelsChanged_IsRaisedForRegistrationAndStateChanges()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        using var host = Host();
        int raised = 0;
        var signal = new SemaphoreSlim(0);   // not disposed: events may still arrive while the host is disposed
        host.ModelsChanged += (_, _) =>
        {
            Interlocked.Increment(ref raised);
            signal.Release();
        };

        host.Register(Reg("a", new FakeLoader(pool, GiB)));
        Assert.True(await signal.WaitAsync(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken));
        int afterRegister = Volatile.Read(ref raised);
        await host.LoadAsync("a", TestContext.Current.CancellationToken);
        Assert.True(await signal.WaitAsync(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken));
        Assert.True(Volatile.Read(ref raised) > afterRegister);
    }
}
