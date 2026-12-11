using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// #2869: an integrated GPU whose driver counts the page cache as used (DGX Spark GB10: cuMemGetInfo's free memory follows MemFree)
/// admits a load against the host's MemAvailable; a discrete GPU with the same driver figure, and the opt-out, refuse it, the opt-out
/// naming the page cache.
/// </summary>
public sealed class UnifiedMemoryHostingTests
{
    private const long GiB = 1L << 30;

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    /// <summary>The customer's state, scaled: 124 GiB device, 43 GiB "free" after 78 GiB of model files were read, 118 GiB MemAvailable.</summary>
    private static FakePool Pool(long? hostAvailable, bool enabled = true)
        => new("cuda:0", 124 * GiB) { DriverFree = 43 * GiB, HostAvailable = hostAvailable, UnifiedEnabled = enabled };

    private static ServiceProvider Services(FakePool pool) => TestServices.Create(new FakeLoaderFactory(pool), options =>
    {
        options.ReserveBytes = GiB;
        options.Models.Add(new HostedModelOptions { Name = "coder", Path = "fake://48G", Lazy = true });
    });

    [Fact]
    public async Task AnIntegratedDeviceAdmitsTheLoadAgainstMemAvailable()
    {
        var pool = Pool(hostAvailable: 118 * GiB);
        using var services = Services(pool);
        var manager = services.GetRequiredService<IModelHostManager>();
        var info = pool.GetMemoryInfo();
        Assert.Equal(43 * GiB, info.Available);
        Assert.Equal(118 * GiB, info.StableAvailable);
        using (await manager.Host.AcquireAsync("coder", cancellationToken: Ct))
        {
            Assert.Equal(48 * GiB, pool.GetMemoryInfo().UsedByUs);
        }
    }

    [Fact]
    public async Task ADiscreteDeviceWithTheSameDriverFigureStillRefusesWithoutAPageCacheNote()
    {
        using var services = Services(Pool(hostAvailable: null));
        var manager = services.GetRequiredService<IModelHostManager>();
        var error = await Assert.ThrowsAsync<ModelDoesNotFitException>(() => manager.Host.AcquireAsync("coder", cancellationToken: Ct));
        Assert.DoesNotContain("MemAvailable", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task TheOptOutRefusesAndNamesBothFiguresAndThePageCache()
    {
        using var services = Services(Pool(hostAvailable: 118 * GiB, enabled: false));
        var manager = services.GetRequiredService<IModelHostManager>();
        var error = await Assert.ThrowsAsync<ModelDoesNotFitException>(() => manager.Host.AcquireAsync("coder", cancellationToken: Ct));
        Assert.Contains("the driver reports 44032 MiB free", error.Message, StringComparison.Ordinal);
        Assert.Contains("MemAvailable is 120832 MiB", error.Message, StringComparison.Ordinal);
        Assert.Contains("page cache", error.Message, StringComparison.Ordinal);
        Assert.Contains(UnifiedMemory.Toggle + "=0", error.Message, StringComparison.Ordinal);
    }
}
