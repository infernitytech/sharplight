using Sharplight.Runtime;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// #2869: the CUDA device's memory figures with the integrated flag faked (no GB10 here): an integrated device reports the host's
/// MemAvailable within its budget as the planning figure, a discrete one exactly the driver's figures as before. No GPU needed.
/// </summary>
public sealed class CudaUnifiedMemoryTests
{
    private const long GiB = 1L << 30;
    private const long MiB = 1L << 20;

    [Fact]
    public void ADiscreteDeviceReportsTheDriversFiguresUnchanged()
    {
        // 96 GiB GPU, 40 GiB free, 10 GiB ours, 256 MiB of loaded kernels kept for reuse.
        var info = CudaDevice.Memory(40 * GiB, 96 * GiB, 10 * GiB, long.MaxValue, null, 256 * MiB, hostAvailable: null, unifiedEnabled: true);
        Assert.Equal(new DeviceMemoryInfo(96 * GiB, 56 * GiB + 40 * GiB + 256 * MiB, 56 * GiB, 10 * GiB, true), info);
        Assert.Equal(40 * GiB + 256 * MiB, info.PlanningAvailable);
        Assert.Null(info.StableAvailable);
        Assert.Null(info.HostAvailable);
    }

    [Fact]
    public void AnIntegratedDeviceCountsMemAvailable()
    {
        // GB10 after reading 78 GiB of model files: cuMemGetInfo free 43 GiB, MemAvailable 118 GiB.
        var info = CudaDevice.Memory(43 * GiB, 121 * GiB, 0, long.MaxValue, null, 0, hostAvailable: 118 * GiB, unifiedEnabled: true);
        Assert.Equal(43 * GiB, info.Available);
        Assert.Equal(118 * GiB, info.PlanningAvailable);
        Assert.Equal(118 * GiB, info.Capacity);

        // A loaded model's allocations are host pages MemAvailable already left out: nothing is taken off twice, the budget bounds it.
        var loaded = CudaDevice.Memory(20 * GiB, 121 * GiB, 50 * GiB, 64 * GiB, null, 128 * MiB, hostAvailable: 60 * GiB, unifiedEnabled: true);
        Assert.Equal(14 * GiB, loaded.StableAvailable);
        // A device memory cap too.
        var capped = CudaDevice.Memory(43 * GiB, 121 * GiB, 0, long.MaxValue, 80 * GiB, 0, hostAvailable: 118 * GiB, unifiedEnabled: true);
        Assert.Equal(80 * GiB, capped.PlanningAvailable);
    }

    [Fact]
    public void TheOptOutKeepsTheDriversFigureOnAnIntegratedDevice()
    {
        var info = CudaDevice.Memory(43 * GiB, 121 * GiB, 0, long.MaxValue, null, 0, hostAvailable: 118 * GiB, unifiedEnabled: false);
        Assert.Equal(43 * GiB, info.PlanningAvailable);
        Assert.Equal(118 * GiB, info.HostAvailable);
    }

    [Fact]
    public void QueryMemoryOfAnIntegratedDeviceCountsMemAvailableAlsoWithoutNvml()
    {
        // Discrete: NVML's figures, as before; none without NVML.
        var discrete = CudaProvider.Queried(96 * GiB, (97 * GiB, 40 * GiB), null, true);
        Assert.Equal(new DeviceMemoryInfo(96 * GiB, 96 * GiB, 56 * GiB, 0, true), discrete);
        Assert.Null(CudaProvider.Queried(96 * GiB, null, null, true));

        var integrated = Assert.NotNull(CudaProvider.Queried(121 * GiB, (121 * GiB, 43 * GiB), 118 * GiB, true));
        Assert.Equal(43 * GiB, integrated.Available);
        Assert.Equal(118 * GiB, integrated.PlanningAvailable);

        // GB10's NVML may report no memory: the host figure stands in, unless switched off.
        Assert.Equal(118 * GiB, Assert.NotNull(CudaProvider.Queried(121 * GiB, null, 118 * GiB, true)).PlanningAvailable);
        Assert.Null(CudaProvider.Queried(121 * GiB, null, 118 * GiB, false));
    }
}
