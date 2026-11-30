using Sharplight.Distributed.Worker;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Distributed.Tests;

/// <summary>
/// A worker with experts on disk builds its store like a load does: read depth, prediction layers (#499) and prefill on devices (#501) from
/// its options.
/// </summary>
public class WorkerExpertStoreTests
{
    [Fact]
    public void StoreTakesReadDepthAndPredictionLayers()
    {
        using var worker = Worker(o =>
        {
            o.ExpertReadDepth = 8;
            o.ExpertPredictionLayers = 2;
        });
        var store = Assert.IsType<Runtime.Experts.ExpertStore>(worker.DiskExperts);
        Assert.Equal(8, store.ReadDepth);
        Assert.Equal(2, store.PredictionLayers);
        Assert.True(store.PrefillsOnDevices);
        Assert.False(store.SplitsDecode);
    }

    [Fact]
    public void StoreDefaultsMatchTheLoadDefaults()
    {
        using var worker = Worker(_ => { });
        var store = Assert.IsType<Runtime.Experts.ExpertStore>(worker.DiskExperts);
        Assert.Null(store.ReadDepth);
        Assert.Equal(1, store.PredictionLayers);
    }

    [Fact]
    public void PrefillOnDevicesCanBeTurnedOff()
    {
        using var worker = Worker(o => o.ExpertPrefillOnDevices = false);
        var store = worker.DiskExperts!;
        Assert.False(store.PrefillsOnDevices);
        Assert.False(store.SplitsDecode);
        Assert.Equal(1, store.PredictionLayers);
    }

    [Fact]
    public void PredictionCanBeTurnedOff()
    {
        using var worker = Worker(o => o.ExpertPredictionLayers = 0);
        Assert.Equal(0, worker.DiskExperts!.PredictionLayers);
    }

    [Fact]
    public void OutOfRangeValuesAreRefused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Worker(o => o.ExpertReadDepth = 0).Dispose());
        Assert.Throws<ArgumentOutOfRangeException>(() => Worker(o => o.ExpertPredictionLayers = 3).Dispose());
        Assert.Throws<ArgumentOutOfRangeException>(() => Worker(o => o.ExpertPredictionLayers = -1).Dispose());
    }

    [Fact]
    public void NoStoreWithoutExpertsOnDisk()
    {
        using var worker = Worker(o => o.ExpertsOnDisk = false);
        Assert.Null(worker.DiskExperts);
    }

    private static SegmentWorker Worker(Action<SegmentWorkerOptions> configure)
    {
        var options = new SegmentWorkerOptions
        {
            Listen = "127.0.0.1:0",
            Name = "test-worker",
            Devices = [new DeviceSlot { Device = TestModels.Cpu() }],
            Fallback = new DeviceSlot { Device = TestModels.Cpu() },
            ExpertsOnDisk = true,
        };
        configure(options);
        var model = new ModelDefinition
        {
            Architecture = "test",
            Name = "test",
            Weights = new Dictionary<string, WeightInfo>(),
            Graphs = new Dictionary<string, ComputeGraph>(),
        };
        return new SegmentWorker(model, options);
    }
}
