using Microsoft.Extensions.Options;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>A lost device is retired (#668): the next open creates a new device, and a loss reported late never retires the reopened one.</summary>
public sealed class DeviceRetireTests
{
    private static readonly DeviceInfo s_gpu = new() { Provider = "vulkan", Index = 0, Name = "GPU 0", Kind = DeviceKind.DiscreteGpu };

    [Fact]
    public void ARetiredDevice_IsOpenedAgain_AndOnlyThatInstanceIsRetired()
    {
        int opened = 0;
        var provider = new ListedProvider("vulkan", [s_gpu], info =>
        {
            opened++;
            return new FakeMemoryDevice(info, default);
        });
        using var pool = new DevicePool();
        var first = pool.Open(provider, s_gpu);
        Assert.Same(first, pool.Open(provider, s_gpu));

        Assert.True(pool.Retire(first));
        var second = pool.Open(provider, s_gpu);
        Assert.NotSame(first, second);
        Assert.Equal(2, opened);

        // A second model reports the loss of the first device after the reload: the new device stays.
        Assert.False(pool.Retire(first));
        Assert.Same(second, pool.Open(provider, s_gpu));
        Assert.Equal([second], pool.Devices);
    }

    [Fact]
    public void TheInventory_RetiresTheDeviceOfALoss()
    {
        var provider = new ListedProvider("vulkan", [s_gpu], info => new FakeMemoryDevice(info, default));
        using var inventory = new DeviceInventory(new ExecutionProviderCatalog([provider]), Options.Create(new SharplightHostingOptions()));
        var device = inventory.Open(inventory.Devices[0]);
        var lost = new DeviceLostException(device, "The driver reported VK_ERROR_DEVICE_LOST.");
        Assert.Same(device, lost.ComputeDevice);
        Assert.Same(s_gpu, lost.Info);

        Assert.True(inventory.Retire(lost.ComputeDevice!));
        Assert.Null(inventory.FindOpened(inventory.Devices[0]));
        Assert.NotSame(device, inventory.Open(inventory.Devices[0]));
    }

    [Fact]
    public void Find_LooksThroughAggregatesAndInnerExceptions()
    {
        var lost = new DeviceLostException("GPU", "gone");
        Assert.Same(lost, DeviceLostException.Find(lost));
        Assert.Same(lost, DeviceLostException.Find(new AggregateException(new InvalidOperationException("other"), new InvalidOperationException("wrapped", lost))));
        Assert.Null(DeviceLostException.Find(new AggregateException(new DeviceExecutionException("GPU", "timeout"))));
        Assert.Null(DeviceLostException.Find(null));

        var again = lost.Again();
        Assert.NotSame(lost, again);
        Assert.Same(lost, again.InnerException);
        Assert.Equal((lost.Device, lost.Details), (again.Device, again.Details));
    }
}
