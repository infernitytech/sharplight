using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The device reserve of a load that sets none (#1297): the devices' own <see cref="DeviceInfo.PlacementReserveBytes"/> when every device
/// reports one (the largest), else <see cref="PlacementOptions.DefaultDeviceReserveBytes"/> (1 GiB).
/// </summary>
public sealed class DefaultDeviceReserveTests
{
    private const long MiB = 1L << 20;

    [Fact]
    public void DevicesWithoutAnEstimateKeepTheDefault()
    {
        Assert.Equal(PlacementOptions.DefaultDeviceReserveBytes, PlacementOptions.DefaultReserveFor([]));
        Assert.Equal(PlacementOptions.DefaultDeviceReserveBytes, PlacementOptions.DefaultReserveFor([Slot(0)]));
        Assert.Equal(1L << 30, PlacementOptions.DefaultDeviceReserveBytes);
        Assert.Equal(PlacementOptions.DefaultDeviceReserveBytes, new PlacementOptions { Devices = [], Compile = new CompileOptions() }.DeviceReserveBytes);
    }

    [Fact]
    public void EveryDeviceReportingTakesTheLargestEstimate()
    {
        Assert.Equal(512 * MiB, PlacementOptions.DefaultReserveFor([Slot(512 * MiB)]));
        Assert.Equal(768 * MiB, PlacementOptions.DefaultReserveFor([Slot(512 * MiB), Slot(768 * MiB)]));
    }

    [Fact]
    public void OneDeviceWithoutAnEstimateKeepsTheDefaultForAll()
        => Assert.Equal(PlacementOptions.DefaultDeviceReserveBytes, PlacementOptions.DefaultReserveFor([Slot(512 * MiB), Slot(0)]));

    private static DeviceSlot Slot(long reserve) => new() { Device = new ReserveDevice(Kit.Device, reserve) };

    /// <summary>Runs as <paramref name="inner"/> and reports <paramref name="reserve"/> as its <see cref="DeviceInfo.PlacementReserveBytes"/>.</summary>
    private sealed class ReserveDevice(IComputeDevice inner, long reserve) : IComputeDevice
    {
        public DeviceInfo Info { get; } = inner.Info with { PlacementReserveBytes = reserve };

        public long AvailableMemory => inner.AvailableMemory;

        public OpSupport Supports(Node node) => inner.Supports(node);

        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => inner.Compile(segment, options);

        public void Dispose()
        {
        }
    }
}
