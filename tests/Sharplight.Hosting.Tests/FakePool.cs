using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// A memory pool with a fixed capacity; models charge it on load and give it back on dispose. <paramref name="placementReserve"/> is the
/// reserve its device asks for (<see cref="IMemoryDomain.PlacementReserveBytes"/>; 0 = none).
/// </summary>
public sealed class FakePool(string id, long capacity, long placementReserve = 0) : IMemoryDomain
{
    private long _ours;

    public string Id => id;

    public string Name => id;

    public long PlacementReserveBytes => placementReserve;

    public void Charge(long bytes) => Interlocked.Add(ref _ours, bytes);

    /// <summary>
    /// The driver's free memory of a unified-memory device whose page cache the driver counts as used (#2869); null: everything the pool
    /// does not hold is free.
    /// </summary>
    public long? DriverFree { get; init; }

    /// <summary>The host's MemAvailable of an integrated device (<see cref="UnifiedMemory"/>); null for a discrete one.</summary>
    public long? HostAvailable { get; init; }

    /// <summary>Whether the host figure counts (<c>SHARPLIGHT_UNIFIED_MEMAVAILABLE</c> not off).</summary>
    public bool UnifiedEnabled { get; init; } = true;

    /// <summary>What placements fill, as a device's <see cref="IComputeDevice.AvailableMemory"/> reports it.</summary>
    public long PlacementAvailable => GetMemoryInfo().PlanningAvailable;

    public DeviceMemoryInfo GetMemoryInfo()
    {
        long ours = Interlocked.Read(ref _ours);
        if (DriverFree is not { } free)
        {
            return new(capacity, capacity, ours, ours, true);
        }

        long usage = Math.Max(ours, capacity - free);
        long available = Math.Max(0, Math.Min(free, capacity - ours));
        return UnifiedMemory.Apply(new DeviceMemoryInfo(capacity, usage + available, usage, ours, true), capacity - ours, 0, HostAvailable, UnifiedEnabled);
    }
}
