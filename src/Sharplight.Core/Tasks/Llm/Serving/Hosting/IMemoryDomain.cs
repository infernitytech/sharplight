using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>A pool of memory models are charged against (normally one GPU). Same <see cref="Id"/> = same pool.</summary>
public interface IMemoryDomain
{
    /// <summary>Stable identifier; domains with the same id share one pool.</summary>
    public string Id { get; }
    /// <summary>Display name (for example the GPU name).</summary>
    public string Name { get; }
    /// <summary>Current total and free bytes of the pool.</summary>
    public DeviceMemoryInfo GetMemoryInfo();
    /// <summary>
    /// The bytes a load may still place in the pool, which <see cref="ModelHost"/> admits models against (evicting, shrinking caches or
    /// offloading below it): the placement figure of the pool's device (<see cref="IComputeDevice.AvailableMemory"/>), which on unified
    /// memory may exceed the reported <see cref="DeviceMemoryInfo.Available"/>. Defaults to the latter.
    /// </summary>
    public long PlacementAvailable => GetMemoryInfo().Available;
    /// <summary>
    /// The reserve the pool's device asks a placement to keep free (<see cref="DeviceInfo.PlacementReserveBytes"/>, e.g. 512 MiB on unified-memory
    /// Metal), or 0 when it has no estimate; <see cref="ModelHostOptions.ReserveFor"/> then keeps the default. Defaults to 0.
    /// </summary>
    public long PlacementReserveBytes => 0;
}
