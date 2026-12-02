using Sharplight.Runtime;

namespace Sharplight.Hosting.Recommendation;

/// <summary>
/// A physical device as a recommendation sees it: provider-neutral, one entry per physical device (a GPU that several providers list,
/// e.g. Vulkan and CUDA, is passed once).
/// </summary>
/// <param name="Id">Device id (<c>provider:index</c>), which <see cref="Fit.DeviceMemory.Id"/> entries are matched on.</param>
/// <param name="Name">Device name.</param>
/// <param name="IsGpu">A GPU (else the CPU, whose memory is the system memory).</param>
/// <param name="TotalBytes">Memory the device has (system memory for the CPU; 0 = unknown).</param>
/// <param name="IsUnified">The GPU shares system memory (integrated or software GPUs): its memory and the system memory are one pool.</param>
public sealed record MachineDevice(string Id, string Name, bool IsGpu, long TotalBytes, bool IsUnified = false)
{
    /// <summary>The description of a host's device.</summary>
    /// <param name="device">The device (<see cref="DeviceInventory.Devices"/>).</param>
    /// <returns>The provider-neutral description.</returns>
    public static MachineDevice From(HostDevice device)
    {
        ArgumentNullException.ThrowIfNull(device);
        return From(device.Id, device.Info);
    }

    /// <summary>The description of a provider's device.</summary>
    /// <param name="id">Device id (<c>provider:index</c>).</param>
    /// <param name="info">The provider's description of the device.</param>
    /// <returns>The provider-neutral description.</returns>
    public static MachineDevice From(string id, DeviceInfo info)
    {
        ArgumentNullException.ThrowIfNull(info);
        return new MachineDevice(id, info.Name, info.Kind is not DeviceKind.Cpu, info.TotalMemory, info.Kind is DeviceKind.IntegratedGpu or DeviceKind.VirtualGpu);
    }
}
