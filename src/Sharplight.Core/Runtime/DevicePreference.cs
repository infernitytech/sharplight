namespace Sharplight.Runtime;

/// <summary>
/// Which device a host uses when nothing was chosen explicitly. Providers list devices in the driver's order
/// (<see cref="IExecutionProvider.GetDevices"/>), and a Vulkan loader may put an integrated GPU before a discrete one, so the first listed
/// device is not a good default. Explicit choices (positions in the provider's list, <see cref="DeviceInfo.Index"/>) keep the provider's order.
/// </summary>
public static class DevicePreference
{
    /// <summary>The preference of a device class, lower is better: discrete GPU, integrated GPU, virtual GPU, other accelerators, CPU.</summary>
    /// <param name="kind">The device class.</param>
    public static int Rank(DeviceKind kind) => kind switch
    {
        DeviceKind.DiscreteGpu => 0,
        DeviceKind.IntegratedGpu => 1,
        DeviceKind.VirtualGpu => 2,
        DeviceKind.Cpu => 4,
        _ => 3,
    };

    /// <summary><paramref name="devices"/> with the preferred classes first (<see cref="Rank"/>); devices of one class keep their order.</summary>
    /// <param name="devices">The devices as the provider lists them.</param>
    public static IReadOnlyList<DeviceInfo> Order(IEnumerable<DeviceInfo> devices)
    {
        ArgumentNullException.ThrowIfNull(devices);
        return [.. devices.OrderBy(device => Rank(device.Kind))];
    }
}
