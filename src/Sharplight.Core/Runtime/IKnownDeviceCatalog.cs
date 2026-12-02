namespace Sharplight.Runtime;

/// <summary>
/// Implemented by execution providers whose code generation follows from a device's published specification (compute capability,
/// compute units, shared memory, driver version), so they can build the <see cref="DeviceProfile"/> of a device that is not present.
/// The profile is the same a live device of that model and driver exports with <see cref="IComputeDevice.CreateProfile"/>, so code
/// precompiled for it (<see cref="IExecutionProvider.CompilePortableAsync"/>) is what that device's loads ask for. Providers whose code
/// depends on the installed driver's own reports describe only device classes where they can (Vulkan: the Android GPU classes);
/// export the profiles of other devices from a real device.
/// </summary>
public interface IKnownDeviceCatalog
{
    /// <summary>The device models the provider can describe, in listing order.</summary>
    public IReadOnlyList<KnownDevice> KnownDevices { get; }

    /// <summary>The profile of device model <paramref name="id"/> (<see cref="KnownDevice.Id"/>, case-insensitive) on the given target machine.</summary>
    /// <param name="id">The device model.</param>
    /// <param name="options">The target machine, or <see langword="null"/> for the provider's defaults.</param>
    /// <exception cref="ArgumentException">Unknown device model, unparsable driver version or an optional feature the model does not have.</exception>
    public DeviceProfile CreateKnownProfile(string id, KnownDeviceOptions? options = null);
}
