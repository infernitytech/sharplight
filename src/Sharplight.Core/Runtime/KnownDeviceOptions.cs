namespace Sharplight.Runtime;

/// <summary>The target machine of a profile built for a <see cref="KnownDevice"/> (<see cref="IKnownDeviceCatalog.CreateKnownProfile"/>).</summary>
public sealed class KnownDeviceOptions
{
    /// <summary>
    /// Driver version of the target machine in the provider's notation (CUDA: the CUDA version the driver implements, e.g. <c>13.0</c>),
    /// or <see langword="null"/> for the oldest driver the provider supports. Features that need a newer driver follow from it.
    /// </summary>
    public string? Driver { get; set; }

    /// <summary>Optional features (<see cref="KnownDevice.OptionalFeatures"/>) the target machine has installed.</summary>
    public ISet<string> OptionalFeatures { get; } = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

    /// <summary>Features left out, as when the device is opened with these <see cref="DeviceOptions.DisabledFeatures"/>.</summary>
    public ISet<string> DisabledFeatures { get; set; } = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
}
