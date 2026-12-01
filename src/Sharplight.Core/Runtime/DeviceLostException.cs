namespace Sharplight.Runtime;

/// <summary>
/// The driver lost the device while it was working (reset, hang, unplugged, driver crash). The opened device and everything compiled or
/// resident on it is unusable; hosts close it and load again.
/// </summary>
/// <param name="device">The device's name.</param>
/// <param name="details">What the driver reported.</param>
/// <param name="innerException">The underlying error, if any.</param>
public sealed class DeviceLostException(string device, string details, Exception? innerException = null)
    : Exception($"{device}: the device was lost. {details}", innerException)
{
    /// <summary>The device's name.</summary>
    public string Device { get; } = device;
}
