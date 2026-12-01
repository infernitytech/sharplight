namespace Sharplight.Runtime;

/// <summary>
/// Work submitted to a device failed (a timeout, a fault, work the driver discarded after another process's failure, out of memory): the
/// execution's outputs and the states it wrote are undefined. The opened device stays usable, unlike after a
/// <see cref="DeviceLostException"/>.
/// </summary>
/// <param name="device">The device's name.</param>
/// <param name="details">What the driver reported.</param>
/// <param name="innerException">The underlying error, if any.</param>
public sealed class DeviceExecutionException(string device, string details, Exception? innerException = null)
    : Exception($"{device}: an execution failed. {details}", innerException)
{
    /// <summary>The device's name.</summary>
    public string Device { get; } = device;
}
