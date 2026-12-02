namespace Sharplight.Runtime;

/// <summary>
/// The driver lost the device while it was working (reset, hang, unplugged, driver crash, a fault that leaves the context unusable). The
/// opened device and everything compiled or resident on it is unusable; hosts close it and load again (<see cref="DevicePool.Retire"/>
/// makes the next open create a new device).
/// </summary>
/// <param name="device">The device's name.</param>
/// <param name="details">What the driver reported.</param>
/// <param name="innerException">The underlying error, if any.</param>
public sealed class DeviceLostException(string device, string details, Exception? innerException = null)
    : Exception($"{device}: the device was lost. {details}", innerException)
{
    /// <summary>Creates the exception for an enumerated device, so that hosts can tell which opened device to reopen.</summary>
    /// <param name="device">The device.</param>
    /// <param name="details">What the driver reported.</param>
    /// <param name="innerException">The underlying error, if any.</param>
    public DeviceLostException(DeviceInfo device, string details, Exception? innerException = null)
        : this(device.Name, details, innerException)
    {
        Info = device;
    }

    /// <summary>Creates the exception for an opened device, so that its owner can retire exactly that device (<see cref="DevicePool.Retire"/>).</summary>
    /// <param name="device">The opened device.</param>
    /// <param name="details">What the driver reported.</param>
    /// <param name="innerException">The underlying error, if any.</param>
    public DeviceLostException(IComputeDevice device, string details, Exception? innerException = null)
        : this(device.Info, details, innerException)
    {
        ComputeDevice = device;
    }

    /// <summary>The device's name.</summary>
    public string Device { get; } = device;

    /// <summary>The opened device that was lost, when the provider knew it; a device reopened since is another instance.</summary>
    public IComputeDevice? ComputeDevice { get; }

    /// <summary>The lost device, when the provider knew it (<see cref="DeviceInfo.Provider"/> and <see cref="DeviceInfo.Index"/> identify it).</summary>
    public DeviceInfo? Info { get; }

    /// <summary>What the driver reported.</summary>
    public string Details { get; } = details;

    /// <summary>
    /// True when the driver refuses the device for the rest of the process, so that no reopen can recover it and only a new process can use
    /// the GPU again (#744: CUDA after a sticky error such as an illegal address, which a primary context reset does not clear). Hosts report it
    /// (<c>ModelHost.RestartRequired</c>, the health endpoints) so that a supervisor restarts the process.
    /// </summary>
    public bool RequiresRestart { get; init; }

    /// <summary>
    /// A new exception for the same loss (same device, details, <see cref="ComputeDevice"/> and <see cref="RequiresRestart"/>) with this one inside, to throw it again from
    /// another call (an exception instance should be thrown by one caller only).
    /// </summary>
    public DeviceLostException Again()
    {
        return ComputeDevice is { } opened ? new DeviceLostException(opened, Details, this) { RequiresRestart = RequiresRestart }
            : Info is { } info ? new DeviceLostException(info, Details, this) { RequiresRestart = RequiresRestart }
            : new DeviceLostException(Device, Details, this) { RequiresRestart = RequiresRestart };
    }

    /// <summary>
    /// The device loss behind <paramref name="error"/>: the exception itself, an inner exception or one of an <see cref="AggregateException"/>'s
    /// (work that failed on several threads); null when the error is not a device loss.
    /// </summary>
    /// <param name="error">The error, or null.</param>
    public static DeviceLostException? Find(Exception? error)
    {
        for (int depth = 0; error is not null && depth < 16; depth++)
        {
            switch (error)
            {
                case DeviceLostException lost:
                    return lost;
                case AggregateException aggregate:
                    foreach (var inner in aggregate.InnerExceptions)
                    {
                        if (Find(inner) is { } found)
                        {
                            return found;
                        }
                    }

                    return null;
                default:
                    error = error.InnerException;
                    break;
            }
        }

        return null;
    }
}
