namespace Sharplight.Hosting.Fit;

/// <summary>Free and total memory of one physical device, as a load decision sees it.</summary>
/// <param name="Id">Device id (<c>provider:index</c>).</param>
/// <param name="Name">Device name.</param>
/// <param name="IsGpu">A GPU (else the CPU, whose memory is the system memory).</param>
/// <param name="TotalBytes">Memory the device has.</param>
/// <param name="FreeBytes">Memory this app can still allocate (other applications' and the resident models' use already taken off).</param>
/// <param name="IsExact">The driver reports the free memory (else it is this app's own tally).</param>
/// <param name="CapacityBytes">
/// Memory this app could hold on the device: its own use plus <paramref name="FreeBytes"/> (see <see cref="Sharplight.Runtime.DeviceMemoryInfo.Capacity"/>);
/// 0 when unknown, then <see cref="UsableBytes"/> is <paramref name="TotalBytes"/>.
/// </param>
public sealed record DeviceMemory(string Id, string Name, bool IsGpu, long TotalBytes, long FreeBytes, bool IsExact, long CapacityBytes = 0)
{
    /// <summary>
    /// Which figure <see cref="UsableBytes"/> is: <see cref="FitMemoryMode.Installed"/> (default) the capacity or installed memory,
    /// <see cref="FitMemoryMode.Available"/> only <see cref="FreeBytes"/>.
    /// </summary>
    public FitMemoryMode Mode { get; init; }

    /// <summary>
    /// What a model can use on this device. <see cref="FitMemoryMode.Installed"/>: once the app's own models are unloaded,
    /// <see cref="CapacityBytes"/> when known, else <see cref="TotalBytes"/>. <see cref="FitMemoryMode.Available"/>: <see cref="FreeBytes"/>,
    /// the memory that is free now. "Fits this machine" decisions use it.
    /// </summary>
    public long UsableBytes => Mode == FitMemoryMode.Available
        ? (TotalBytes > 0 ? Math.Min(FreeBytes, TotalBytes) : FreeBytes)
        : CapacityBytes > 0 ? Math.Min(CapacityBytes, TotalBytes) : TotalBytes;

    /// <summary>
    /// <see cref="FreeBytes"/> is only the installed memory: no driver or operating system figure stands behind it, so what other
    /// applications hold is not taken off and <see cref="FitMemoryMode.Available"/> counts the whole device.
    /// </summary>
    public bool IsFreeUnknown => !IsExact && FreeBytes >= TotalBytes;

    /// <summary>This entry with <see cref="Mode"/> set to <paramref name="mode"/>.</summary>
    /// <param name="mode">The figure <see cref="UsableBytes"/> counts.</param>
    public DeviceMemory In(FitMemoryMode mode) => Mode == mode ? this : this with { Mode = mode };
}
