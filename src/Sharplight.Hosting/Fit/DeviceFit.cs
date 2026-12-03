namespace Sharplight.Hosting.Fit;

/// <summary>The part of a model one device would hold, against its memory.</summary>
/// <param name="Device">The device and its memory.</param>
/// <param name="NeededBytes">Bytes of the model on this device.</param>
/// <param name="FreedBytes">Bytes freed on it by unloading the models the plan names.</param>
/// <param name="ReserveBytes">Bytes kept free for other applications.</param>
public sealed record DeviceFit(DeviceMemory Device, long NeededBytes, long FreedBytes, long ReserveBytes)
{
    /// <summary>
    /// What the model may use: free memory (<see cref="DeviceMemory.PlanningFreeBytes"/>, the stable budget on unified memory) plus what
    /// unloading frees, minus the reserve.
    /// </summary>
    public long AvailableBytes => Math.Max(0, Device.PlanningFreeBytes + FreedBytes - ReserveBytes);

    /// <summary>What the model could use without the operating system reclaiming memory: <see cref="AvailableBytes"/> counted with <see cref="DeviceMemory.FreeBytes"/>.</summary>
    public long FreeNowBytes => Math.Max(0, Device.FreeBytes + FreedBytes - ReserveBytes);

    /// <summary>The part fits.</summary>
    public bool Fits => NeededBytes <= AvailableBytes;

    /// <summary>
    /// The part fits the device's stable budget but not the memory free at the moment (<see cref="FreeNowBytes"/>): on unified memory
    /// the operating system reclaims file cache and inactive pages or compresses other applications' memory for it. A warning, not a
    /// verdict: the model loads and runs on the device (#1263).
    /// </summary>
    public bool IsTight => Fits && NeededBytes > FreeNowBytes;
}
