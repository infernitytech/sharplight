using Sharplight.Hosting.Fit;
using Sharplight.Hosting.Recommendation;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;

namespace Sharplight.Studio.Services.FirstRun;

/// <summary>
/// Describes the machine from the runtime's devices and the disk the models are stored on, through the public
/// <see cref="MachineProfile.Describe"/> (Sharplight.Hosting).
/// </summary>
internal sealed class MachineProfiler
{
    private readonly IModelRuntime _runtime;
    private readonly Func<string, long?> _freeDisk;

    /// <param name="runtime">The runtime whose devices are described.</param>
    /// <param name="freeDisk">Free bytes of the disk holding a directory; null reads the real disk.</param>
    public MachineProfiler(IModelRuntime runtime, Func<string, long?>? freeDisk = null)
    {
        _runtime = runtime;
        _freeDisk = freeDisk ?? MachineProfile.FreeDiskSpace;
    }

    /// <summary>Describes the machine from the devices' totals and, with <paramref name="memory"/>, their usable and free memory.</summary>
    /// <param name="storeRoot">The model store, whose disk is measured.</param>
    /// <param name="memory">Live memory of the devices (<see cref="IModelRuntime.GetDeviceMemoryAsync"/>); null uses the totals only.</param>
    public MachineProfile Describe(string storeRoot, IReadOnlyList<DeviceMemory>? memory = null)
        => MachineProfile.Describe(Devices(_runtime.Devices), memory, _freeDisk(storeRoot));

    /// <summary>The physical devices of the runtime's choices (the split choice left out).</summary>
    /// <param name="devices">The runtime's device choices.</param>
    public static IReadOnlyList<MachineDevice> Devices(IEnumerable<ComputeDeviceOption> devices)
        => [.. devices.Where(device => !device.IsSplit).Select(device => new MachineDevice(device.Id, device.Name, device.IsGpu, device.TotalMemory, device.IsUnified))];

    /// <summary>Describes the machine with the live memory of its devices; devices that cannot be queried fall back to their totals.</summary>
    /// <param name="storeRoot">The model store, whose disk is measured.</param>
    /// <param name="disabledFeatures">Device features the user switched off, for devices opened by the query.</param>
    /// <param name="cancellationToken">Cancels the query.</param>
    /// <param name="mode">Which memory counts as usable (<see cref="DeviceMemory.UsableBytes"/>).</param>
    public async Task<MachineProfile> DescribeAsync(string storeRoot, IReadOnlyList<string> disabledFeatures, CancellationToken cancellationToken,
        FitMemoryMode mode = FitMemoryMode.Installed)
    {
        IReadOnlyList<DeviceMemory>? memory = null;
        try
        {
            var read = await _runtime.GetDeviceMemoryAsync(disabledFeatures, cancellationToken);
            memory = [.. read.Select(entry => entry.In(mode))];
        }
        catch (Exception error) when (error is not OperationCanceledException and not OutOfMemoryException)
        {
            // The totals still size a recommendation.
        }

        return Describe(storeRoot, memory);
    }
}
