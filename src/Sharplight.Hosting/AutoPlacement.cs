namespace Sharplight.Hosting;

/// <summary>
/// The choice behind <see cref="DeviceSpecifications.Auto"/>, shared by the placement and its estimate: device classes are tried in
/// preference order (<see cref="Runtime.DevicePreference"/>), and within a class the device with the most free memory beyond the reserve
/// wins, one where the estimate fits now first. A less preferred class (an integrated GPU, whose memory is system memory) is taken only
/// when no device of a better class could hold the model even with this host's other models unloaded.
/// </summary>
internal static class AutoPlacement
{
    /// <summary>Chooses a device, or returns the default value when there is none.</summary>
    /// <param name="devices">The candidates.</param>
    /// <param name="rank">The preference of a candidate's class, lower is better.</param>
    /// <param name="memory">A candidate's free memory and what this process could hold on it; asked class by class, so worse classes stay closed.</param>
    /// <param name="bytes">The estimated footprint.</param>
    /// <param name="reserve">Memory to keep free on a candidate.</param>
    /// <param name="offload">What does not fit runs on the CPU, so the best class takes every model.</param>
    public static T? Choose<T>(IEnumerable<T> devices, Func<T, int> rank, Func<T, (long Available, long Capacity)> memory, long bytes, Func<T, long> reserve, bool offload)
        where T : class
    {
        T? preferred = null;
        foreach (var group in devices.GroupBy(rank).OrderBy(group => group.Key))
        {
            var ranked = group
                .Select(device => (Device: device, Memory: memory(device), Reserve: reserve(device)))
                .OrderByDescending(entry => entry.Memory.Available - entry.Reserve >= bytes)
                .ThenByDescending(entry => entry.Memory.Available)
                .ToList();
            preferred ??= ranked[0].Device;
            if (offload)
            {
                break;
            }

            // Fits now, else fits once the host has unloaded its own models there.
            var fitting = ranked.Where(entry => Math.Max(entry.Memory.Available, entry.Memory.Capacity) - entry.Reserve >= bytes).ToList();
            if (fitting.Count > 0)
            {
                return fitting[0].Device;
            }
        }

        return preferred;
    }
}
