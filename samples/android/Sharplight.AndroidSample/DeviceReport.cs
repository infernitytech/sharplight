using Sharplight.Runtime;

namespace Sharplight.AndroidSample;

/// <summary>The CPU device's description for the screen: the capabilities a phone build cares about first, then the rest.</summary>
internal static class DeviceReport
{
    /// <summary>The capabilities shown first: the kernel tier (<c>neondot</c> = the <c>sdot</c> int-dot kernels), the big.LITTLE choice.</summary>
    private static readonly string[] Leading = ["isa", "performance_cores", "threads", "arch", "dotprod", "rdm", "vector_bits"];

    /// <summary>Formats a device's name and capabilities, one per line.</summary>
    /// <param name="device">The CPU device.</param>
    /// <returns>The text.</returns>
    public static string Format(DeviceInfo device)
    {
        var lines = new List<string> { device.Name, $"{Environment.OSVersion}, {System.Runtime.InteropServices.RuntimeInformation.RuntimeIdentifier}" };
        foreach (string key in Leading)
        {
            if (device.Capabilities.TryGetValue(key, out string? value))
            {
                lines.Add($"{key} = {value}");
            }
        }

        foreach (var (key, value) in device.Capabilities.OrderBy(c => c.Key, StringComparer.Ordinal))
        {
            if (!Leading.Contains(key))
            {
                lines.Add($"{key} = {value}");
            }
        }

        return string.Join('\n', lines);
    }

    /// <summary>One capability, or "?" when the device does not report it.</summary>
    /// <param name="device">The CPU device.</param>
    /// <param name="key">The capability.</param>
    /// <returns>Its value.</returns>
    public static string Get(DeviceInfo device, string key) => device.Capabilities.TryGetValue(key, out string? value) ? value : "?";
}
