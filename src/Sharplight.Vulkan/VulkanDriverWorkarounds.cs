using Vortice.Vulkan;

namespace Sharplight.Vulkan;

/// <summary>
/// The per-driver workaround table (#710): known driver bugs of the mobile GPUs (Qualcomm Adreno, ARM Mali, Samsung Xclipse,
/// Imagination PowerVR) and any other driver, applied when <see cref="PhysicalDeviceInfo"/> describes a device, so the lowering
/// never generates the affected code there. Empty until a real device shows a bug: add an entry with its <see cref="VulkanDriverWorkaround.Reason"/>
/// (issue, device, driver) rather than a vendor check in the lowering. <c>SHARPLIGHT_VK_WORKAROUNDS=0</c> turns the table off (to
/// check whether an entry is still needed on a new driver).
/// </summary>
internal static class VulkanDriverWorkarounds
{
    /// <summary>PCI vendor ids of the mobile GPU vendors the table is keyed on.</summary>
    public const uint Qualcomm = 0x5143, Arm = 0x13B5, Samsung = 0x144D, Imagination = 0x1010;

    /// <summary>The table. Keep entries grouped by vendor.</summary>
    public static IReadOnlyList<VulkanDriverWorkaround> All { get; } = [];

    /// <summary>The entries of <paramref name="table"/> (default <see cref="All"/>) that apply to the device; none when <c>SHARPLIGHT_VK_WORKAROUNDS=0</c>.</summary>
    public static IReadOnlyList<VulkanDriverWorkaround> For(uint vendorId, VkDriverId driverId, uint driverVersion, string deviceName, IReadOnlyList<VulkanDriverWorkaround>? table = null)
        => DiagnosticSwitches.DriverWorkarounds ? [.. (table ?? All).Where(w => w.Matches(vendorId, driverId, driverVersion, deviceName))] : [];

    /// <summary>The features left after the workarounds' <see cref="VulkanDriverWorkaround.DisabledFeatures"/>.</summary>
    public static HashSet<string> Features(IReadOnlySet<string> features, IReadOnlyList<VulkanDriverWorkaround> applied)
    {
        var kept = new HashSet<string>(features, StringComparer.OrdinalIgnoreCase);
        foreach (var workaround in applied)
        {
            kept.ExceptWith(workaround.DisabledFeatures);
        }

        return kept;
    }

    /// <summary>The driver's <paramref name="limit"/> lowered to the smallest bound <paramref name="bound"/> picks from the workarounds.</summary>
    public static uint Limit(uint limit, IReadOnlyList<VulkanDriverWorkaround> applied, Func<VulkanDriverWorkaround, uint?> bound)
    {
        foreach (var workaround in applied)
        {
            if (bound(workaround) is { } value && value < limit)
            {
                limit = value;
            }
        }

        return limit;
    }
}
