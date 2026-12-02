using Vortice.Vulkan;

namespace Sharplight.Vulkan;

/// <summary>
/// One driver workaround: which devices it applies to (vendor, driver id, driver version range, device name) and what it changes
/// before the code generator sees the device (features dropped, limits lowered, cross-workgroup hand-offs off). Matching is on
/// the values the driver reports (<c>VkPhysicalDeviceProperties</c>, <c>VkPhysicalDeviceDriverProperties</c>); a null criterion matches any.
/// </summary>
/// <remarks>
/// Driver versions are compared as the raw <c>driverVersion</c> word, whose encoding is the vendor's own (Qualcomm and ARM pack
/// it differently from <c>VK_MAKE_API_VERSION</c>): write the bounds as the driver reports them (<c>vulkaninfo</c>'s
/// <c>driverVersion</c> in hex), and keep each entry to one vendor.
/// </remarks>
internal sealed record VulkanDriverWorkaround
{
    /// <summary>Short stable name, listed in the device's <c>driver_workarounds</c> capability (e.g. <c>adreno-7xx-subgroup-shuffle</c>).</summary>
    public required string Id { get; init; }

    /// <summary>What goes wrong without it and where it was seen (issue / device / driver), for the table's readers.</summary>
    public required string Reason { get; init; }

    /// <summary>PCI vendor id (<c>VkPhysicalDeviceProperties.vendorID</c>), or null for any.</summary>
    public uint? VendorId { get; init; }

    /// <summary>Driver (<c>VkPhysicalDeviceDriverProperties.driverID</c>), or null for any.</summary>
    public VkDriverId? DriverId { get; init; }

    /// <summary>Lowest affected <c>driverVersion</c> (inclusive), or null for no lower bound.</summary>
    public uint? MinDriverVersion { get; init; }

    /// <summary>First fixed <c>driverVersion</c> (exclusive), or null when no fixed driver is known.</summary>
    public uint? FixedDriverVersion { get; init; }

    /// <summary>Substring of the device name (ordinal, case-insensitive, e.g. <c>Adreno (TM) 7</c>), or null for any device.</summary>
    public string? DeviceNameContains { get; init; }

    /// <summary>Features (<see cref="Runtime.DeviceFeatures"/> names) the device must not report.</summary>
    public IReadOnlyList<string> DisabledFeatures { get; init; } = [];

    /// <summary>Upper bound on the workgroup size the lowering may use, or null to keep the driver's limit.</summary>
    public uint? MaxWorkgroupThreads { get; init; }

    /// <summary>Upper bound on the shared memory per workgroup the lowering may use, or null to keep the driver's limit.</summary>
    public uint? MaxSharedMemory { get; init; }

    /// <summary>Turns off hand-offs between the workgroups of one dispatch (<c>LoweringOptions.CrossWorkgroupFences</c>).</summary>
    public bool NoCrossWorkgroupFences { get; init; }

    /// <summary>Whether the entry applies to a device with these reports.</summary>
    public bool Matches(uint vendorId, VkDriverId driverId, uint driverVersion, string deviceName)
        => (VendorId is not { } vendor || vendor == vendorId)
           && (DriverId is not { } driver || driver == driverId)
           && (MinDriverVersion is not { } min || driverVersion >= min)
           && (FixedDriverVersion is not { } fixedIn || driverVersion < fixedIn)
           && (DeviceNameContains is not { } name || deviceName.Contains(name, StringComparison.OrdinalIgnoreCase));
}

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
