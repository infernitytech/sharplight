using Sharplight.Runtime;
using Vortice.Vulkan;

namespace Sharplight.Vulkan;

/// <summary>
/// The per-driver workaround table (#710): known driver bugs of the mobile GPUs (Qualcomm Adreno, ARM Mali, Samsung Xclipse,
/// Imagination PowerVR) and any other driver, applied when <see cref="PhysicalDeviceInfo"/> describes a device, so the lowering
/// never generates the affected code there (or, for <see cref="DeviceFeatures.KernelBinaries"/>, stores device code in another form).
/// Add an entry when a real device shows a bug, with its <see cref="VulkanDriverWorkaround.Reason"/> (issue, device, driver) rather
/// than a vendor check in the lowering. <c>SHARPLIGHT_VK_WORKAROUNDS=0</c> turns the table off (to
/// check whether an entry is still needed on a new driver).
/// </summary>
internal static class VulkanDriverWorkarounds
{
    /// <summary>PCI vendor ids of the mobile GPU vendors the table is keyed on.</summary>
    public const uint Qualcomm = 0x5143, Arm = 0x13B5, Samsung = 0x144D, Imagination = 0x1010;

    /// <summary>PCI vendor id of NVIDIA.</summary>
    public const uint Nvidia = 0x10DE;

    /// <summary>The table. Keep entries grouped by vendor.</summary>
    public static IReadOnlyList<VulkanDriverWorkaround> All { get; } =
    [
        new()
        {
            Id = "nvidia-pipeline-binaries-not-portable",
            Reason = "#1324, RTX 4090, driver 610.57.04: once the NVIDIA shader disk cache is large (here 1 GiB) every captured pipeline "
                + "binary is compressed against a dictionary from it (a 2 MiB binary with key ..._NVDICT_ added to each pipeline), and a "
                + "process whose disk cache lacks that dictionary rejects all of them (VK_PIPELINE_COMPILE_REQUIRED), the dictionary "
                + "binary included. A pipeline cache captured in the same state loads everywhere and creates the pipelines as fast, so "
                + "device code is stored as the pipeline cache.",
            VendorId = Nvidia,
            DriverId = VkDriverId.NVIDIAProprietary,
            DisabledFeatures = [DeviceFeatures.KernelBinaries],
        },
    ];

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
