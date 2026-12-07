using System.Globalization;
using Sharplight.Runtime;
using Sharplight.WebGpu.Interop;

namespace Sharplight.WebGpu;

/// <summary>What the provider learned about an adapter by opening it once: its info, limits, features and measured subgroup sizes.</summary>
internal sealed record WebGpuAdapterSummary(
    WebGpuAdapterInfo Info,
    WgpuLimits Limits,
    bool Float16,
    bool Subgroups,
    uint SubgroupMin,
    uint SubgroupMax)
{
    /// <summary>Why the provider cannot run kernels on this adapter, or null.</summary>
    public string? Unsupported => !Subgroups
        ? "the adapter has no subgroup operations (WebGPU feature 'subgroups'), which the kernels need"
        : SubgroupMin != SubgroupMax
            ? string.Create(CultureInfo.InvariantCulture, $"its subgroup size varies ({SubgroupMin} to {SubgroupMax}); the kernels are compiled for one")
            : null;

    /// <summary>Storage buffer slots of a kernel: the device's storage buffers per stage less the parameter buffer, at most 16.</summary>
    public int BufferSlots => (int)Math.Clamp((long)Limits.MaxStorageBuffersPerShaderStage - 1, 1, WebGpuCodeGenerator.MaxBufferSlots);

    /// <summary>The device's name: the adapter's device string, else its description or vendor.</summary>
    public string Name => Info.Device.Length > 0 ? Info.Device : Info.Description.Length > 0 ? Info.Description : "WebGPU adapter " + Info.Vendor;

    /// <summary>The device kind of the adapter type.</summary>
    public DeviceKind Kind => Info.AdapterType switch
    {
        WgpuAdapterType.IntegratedGPU => DeviceKind.IntegratedGpu,
        WgpuAdapterType.CPU => DeviceKind.Cpu,
        _ => DeviceKind.DiscreteGpu,
    };

    /// <summary>The engine features of the device: subgroup operations, and 16-bit floats with WebGPU's <c>shader-f16</c>.</summary>
    public HashSet<string> Features()
    {
        var features = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (Subgroups)
        {
            features.Add(DeviceFeatures.SubgroupOps);
        }

        if (Float16)
        {
            features.Add(DeviceFeatures.Float16);
        }

        return features;
    }

    /// <summary>The device info of the adapter at <paramref name="index"/>.</summary>
    public DeviceInfo ToDeviceInfo(int index, long memoryBytes) => new()
    {
        Provider = WebGpuProvider.ProviderName,
        Index = index,
        Name = Name,
        Kind = Kind,
        TotalMemory = memoryBytes,
        Vendor = Info.Vendor,
        Driver = $"WebGPU ({Info.BackendType}) {Info.Description}".TrimEnd(),
        Features = Features(),
        Capabilities = new Dictionary<string, string>
        {
            ["subgroup_size"] = SubgroupMin.ToString(CultureInfo.InvariantCulture),
            ["max_shared_memory"] = Limits.MaxComputeWorkgroupStorageSize.ToString(CultureInfo.InvariantCulture),
            ["max_workgroup_invocations"] = Limits.MaxComputeInvocationsPerWorkgroup.ToString(CultureInfo.InvariantCulture),
            ["max_storage_buffer_binding"] = Limits.MaxStorageBufferBindingSize.ToString(CultureInfo.InvariantCulture),
            ["storage_buffers_per_stage"] = Limits.MaxStorageBuffersPerShaderStage.ToString(CultureInfo.InvariantCulture),
            ["webgpu_backend"] = Info.BackendType.ToString(),
        },
    };
}
