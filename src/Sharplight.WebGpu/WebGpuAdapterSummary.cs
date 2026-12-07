using System.Globalization;
using System.Numerics;
using Sharplight.Runtime;
using Sharplight.WebGpu.Interop;

namespace Sharplight.WebGpu;

/// <summary>
/// What the provider learned about an adapter by opening it once: its info, limits, features and measured subgroup sizes, and the
/// subgroup width the kernels are compiled for (#2131, <c>wgsl_ptr.slang</c>): the adapter's own when it is fixed (native subgroups);
/// the smallest one as logical subgroups over the hardware ones when it varies; 1 (no subgroup operations) without subgroups.
/// </summary>
/// <param name="Info">The adapter info.</param>
/// <param name="Limits">The device limits.</param>
/// <param name="Float16">Whether the device has <c>shader-f16</c>.</param>
/// <param name="Subgroups">Whether the device has subgroup operations.</param>
/// <param name="SubgroupMin">Smallest subgroup size the probe measured (0 without subgroups).</param>
/// <param name="SubgroupMax">Largest subgroup size the probe measured (0 without subgroups).</param>
/// <param name="RequestedSubgroupSize">The subgroup width asked for (<see cref="WebGpuProviderOptions.SubgroupSize"/>), or null.</param>
internal sealed record WebGpuAdapterSummary(
    WebGpuAdapterInfo Info,
    WgpuLimits Limits,
    bool Float16,
    bool Subgroups,
    uint SubgroupMin,
    uint SubgroupMax,
    int? RequestedSubgroupSize = null)
{
    /// <summary>
    /// The smallest subgroup size a shader of this device can get: the measured one, or the adapter's reported minimum when that is
    /// smaller (browsers report the range; a shader compiler may choose per shader).
    /// </summary>
    public uint SmallestSubgroup => Info.SubgroupMinSize is > 0 and var reported && reported < SubgroupMin ? reported : SubgroupMin;

    /// <summary>True when shaders of this device may run with different subgroup sizes (measured, or a reported range).</summary>
    public bool SubgroupSizeVaries => SubgroupMin != SubgroupMax
        || (Info.SubgroupMinSize > 0 && Info.SubgroupMaxSize > Info.SubgroupMinSize);

    /// <summary>The subgroup width kernels are compiled for: 1 without subgroup operations (or when asked for).</summary>
    public int KernelSubgroupSize => !Subgroups || RequestedSubgroupSize == 1 ? 1 : RequestedSubgroupSize ?? (int)SmallestSubgroup;

    /// <summary>True when the kernels' subgroups are logical ones of <see cref="KernelSubgroupSize"/> lanes inside larger or varying hardware subgroups.</summary>
    public bool LogicalSubgroups => KernelSubgroupSize > 1 && (SubgroupSizeVaries || KernelSubgroupSize != SubgroupMin);

    /// <summary>Why the provider cannot run kernels on this adapter, or null.</summary>
    public string? Unsupported
    {
        get
        {
            if (RequestedSubgroupSize is { } n && (n < 1 || n > 128 || !BitOperations.IsPow2(n)))
            {
                return string.Create(CultureInfo.InvariantCulture, $"subgroup size {n} was asked for, which is not a power of two from 1 to 128");
            }

            if (!Subgroups && RequestedSubgroupSize is > 1)
            {
                return string.Create(CultureInfo.InvariantCulture, $"subgroup size {RequestedSubgroupSize} was asked for, but it has no subgroup operations");
            }

            if (KernelSubgroupSize == 1)
            {
                return null;
            }

            if (!BitOperations.IsPow2(SmallestSubgroup))
            {
                return string.Create(CultureInfo.InvariantCulture, $"its subgroup size {SmallestSubgroup} is not a power of two");
            }

            return KernelSubgroupSize > SmallestSubgroup
                ? string.Create(CultureInfo.InvariantCulture, $"subgroup size {KernelSubgroupSize} was asked for, but its subgroups can have {SmallestSubgroup} lanes")
                : null;
        }
    }

    /// <summary>How the kernels' subgroups map to the adapter's, for availability messages.</summary>
    public string SubgroupDescription => KernelSubgroupSize == 1
        ? "no subgroup operations (subgroups of one lane)"
        : LogicalSubgroups
            ? string.Create(CultureInfo.InvariantCulture, $"logical subgroups of {KernelSubgroupSize} lanes (hardware {SubgroupMin} to {SubgroupMax})")
            : string.Create(CultureInfo.InvariantCulture, $"subgroup size {KernelSubgroupSize}");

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

    /// <summary>The engine features of the device: subgroup operations (when the kernels use subgroups of more than one lane), and 16-bit
    /// floats with WebGPU's <c>shader-f16</c>.</summary>
    public HashSet<string> Features()
    {
        var features = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (KernelSubgroupSize > 1)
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
            ["subgroup_size"] = KernelSubgroupSize.ToString(CultureInfo.InvariantCulture),
            ["subgroup_logical"] = LogicalSubgroups ? "1" : "0",
            ["max_shared_memory"] = Limits.MaxComputeWorkgroupStorageSize.ToString(CultureInfo.InvariantCulture),
            ["max_workgroup_invocations"] = Limits.MaxComputeInvocationsPerWorkgroup.ToString(CultureInfo.InvariantCulture),
            ["max_storage_buffer_binding"] = Limits.MaxStorageBufferBindingSize.ToString(CultureInfo.InvariantCulture),
            ["storage_buffers_per_stage"] = Limits.MaxStorageBuffersPerShaderStage.ToString(CultureInfo.InvariantCulture),
            ["webgpu_backend"] = Info.BackendType.ToString(),
        },
    };
}
