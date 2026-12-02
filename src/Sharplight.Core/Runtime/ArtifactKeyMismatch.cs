namespace Sharplight.Runtime;

/// <summary>One descriptor key on which a stored artifact set and a device's target disagree.</summary>
/// <param name="Key">The descriptor key (<see cref="ArtifactDescriptorKeys"/>).</param>
/// <param name="Reason">The group of the key.</param>
/// <param name="Stored">The set's value, or <see langword="null"/> when the set lacks the key.</param>
/// <param name="Device">The device's value, or <see langword="null"/> when its target lacks the key.</param>
public sealed record ArtifactKeyMismatch(string Key, ArtifactMismatchReason Reason, string? Stored, string? Device)
{
    /// <summary>The group a descriptor key belongs to.</summary>
    /// <param name="key">A descriptor key.</param>
    public static ArtifactMismatchReason ReasonOf(string key) => key switch
    {
        ArtifactDescriptorKeys.Target or ArtifactDescriptorKeys.Subgroup or ArtifactDescriptorKeys.SharedMemory or ArtifactDescriptorKeys.Features
            => ArtifactMismatchReason.CodeTarget,
        ArtifactDescriptorKeys.Vendor or ArtifactDescriptorKeys.Device => ArtifactMismatchReason.Gpu,
        ArtifactDescriptorKeys.Driver or ArtifactDescriptorKeys.CacheId or ArtifactDescriptorKeys.BinaryKey => ArtifactMismatchReason.Driver,
        ArtifactDescriptorKeys.KernelAbi => ArtifactMismatchReason.KernelAbi,
        ArtifactDescriptorKeys.Compiler => ArtifactMismatchReason.Compiler,
        _ => ArtifactMismatchReason.Other,
    };

    /// <inheritdoc/>
    public override string ToString()
    {
        string reason = Reason.ToString().ToLowerInvariant();
        if (Key == ArtifactDescriptorKeys.Features && Stored is not null && Device is not null)
        {
            // Long comma-separated lists: name what the set has that the device lacks (+) and what it lacks (-).
            var stored = Stored.Split(',', StringSplitOptions.RemoveEmptyEntries).ToHashSet(StringComparer.Ordinal);
            var device = Device.Split(',', StringSplitOptions.RemoveEmptyEntries).ToHashSet(StringComparer.Ordinal);
            var diff = stored.Except(device).Order(StringComparer.Ordinal).Select(f => "+" + f)
                .Concat(device.Except(stored).Order(StringComparer.Ordinal).Select(f => "-" + f));
            return $"{reason}: {Key} {string.Join(",", diff)}";
        }

        return $"{reason}: {Key} {Stored ?? "(none)"} != {Device ?? "(none)"}";
    }
}
