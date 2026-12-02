namespace Sharplight.Runtime;

/// <summary>
/// Which stored artifact sets a device would use, which are stale and why, and what a load would compile (<see cref="ArtifactCompatibility"/>).
/// </summary>
/// <param name="Device">The device checked.</param>
/// <param name="Sets">Every set checked: the model's in their stored order, then the store's sets of the device's provider.</param>
/// <param name="Targets">Per device target, where its entries would come from.</param>
public sealed record ArtifactCompatibilityReport(DeviceInfo Device, IReadOnlyList<ArtifactSetCompatibility> Sets, IReadOnlyList<ArtifactTargetOutlook> Targets)
{
    /// <summary>The sets that are stale for the device.</summary>
    public IEnumerable<ArtifactSetCompatibility> Stale => Sets.Where(s => s.Status == ArtifactSetStatus.Stale);

    /// <summary>Whether kernels would be compiled from source: the device has a code target and nothing stored serves it.</summary>
    public bool CompilesKernels => Targets.Any(t => t.Target.Tier == ArtifactTiers.Code && !t.HasStoredEntries);

    /// <summary>Whether the driver would compile device code: the device has binary targets and nothing stored serves any of them.</summary>
    public bool CompilesDeviceCode => Targets.Any(t => t.Target.Tier == ArtifactTiers.Binary) && !Targets.Any(t => t.Target.Tier == ArtifactTiers.Binary && t.HasStoredEntries);
}
