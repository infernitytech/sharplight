namespace Sharplight.Runtime;

/// <summary>One stored artifact set checked against a device (<see cref="ArtifactCompatibility.Check(IComputeDevice, IEnumerable{IReadOnlyDictionary{string, string}}?, bool)"/>).</summary>
/// <param name="Source">Where the set lives.</param>
/// <param name="Id">The set id (<see cref="ArtifactDescriptor.Id"/>; a package's section name).</param>
/// <param name="Descriptor">The set's descriptor.</param>
/// <param name="Status">What the set is to the device.</param>
/// <param name="Target">The device target the set was compared with, or <see langword="null"/> when the device has none of its tier and kind.</param>
/// <param name="Mismatches">The keys that differ from the target (empty when <see cref="ArtifactSetStatus.Usable"/>).</param>
public sealed record ArtifactSetCompatibility(ArtifactSetSource Source, string Id, IReadOnlyDictionary<string, string> Descriptor, ArtifactSetStatus Status,
    ArtifactTarget? Target, IReadOnlyList<ArtifactKeyMismatch> Mismatches)
{
    /// <summary>The set's provider.</summary>
    public string Provider => ArtifactDescriptor.Get(Descriptor, ArtifactDescriptorKeys.Provider);

    /// <summary>The set's tier (<see cref="ArtifactTiers"/>).</summary>
    public string Tier => ArtifactDescriptor.Get(Descriptor, ArtifactDescriptorKeys.Tier);

    /// <summary>The set's kind.</summary>
    public string Kind => ArtifactDescriptor.Get(Descriptor, ArtifactDescriptorKeys.Kind);

    /// <summary>The distinct reasons of <see cref="Mismatches"/>.</summary>
    public IReadOnlyList<ArtifactMismatchReason> Reasons => [.. Mismatches.Select(m => m.Reason).Distinct().Order()];

    /// <inheritdoc/>
    public override string ToString()
        => $"{Source.ToString().ToLowerInvariant()} {Id}: {Status}" + (Mismatches.Count > 0 ? $" ({string.Join("; ", Mismatches)})" : "");
}
