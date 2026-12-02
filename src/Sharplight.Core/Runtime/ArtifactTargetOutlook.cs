namespace Sharplight.Runtime;

/// <summary>
/// Where one of a device's artifact targets (<see cref="IComputeDevice.ArtifactTargets"/>) would get its entries at the next load, and what
/// is compiled when none is stored (part of <see cref="ArtifactCompatibilityReport"/>).
/// </summary>
/// <param name="Target">The device target.</param>
/// <param name="ModelSets">Ids of the model's sets the device consults for it (usable sets, newest first).</param>
/// <param name="InStore">Whether the device's artifact store holds the set of the target's exact descriptor.</param>
public sealed record ArtifactTargetOutlook(ArtifactTarget Target, IReadOnlyList<string> ModelSets, bool InStore)
{
    /// <summary>Whether any stored entries could serve the target.</summary>
    public bool HasStoredEntries => ModelSets.Count > 0 || InStore;

    /// <summary>
    /// What a load does for the target, in words: which stored sets it consults first, and what is compiled for kernels without an entry
    /// there (stored sets cover the kernels they were built for; a kernel the model did not need then is compiled anyway).
    /// </summary>
    public string Description
    {
        get
        {
            string missing = Target.Tier == ArtifactTiers.Code
                ? "kernels are compiled from source by the kernel compiler"
                : "the driver compiles device code from the portable code";
            if (!HasStoredEntries)
            {
                return $"{Target.Tier} {Target.Kind}: nothing stored; {missing}";
            }

            var from = new List<string>();
            if (ModelSets.Count > 0)
            {
                from.Add($"{ModelSets.Count} model set(s)");
            }

            if (InStore)
            {
                from.Add("the artifact store");
            }

            return $"{Target.Tier} {Target.Kind}: from {string.Join(" and ", from)}; for kernels missing there {missing}";
        }
    }
}
