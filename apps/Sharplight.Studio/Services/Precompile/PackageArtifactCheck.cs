using Sharplight.Runtime;

namespace Sharplight.Studio.Services.Precompile;

/// <summary>
/// A package's artifact sets checked against this machine's devices (<see cref="IPrecompileService.CheckArtifactsAsync"/>): one report per
/// device that keeps precompiled artifacts, and the devices that could not be checked.
/// </summary>
/// <param name="Reports">Per device, the status of each of the package's sets (and the artifact store's) and what a load would compile.</param>
/// <param name="Skipped">Devices or providers that could not be opened, with the reason.</param>
internal sealed record PackageArtifactCheck(IReadOnlyList<ArtifactCompatibilityReport> Reports, IReadOnlyList<string> Skipped)
{
    /// <summary>The package's sets that are stale on at least one checked device and usable on none: what a prune removes.</summary>
    public IReadOnlySet<string> StaleSets => ArtifactCompatibility.StaleModelSets(Reports);
}
