namespace Sharplight.Package;

/// <summary>What <see cref="PackageTools.PrecompileAsync"/> compiled and stored.</summary>
/// <param name="PackagePath">The package.</param>
/// <param name="Devices">Per device: the portable and device-specific stage.</param>
/// <param name="Skipped">Providers, devices and profiles that were skipped, with the reason; those whose compilation failed have
/// <see cref="SkippedProvider.Failed"/> set (a run with any did not do all it was asked).</param>
/// <param name="StoredSets">Descriptors (formatted) of the artifact sets written into the package.</param>
/// <param name="UnchangedSets">Descriptors of produced sets the package already held unchanged.</param>
/// <param name="StoredBytes">Bytes of artifact entries written.</param>
/// <param name="PackageBytes">Size of the package afterwards.</param>
/// <param name="Elapsed">Total time.</param>
public sealed record PackagePrecompileResult(
    string PackagePath,
    IReadOnlyList<DevicePrecompileResult> Devices,
    IReadOnlyList<SkippedProvider> Skipped,
    IReadOnlyList<string> StoredSets,
    IReadOnlyList<string> UnchangedSets,
    long StoredBytes,
    long PackageBytes,
    TimeSpan Elapsed);
