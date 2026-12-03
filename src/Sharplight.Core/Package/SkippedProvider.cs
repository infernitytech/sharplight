namespace Sharplight.Package;

/// <summary>A provider (or one of its devices) <see cref="PackageTools.PrecompileAsync"/> could not precompile for.</summary>
/// <param name="Provider">The execution provider.</param>
/// <param name="Device">The device, or empty when the whole provider was skipped.</param>
/// <param name="Reason">Why (unavailable, no devices, failed with ...).</param>
public sealed record SkippedProvider(string Provider, string Device, string Reason)
{
    /// <summary>
    /// True when the device (or profile) was there to compile for but its compilation failed (a driver or compiler error), as opposed to
    /// a provider that is not available, has no devices or does not compile for a profile: nothing was produced for it.
    /// </summary>
    public bool Failed { get; init; }
}
