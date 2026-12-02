namespace Sharplight.Runtime;

/// <summary>What a stored artifact set is to one device (<see cref="ArtifactSetCompatibility"/>).</summary>
public enum ArtifactSetStatus
{
    /// <summary>The device consults the set when it compiles; each of its kernels whose entry is there is not compiled.</summary>
    Usable,

    /// <summary>
    /// Built for this device (same provider, kind, GPU and code target), but for another driver or OS build, kernel ABI or kernel compiler:
    /// the device never takes anything from it and compiles instead. Dead weight in a package until it is precompiled again and pruned.
    /// </summary>
    Stale,

    /// <summary>Built for another GPU, code target or provider: not for this device, but possibly for another one.</summary>
    OtherDevice,

    /// <summary>A tier or kind this device does not use at all (e.g. kernel binaries on a device that uses the driver pipeline cache).</summary>
    NotApplicable,
}
