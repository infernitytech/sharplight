namespace Sharplight.Runtime;

/// <summary>Why a stored artifact set does not serve a device: the group of the descriptor key that differs (<see cref="ArtifactKeyMismatch"/>).</summary>
public enum ArtifactMismatchReason
{
    /// <summary>A provider-defined key outside the groups below.</summary>
    Other,

    /// <summary>The code generation target (<see cref="ArtifactDescriptorKeys.Target"/>, e.g. <c>spirv_1_6</c>, <c>sm_89</c>), or the profile.</summary>
    CodeTarget,

    /// <summary>The GPU (<see cref="ArtifactDescriptorKeys.Vendor"/>, <see cref="ArtifactDescriptorKeys.Device"/>: model or architecture).</summary>
    Gpu,

    /// <summary>
    /// The driver build (<see cref="ArtifactDescriptorKeys.Driver"/>, <see cref="ArtifactDescriptorKeys.CacheId"/>,
    /// <see cref="ArtifactDescriptorKeys.BinaryKey"/>); on Metal the OS version and build.
    /// </summary>
    Driver,

    /// <summary>The provider's kernel ABI (<see cref="ArtifactDescriptorKeys.KernelAbi"/>): code of a Sharplight version with another argument layout.</summary>
    KernelAbi,

    /// <summary>The kernel compiler (<see cref="ArtifactDescriptorKeys.Compiler"/>): entry keys include its version, so nothing would hit.</summary>
    Compiler,
}
