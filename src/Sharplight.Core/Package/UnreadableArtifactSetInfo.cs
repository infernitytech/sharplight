using Sharplight.Runtime;

namespace Sharplight.Package;

/// <summary>
/// An artifact section this version of Sharplight cannot decode (a newer ARTS format, a damaged directory). Artifact sets are optional
/// caches, so the package stays readable and loadable without it: loads skip it, <see cref="PackageTools.Compact"/> keeps its bytes,
/// <see cref="PackageTools.Strip"/> and <see cref="PackageTools.RemoveArtifactSets"/> can remove it by the provider, tier and kind its id names.
/// </summary>
public sealed class UnreadableArtifactSetInfo
{
    internal UnreadableArtifactSetInfo(string id, long offset, long length, IReadOnlyDictionary<string, string> descriptor, string reason)
    {
        Id = id;
        Offset = offset;
        Length = length;
        Descriptor = descriptor;
        Reason = reason;
    }

    /// <summary>Section name (<see cref="ArtifactDescriptor.Id"/> of the set's descriptor).</summary>
    public string Id { get; }

    /// <summary>Absolute file offset of the section.</summary>
    internal long Offset { get; }

    /// <summary>Section length in bytes.</summary>
    internal long Length { get; }

    /// <summary>What the id tells about the set: provider, tier and kind when the id has the <c>provider.tier.kind.hash</c> form, else empty.</summary>
    public IReadOnlyDictionary<string, string> Descriptor { get; }

    /// <summary>Provider the set is for, from its id; empty when the id does not name one.</summary>
    public string Provider => ArtifactDescriptor.Get(Descriptor, ArtifactDescriptorKeys.Provider);

    /// <summary>Why the set cannot be read.</summary>
    public string Reason { get; }

    /// <inheritdoc/>
    public override string ToString() => $"{Id}: {Reason}";
}
