namespace Sharplight.Models;

/// <summary>
/// One source a definition was built from, as far as a rebuild needs it (<see cref="ModelBuildRecord"/>): its role, format and canonical
/// architecture, its canonical metadata, and which of the definition's weights and attachments are its own (by name).
/// </summary>
public sealed class ModelBuildSource
{
    /// <summary>The auxiliary role (<see cref="ModelSourceSet.Auxiliary"/> key, e.g. <c>mmproj</c>), or the empty string for the primary source.</summary>
    public required string Role { get; init; }

    /// <summary>The container format the source was imported from (informational and for adapters that distinguish formats, e.g. "gguf").</summary>
    public required string Format { get; init; }

    /// <summary>The canonical architecture id of the source.</summary>
    public required string Architecture { get; init; }

    /// <summary>
    /// The source's canonical metadata, or <see langword="null"/> when it is the definition's own <see cref="ModelDefinition.SourceMetadata"/>
    /// (the usual case for the primary source, so it is stored once).
    /// </summary>
    public IReadOnlyDictionary<string, object>? Metadata { get; init; }

    /// <summary>
    /// The source's weights the definition keeps: source weight name → definition weight name (the same name unless the adapter renamed
    /// it, e.g. a drafter's weights under a prefix).
    /// </summary>
    public IReadOnlyDictionary<string, string> Weights { get; init; } = new Dictionary<string, string>();

    /// <summary>The source's attachments the definition keeps: source attachment name → definition attachment name.</summary>
    public IReadOnlyDictionary<string, string> Attachments { get; init; } = new Dictionary<string, string>();

    /// <summary>
    /// Names of the source's weights the definition does not keep as they were (the adapter only derived other weights from them, or did
    /// not use them). A rebuild runs without them; an adapter that needs one fails, and the stored graphs are used.
    /// </summary>
    public IReadOnlyList<string> MissingWeights { get; init; } = [];
}
