namespace Sharplight.Hub;

/// <summary>A model repository resolved to one commit, with its file list.</summary>
public sealed record HubRepository
{
    /// <summary>Canonical repository id (<c>owner/name</c>, with the Hub's capitalization).</summary>
    public required string Id { get; init; }

    /// <summary>The revision that was asked for (branch, tag or commit).</summary>
    public required string Revision { get; init; }

    /// <summary>The commit sha the revision resolved to; every download is pinned to it.</summary>
    public required string Commit { get; init; }

    /// <summary>The repository requires accepting terms before files can be downloaded.</summary>
    public bool Gated { get; init; }

    /// <summary>Every file of the repository at <see cref="Commit"/>.</summary>
    public required IReadOnlyList<HubFile> Files { get; init; }

    /// <summary>The model family the Hub reports (e.g. <c>qwen3</c>, from GGUF metadata or the checkpoint's <c>model_type</c>), or
    /// <see langword="null"/>.</summary>
    public string? Architecture { get; init; }

    /// <summary>The license id the model card declares (e.g. <c>apache-2.0</c>), or <see langword="null"/>.</summary>
    public string? License { get; init; }

    /// <summary>The repository the Hub lists as the model this one was quantized from (a <c>base_model:quantized:</c> tag), i.e. the original model of a
    /// repackaging, or <see langword="null"/>.</summary>
    public string? BaseModel { get; init; }
}
