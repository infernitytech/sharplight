namespace Sharplight.Import.PyTorch;

/// <summary>
/// Options for reading a PyTorch checkpoint. This is the single place the pickle limits are configured: use the standard
/// <c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>; every importer that reads pickle checkpoints (Hugging Face
/// <c>pytorch_model*.bin</c> shards, Kokoro, Xtts, Chatterbox, ...) gets the configured value. Importers apply their per-file
/// settings (<see cref="AllowPermuted"/>, <see cref="StateDictKey"/>, <see cref="InertModulePrefixes"/>) to a copy, so the limits
/// (<see cref="MaxPickleBytes"/>, <see cref="MaxObjects"/>) always come from here.
/// </summary>
public sealed class TorchCheckpointOptions
{
    /// <summary>
    /// Module-name prefixes (for example <c>pytorch_lightning.</c>) whose globals are accepted as inert placeholders: calling or
    /// building them records nothing and runs nothing. Training checkpoints keep callback and config objects beside the weights;
    /// this lets such files load without allowing any behavior. Empty by default.
    /// </summary>
    public IReadOnlyList<string> InertModulePrefixes { get; set; } = [];

    /// <summary>
    /// When the top-level dictionary has no tensors but holds a dictionary under this key (training checkpoints:
    /// <c>state_dict</c>), the tensors are read from it. Null disables unwrapping.
    /// </summary>
    public string? StateDictKey { get; set; } = "state_dict";

    /// <summary>
    /// Upper bound on the size of the pickle stream in bytes; larger streams are refused. In the legacy (non-zip) format it bounds the
    /// pickles at the start of the file, not the raw storages after them.
    /// </summary>
    public long MaxPickleBytes { get; set; } = 1L << 30;

    /// <summary>Upper bound on the number of stack and memo entries; guards against pickles built to exhaust memory.</summary>
    public int MaxObjects { get; set; } = 16_000_000;

    /// <summary>
    /// Accept dense tensors saved as views in another axis order (e.g. a transposed tensor): they are described in storage order with their
    /// <see cref="TorchTensorEntry.Permutation"/>. Off by default: readers that ignore the permutation would read the axes in the wrong order.
    /// </summary>
    public bool AllowPermuted { get; set; }

    /// <summary>The first window of a legacy file read for its pickles (grown fourfold up to <see cref="MaxPickleBytes"/>); tests make it small.</summary>
    internal int LegacyInitialWindowBytes { get; set; } = 1 << 20;

    /// <summary>A copy of <paramref name="source"/> (a fresh set of defaults when null) that a reader can adjust per file without changing the configured value.</summary>
    /// <param name="source">The configured options, or null for the defaults.</param>
    /// <returns>An independent copy.</returns>
    internal static TorchCheckpointOptions CopyOf(TorchCheckpointOptions? source) => source is null ? new() : new()
    {
        InertModulePrefixes = source.InertModulePrefixes,
        StateDictKey = source.StateDictKey,
        MaxPickleBytes = source.MaxPickleBytes,
        MaxObjects = source.MaxObjects,
        AllowPermuted = source.AllowPermuted,
        LegacyInitialWindowBytes = source.LegacyInitialWindowBytes,
    };
}
