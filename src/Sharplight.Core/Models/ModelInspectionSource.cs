namespace Sharplight.Models;

/// <summary>
/// What <see cref="IModelImporter.Inspect"/> looks at: a model file or folder on disk (<see cref="FromPath"/>), the first bytes of files read
/// before a download (<see cref="FromFiles"/>, e.g. HTTP range requests of a Hub repository), or only an architecture name a search result
/// reports (<see cref="FromArchitecture"/>).
/// </summary>
public sealed class ModelInspectionSource
{
    private ModelInspectionSource(string? path, IReadOnlyDictionary<string, ReadOnlyMemory<byte>> files, string? format, string? architecture, string? quantization)
    {
        Path = path;
        Files = files;
        Format = format;
        Architecture = architecture;
        Quantization = quantization;
    }

    /// <summary>The model file or folder on disk (it may be incomplete, e.g. a download in progress); null for the other shapes.</summary>
    public string? Path { get; }

    /// <summary>
    /// Files by name (a relative path with <c>/</c> separators, e.g. <c>config.json</c> or <c>model-00001-of-00002.gguf</c>) with their contents or
    /// only their first bytes; empty for the other shapes. An importer reads what lies within the bytes and reports what it could not check.
    /// </summary>
    public IReadOnlyDictionary<string, ReadOnlyMemory<byte>> Files { get; }

    /// <summary>The <see cref="IModelImporter.Format"/> an architecture name belongs to (<see cref="FromArchitecture"/>); null otherwise.</summary>
    public string? Format { get; }

    /// <summary>The architecture name alone (a GGUF <c>general.architecture</c>, a checkpoint's <c>model_type</c>); null otherwise.</summary>
    public string? Architecture { get; }

    /// <summary>The quantization method that goes with <see cref="Architecture"/> (e.g. <c>awq</c>, <c>mlx</c>), or null for none or unknown.</summary>
    public string? Quantization { get; }

    /// <summary>A model file or folder on disk.</summary>
    /// <param name="path">The file or folder.</param>
    public static ModelInspectionSource FromPath(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        return new ModelInspectionSource(path, new Dictionary<string, ReadOnlyMemory<byte>>(), null, null, null);
    }

    /// <summary>Files, or the first bytes of files, read before a download.</summary>
    /// <param name="files">File name (relative, <c>/</c> separators) → its contents or its first bytes.</param>
    public static ModelInspectionSource FromFiles(IReadOnlyDictionary<string, ReadOnlyMemory<byte>> files)
    {
        ArgumentNullException.ThrowIfNull(files);
        return new ModelInspectionSource(null, files, null, null, null);
    }

    /// <summary>Only an architecture name, as a search result reports it; the importer judges the architecture (and quantization) alone.</summary>
    /// <param name="format">The <see cref="IModelImporter.Format"/> of the importer the name belongs to (<see cref="ModelFormats"/>).</param>
    /// <param name="architecture">The architecture name.</param>
    /// <param name="quantization">The quantization method, or null.</param>
    public static ModelInspectionSource FromArchitecture(string format, string architecture, string? quantization = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(format);
        ArgumentException.ThrowIfNullOrEmpty(architecture);
        return new ModelInspectionSource(null, new Dictionary<string, ReadOnlyMemory<byte>>(), format, architecture, quantization);
    }
}
