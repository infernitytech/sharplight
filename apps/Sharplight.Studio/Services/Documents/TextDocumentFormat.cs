namespace Sharplight.Studio.Services.Documents;

/// <summary>
/// Plain text, data and source code files by extension, plus well-known extensionless names (<c>Dockerfile</c>, <c>Makefile</c>, ...),
/// read as they are (<c>text/plain</c>).
/// </summary>
internal sealed class TextDocumentFormat : IDocumentFormat
{
    private static readonly HashSet<string> s_extensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".txt", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".log",
        ".cs", ".fs", ".vb", ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".kt", ".go", ".rs", ".c", ".h", ".cpp", ".hpp", ".cc", ".m", ".swift",
        ".rb", ".php", ".pl", ".lua", ".r", ".jl", ".scala", ".sh", ".bash", ".ps1", ".bat", ".sql", ".css", ".scss", ".slang", ".hlsl", ".glsl",
        ".axaml", ".xaml", ".csproj", ".props", ".targets", ".sln", ".slnx", ".gradle", ".cmake", ".dockerfile", ".tex",
    };

    /// <summary>Extensionless file names read as text.</summary>
    private static readonly string[] s_fileNames = ["Dockerfile", "Makefile", "README", "LICENSE"];

    /// <inheritdoc/>
    public string Name => "text";

    /// <inheritdoc/>
    public IReadOnlyList<string> Extensions { get; } = [.. s_extensions];

    /// <inheritdoc/>
    public bool Matches(string path)
    {
        return s_extensions.Contains(Path.GetExtension(path)) || s_fileNames.Contains(Path.GetFileName(path), StringComparer.Ordinal);
    }

    /// <inheritdoc/>
    public ExtractedDocument Read(string path, CancellationToken cancellationToken)
    {
        return new ExtractedDocument(Path.GetFileName(path), "text/plain", DocumentText.Read(path), null);
    }
}
