namespace Sharplight.Vision;

/// <summary>Settings of <see cref="DocumentReader"/>.</summary>
public sealed record DocumentReaderOptions
{
    /// <summary>Layout regions scoring below this are dropped. <see langword="null"/> uses the detector's default.</summary>
    public float? ScoreThreshold { get; init; }

    /// <summary>The most tokens the recognizer generates for one region. <see langword="null"/> for the default (1024).</summary>
    public int? MaxTokensPerRegion { get; init; }

    /// <summary>The value a <see langword="null"/> <see cref="MaxTokensPerRegion"/> resolves to.</summary>
    internal const int DefaultMaxTokensPerRegion = 1024;

    /// <summary>Pixels added around a region's box before it is cropped and read (a tight box can cut the first and last glyphs). <see langword="null"/> for the default (4).</summary>
    public int? Padding { get; init; }

    /// <summary>The value a <see langword="null"/> <see cref="Padding"/> resolves to.</summary>
    internal const int DefaultPadding = 4;

    /// <summary>Layout labels that are not read (pictures have no text to recognize).</summary>
    public IReadOnlySet<string> SkippedLabels { get; init; } = new HashSet<string>(["image", "chart", "seal"], StringComparer.Ordinal);

    /// <summary>
    /// The recognition mode (<see cref="TextRecognitionOptions.Mode"/>) per layout label, for labels that need another than the default, e.g. <c>table</c> to <c>table</c>
    /// and <c>formula</c> to <c>formula</c>. A label whose mode the recognizer does not list is read with its default mode.
    /// </summary>
    public IReadOnlyDictionary<string, string> ModeByLabel { get; init; } = new Dictionary<string, string>(StringComparer.Ordinal) { ["table"] = "table", ["formula"] = "formula" };
}
