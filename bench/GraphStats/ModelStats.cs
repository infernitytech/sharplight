namespace Sharplight.Bench.GraphStats;

/// <summary>The result row of one model.</summary>
internal sealed class ModelStats
{
    /// <summary>The model name.</summary>
    public string Name { get; set; } = "";

    /// <summary>The path of the model.</summary>
    public string Path { get; set; } = "";

    /// <summary>The source importer (the importer's format name).</summary>
    public string Importer { get; set; } = "";

    /// <summary>The set of the model.</summary>
    public string Group { get; set; } = "";

    /// <summary>Why the model was skipped (first line of the error), or null.</summary>
    public string? Skipped { get; set; }

    /// <summary>The graph as imported, optimizer off.</summary>
    public PhaseStats? Import { get; set; }

    /// <summary>The graph after the optimizer.</summary>
    public PhaseStats? Optimized { get; set; }
}
