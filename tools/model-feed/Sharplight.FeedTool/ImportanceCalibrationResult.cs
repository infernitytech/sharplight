namespace Sharplight.FeedTool;

/// <summary>
/// An importance matrix a feed build computed (<see cref="FeedCalibration.Collect"/>) and what the manifest records about it
/// (<c>provenance.converter.options</c>, the verification summary).
/// </summary>
internal sealed record ImportanceCalibrationResult
{
    /// <summary>File name of the calibration text.</summary>
    public required string Text { get; init; }

    /// <summary>SHA-256 of the calibration text's bytes (lower-case hex).</summary>
    public required string Sha256 { get; init; }

    /// <summary>Chunks the statistics were collected over.</summary>
    public required int Chunks { get; init; }

    /// <summary>Tokens per chunk.</summary>
    public required int Chunk { get; init; }

    /// <summary>The device the calibration pass ran on (<c>cpu:0</c>, <c>cuda:0</c>).</summary>
    public required string Device { get; init; }

    /// <summary>The importance matrix by canonical weight name (<see cref="Sharplight.Package.PackageQuantizeOptions.Importance"/>).</summary>
    public required IReadOnlyDictionary<string, float[]> Importance { get; init; }

    /// <summary>The text for the verification summary, e.g. <c>importance matrix from calibration.txt, 128 x 512 tokens</c>.</summary>
    public string Describe() => $"importance matrix from {Text}, {Chunks} x {Chunk} tokens";
}
