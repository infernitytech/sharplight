namespace Sharplight.Package;

/// <summary>The result of <see cref="PackageQuantizer.Quantize"/>.</summary>
/// <param name="PackagePath">The package that was written (with <see cref="PackageQuantizeOptions.DryRun"/>, the unchanged input).</param>
/// <param name="Weights">What happened to every weight of the package, by name.</param>
/// <param name="BytesBefore">Weight bytes of the input package.</param>
/// <param name="BytesAfter">Weight bytes of the result.</param>
/// <param name="ArtifactSets">The number of artifact sets the written package holds.</param>
/// <param name="PackageBytes">Size of the written package in bytes (0 for a dry run).</param>
/// <param name="Elapsed">Wall time of converting and writing.</param>
public sealed record PackageQuantizeResult(
    string PackagePath,
    IReadOnlyList<WeightQuantizeDecision> Weights,
    long BytesBefore,
    long BytesAfter,
    int ArtifactSets,
    long PackageBytes,
    TimeSpan Elapsed)
{
    /// <summary>The weights that were converted.</summary>
    public IEnumerable<WeightQuantizeDecision> Converted => Weights.Where(w => w.Converted);
}
