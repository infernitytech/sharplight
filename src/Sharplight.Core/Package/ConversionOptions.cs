namespace Sharplight.Package;

/// <summary>How <see cref="PackageTools.Convert(string, string, ConversionOptions?, IEnumerable{KeyValuePair{string, string}}?, IProgress{PackageProgress}?, CancellationToken)"/> builds the model before it is written as a package.</summary>
public sealed class ConversionOptions : PackageBuildOptions
{
    /// <summary>What converting a package source does with its stored graphs (default <see cref="Models.PackageGraphs.Auto"/>).</summary>
    public Models.PackageGraphs PackageGraphs { get; set; } = Models.PackageGraphs.Auto;
}
