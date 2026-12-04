namespace Sharplight.Package;

/// <summary>How <see cref="PackageTools.Convert(string, string, ConversionOptions?, IEnumerable{KeyValuePair{string, string}}?, IProgress{PackageProgress}?, CancellationToken)"/> builds the model before it is written as a package.</summary>
public sealed class ConversionOptions : PackageBuildOptions
{
    /// <summary>What converting a package source does with its stored graphs (default <see cref="Models.PackageGraphs.Auto"/>).</summary>
    public Models.PackageGraphs PackageGraphs { get; set; } = Models.PackageGraphs.Auto;

    /// <summary>
    /// Whether the separate models that belong to the source (<see cref="Models.ModelImporterCatalog.FindPairedModels"/>: the talker and token2wav of a
    /// Qwen2.5-Omni folder, the TTS and token2wav set beside a MiniCPM-o text GGUF) are converted too, each into its own package beside the destination
    /// (<see cref="ModelPackageImporter.PairedPackagePath"/>), so the package speaks like its source (#1503). Off by default: callers that move the
    /// destination afterwards must move the paired packages with it.
    /// </summary>
    public bool PairedModels { get; set; }
}
