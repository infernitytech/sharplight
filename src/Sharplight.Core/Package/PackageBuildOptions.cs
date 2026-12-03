using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>
/// How <see cref="PackageTools"/> builds graphs before it writes a package: the options of
/// <see cref="PackageTools.Rebuild"/>, and the base of <see cref="ConversionOptions"/>.
/// </summary>
public class PackageBuildOptions : PackageWriteOptions
{
    /// <summary>
    /// KV cache element type built into language-model graphs, or <see langword="null"/> (default): f16 for a new build, the type a package
    /// was built with for a package source (whose graphs are rebuilt only when a type is set and differs). A load can still override it.
    /// </summary>
    public DataType? KvCacheType { get; set; }

    /// <summary>Context length language-model graphs are built for; 0 (default) uses the model's own (or the one the package was built for).</summary>
    public int ContextLength { get; set; }

    /// <summary>Run the device-independent graph optimization before saving (default true), so loading the package skips it.</summary>
    public bool OptimizeGraphs { get; set; } = true;
}
