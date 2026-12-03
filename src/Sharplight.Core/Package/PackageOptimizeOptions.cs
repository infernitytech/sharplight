using Sharplight.Graph.Optimization;

namespace Sharplight.Package;

/// <summary>How <see cref="PackageTools.Optimize"/> optimizes a package.</summary>
public sealed class PackageOptimizeOptions : PackageWriteOptions
{
    /// <summary>The pipeline to run; <see langword="null"/> runs <see cref="GraphOptimizer.Default"/>.</summary>
    public GraphOptimizer? Optimizer { get; set; }

    /// <summary>Optimize even when the package already carries the pipeline's id (default false: such a package is left as it is).</summary>
    public bool Force { get; set; }
}
