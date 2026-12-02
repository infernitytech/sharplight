using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>How <see cref="PackageRebuilder"/> rebuilds a package's graphs.</summary>
public sealed class PackageRebuildOptions
{
    /// <summary>KV cache element type of the rebuilt graphs, or <see langword="null"/> (default) for the one the package was built with.</summary>
    public DataType? KvCacheType { get; set; }

    /// <summary>Context length the graphs are rebuilt for; 0 (default) for the one the package was built for.</summary>
    public int ContextLength { get; set; }

    /// <summary>Run the device-independent graph optimization on the rebuilt graphs before saving (default true).</summary>
    public bool OptimizeGraphs { get; set; } = true;

    /// <summary>
    /// Store the package's precompiled artifact sets with the result (default true). Code entries are content addressed (a kernel the
    /// rebuilt graphs no longer use is never asked for) and the driver validates pipeline caches, so they stay valid; precompile the
    /// result for the kernels that changed.
    /// </summary>
    public bool KeepArtifacts { get; set; } = true;

    /// <summary>Receives progress messages, or <see langword="null"/>.</summary>
    public Action<string>? Log { get; set; }
}
