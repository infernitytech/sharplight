using System.Text.Json.Serialization;

namespace Sharplight.Models;

/// <summary>
/// What loading a prebuilt definition (an <c>.slm</c> package) does with its stored graphs (<see cref="AdapterOptions.PackageGraphs"/>).
/// A rebuild runs the architecture adapter again on the package's stored weights and canonical metadata (<see cref="ModelBuildRecord"/>).
/// In JSON (hosting files) the names, case-insensitive: <c>auto</c>, <c>stored</c>, <c>rebuild</c>.
/// </summary>
[JsonConverter(typeof(JsonStringEnumConverter<PackageGraphs>))]
public enum PackageGraphs
{
    /// <summary>
    /// Use the stored graphs unless they cannot honour the load: an explicitly requested KV cache type (<see cref="AdapterOptions.RequireKvCacheType"/>;
    /// except f16, the default every front end sends, which keeps the smaller caches a package was built with) or a context length on the other
    /// side of a context-dependent choice of the graphs (long RoPE factors) is rebuilt, and fails when the package cannot be rebuilt. Packages built by an older builder revision (<see cref="ModelBuildRecord.CurrentBuilderRevision"/>) are
    /// rebuilt when they can be, else used as stored.
    /// </summary>
    Auto,

    /// <summary>Always use the stored graphs; requests they cannot honour are logged and ignored.</summary>
    Stored,

    /// <summary>Always rebuild; fails when the package cannot be rebuilt.</summary>
    Rebuild,
}
