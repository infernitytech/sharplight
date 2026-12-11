using System.Reflection;
using Sharplight.Tensors;

namespace Sharplight.Models;

/// <summary>
/// What a definition was built from and with: the sources (canonical metadata and the names of their weights in the definition), the
/// adapter options that shape graphs and states, and the engine that built it. <see cref="ModelLoader.Build"/> records it on
/// every definition an adapter builds; packages store it (BILD section), so a newer engine can rebuild a package's graphs from its
/// stored weights and metadata (<see cref="PackageGraphs"/>), e.g. with another KV cache type or with graph corrections made since.
/// Immutable.
/// </summary>
public sealed class ModelBuildRecord
{
    /// <summary>
    /// The builder revision of this engine: raised when a graph correction must reach packages that were built before it. A package
    /// whose <see cref="BuilderRevision"/> is lower is rebuilt at load under <see cref="PackageGraphs.Auto"/> when it can be.
    /// </summary>
    public const int CurrentBuilderRevision = 1;

    /// <summary>The engine version that built the definition (informational version of Sharplight.Core), or the empty string when unknown.</summary>
    public string EngineVersion { get; init; } = "";

    /// <summary>The <see cref="CurrentBuilderRevision"/> of the engine that built the definition; 0 for definitions without a record.</summary>
    public int BuilderRevision { get; init; }

    /// <summary>
    /// The sources, the primary one first (<see cref="ModelBuildSource.Role"/> empty), then the auxiliary ones by role. Empty when the
    /// definition cannot be rebuilt from what a package stores (see <see cref="NotRebuildableReason"/>).
    /// </summary>
    public IReadOnlyList<ModelBuildSource> Sources { get; init; } = [];

    /// <summary>Why the definition cannot be rebuilt from its stored weights and metadata (e.g. it was translated from an ONNX graph), or <see langword="null"/>.</summary>
    public string? NotRebuildableReason { get; init; }

    /// <summary>The KV cache type the definition was built with (<see cref="AdapterOptions.KvCacheType"/>).</summary>
    public DataType KvCacheType { get; init; } = DataType.F16;

    /// <summary>The context length the definition was built for (<see cref="AdapterOptions.ContextLength"/>; 0 = the model's maximum).</summary>
    public int ContextLength { get; init; }

    /// <summary>The recurrent state type the definition was built with (<see cref="AdapterOptions.RecurrentStateType"/>).</summary>
    public DataType RecurrentStateType { get; init; } = DataType.F32;

    /// <summary>
    /// The convolution window type the definition was built with when it differs from <see cref="RecurrentStateType"/>
    /// (<see cref="AdapterOptions.ConvWindowType"/>), or <see langword="null"/>.
    /// </summary>
    public DataType? ConvWindowType { get; init; }

    /// <summary>Whether auxiliary graphs were built (<see cref="AdapterOptions.IncludeAuxiliaryGraphs"/>).</summary>
    public bool IncludeAuxiliaryGraphs { get; init; } = true;

    /// <summary>The embedding pooling the definition was built with (<see cref="AdapterOptions.EmbeddingPooling"/>), or <see langword="null"/>.</summary>
    public string? EmbeddingPooling { get; init; }

    /// <summary>The embedding normalization the definition was built with (<see cref="AdapterOptions.EmbeddingNormalize"/>), or <see langword="null"/>.</summary>
    public bool? EmbeddingNormalize { get; init; }

    /// <summary>The fixed sizes the definition was built with (<see cref="AdapterOptions.Dimensions"/>).</summary>
    public IReadOnlyDictionary<string, long> Dimensions { get; init; } = new Dictionary<string, long>();

    /// <summary>Whether the definition can be rebuilt from the record (it has sources and no <see cref="NotRebuildableReason"/>).</summary>
    public bool IsRebuildable => NotRebuildableReason is null && Sources.Count > 0;

    /// <summary>The engine version written into new records.</summary>
    public static string CurrentEngineVersion { get; } =
        typeof(ModelBuildRecord).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "";

    /// <summary>The adapter options of the record: what the definition was built with.</summary>
    public AdapterOptions ToAdapterOptions() => new()
    {
        KvCacheType = KvCacheType,
        ContextLength = ContextLength,
        RecurrentStateType = RecurrentStateType,
        ConvWindowType = ConvWindowType,
        IncludeAuxiliaryGraphs = IncludeAuxiliaryGraphs,
        EmbeddingPooling = EmbeddingPooling,
        EmbeddingNormalize = EmbeddingNormalize,
        Dimensions = Dimensions,
    };
}
