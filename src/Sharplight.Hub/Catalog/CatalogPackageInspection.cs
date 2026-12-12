namespace Sharplight.Hub.Catalog;

/// <summary>What a built <c>.slm</c> says about itself, as the package manifest of a catalog variant needs it (<see cref="CatalogPackageInspector.Inspect(string, IEnumerable{string})"/>).</summary>
/// <param name="Name">Model name.</param>
/// <param name="Kind">Engine model kind from the description.</param>
/// <param name="Architecture">Architecture, or <see langword="null"/>.</param>
/// <param name="ContextLength">Maximum context length, or <see langword="null"/>.</param>
/// <param name="Parameters">Number of weight elements.</param>
/// <param name="WeightBytes">Weight bytes.</param>
/// <param name="FormatVersion">Container version.</param>
/// <param name="HasChatTemplate">Whether a chat template is embedded.</param>
public sealed record CatalogPackageInspection(string Name, string Kind, string? Architecture, int? ContextLength, long Parameters, long WeightBytes, int FormatVersion, bool HasChatTemplate)
{
    /// <summary>Weight bytes per engine weight type (lower case), largest first.</summary>
    public IReadOnlyList<KeyValuePair<string, long>> WeightTypes { get; init; } = [];

    /// <summary>Context memory of the decode graph, or <see langword="null"/> for models without one (encoders, diffusion, ...).</summary>
    public PackageContextMemory? Context { get; init; }

    /// <summary>
    /// The packed-graph activations of a text embedder or reranker (#2722), or <see langword="null"/> for other models: the manifest's overhead of such a
    /// package counts a pass of its longest input.
    /// </summary>
    public PackageEncoderMemory? Encoder { get; init; }

    /// <summary>
    /// The length of the vectors a text embedder returns (the last dimension of its <c>embed</c> graph's <c>embeddings</c> output, what
    /// <c>ITextEmbedder.Dimensions</c> reports: the full width of a Matryoshka model, before a caller's cut), or <see langword="null"/> for other models
    /// (#2971). Written to the manifest's <see cref="Sharplight.ModelFeed.PackageModel.EmbeddingDimensions"/>.
    /// </summary>
    public int? EmbeddingDimensions { get; init; }

    /// <summary>
    /// The media towers' workspace of a multimodal chat model (#2758), or <see langword="null"/> for models whose decoder takes no media rows: the manifest's
    /// overhead counts it once beside the decoder's activations.
    /// </summary>
    public PackageMediaMemory? Media { get; init; }

    /// <summary>The routed experts of the decode graph, or <see langword="null"/> for models without (dense models, models without a decode graph).</summary>
    public PackageExpertMemory? Experts { get; init; }

    /// <summary>
    /// Whether the package carries a vision tower (a <c>vision_encode</c> graph), or <see langword="null"/> when not inspected. A chat package
    /// without one does not get the <c>vision</c> capability even when its catalog entry has the tag: the entry describes the model, a
    /// package built from a source without the tower (a text-only GGUF without its mmproj, safetensors whose tower the importer drops) cannot
    /// take images (#2080).
    /// </summary>
    public bool? HasVisionTower { get; init; }

    /// <summary>
    /// Whether the package carries a chat audio tower (an <c>audio_encode</c> graph), or <see langword="null"/> when not inspected; as
    /// <see cref="HasVisionTower"/> for the <c>audio</c> capability (#2154).
    /// </summary>
    public bool? HasAudioTower { get; init; }
}
