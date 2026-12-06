namespace Sharplight.Hub.Catalog;

/// <summary>What a built <c>.slm</c> says about itself, as the package manifest of a catalog variant needs it (<see cref="CatalogPackageInspector.Inspect"/>).</summary>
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

    /// <summary>The routed experts of the decode graph, or <see langword="null"/> for models without (dense models, models without a decode graph).</summary>
    public PackageExpertMemory? Experts { get; init; }
}
