using Microsoft.Extensions.DependencyInjection;
using Sharplight.Models;

namespace Sharplight.Studio.Services.Compatibility;

/// <summary>
/// The engine importers' inspection (<see cref="ModelImporterCatalog.Inspect(ModelInspectionSource)"/>) for the app's checks that run without a host
/// (the library listing, the Hub's compatibility badges): a catalog of the importers <c>services.AddSharplightImporters()</c> registers, built once.
/// </summary>
internal static class ModelInspections
{
    private static readonly Lazy<ModelImporterCatalog> s_catalog = new(()
        => new ServiceCollection().AddSharplightImporters().BuildServiceProvider().GetRequiredService<ModelImporterCatalog>());

    /// <summary>The catalog of every importer the engine ships.</summary>
    public static ModelImporterCatalog Catalog => s_catalog.Value;

    /// <summary>Inspects a model file or folder on disk; null when no importer recognizes it.</summary>
    /// <param name="path">The file or folder.</param>
    public static ModelInspection? Inspect(string path) => Catalog.Inspect(path);

    /// <summary>Inspects files (or their first bytes) read before a download; null when no importer recognizes them.</summary>
    /// <param name="files">File name → contents or first bytes.</param>
    public static ModelInspection? Inspect(IReadOnlyDictionary<string, ReadOnlyMemory<byte>> files) => Catalog.Inspect(ModelInspectionSource.FromFiles(files));

    /// <summary>Inspects with the importer of one format only (<paramref name="format"/>), e.g. to ask the Hugging Face importer about a folder another importer claims.</summary>
    /// <param name="format">The importer's format id (<see cref="ModelFormats"/>).</param>
    /// <param name="source">What to inspect.</param>
    public static ModelInspection? InspectAs(string format, ModelInspectionSource source)
        => Catalog.Importers.FirstOrDefault(importer => importer.Format == format)?.Inspect(source);
}
