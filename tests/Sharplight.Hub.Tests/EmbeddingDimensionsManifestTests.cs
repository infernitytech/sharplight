using System.Text.Json;
using Sharplight.CatalogTool;
using Sharplight.FeedTool;
using Sharplight.Graph;
using Sharplight.Hub.Catalog;
using Sharplight.ModelFeed;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Hub.Tests;

/// <summary>
/// The manifest of a text embedder carries the length of its vectors (<c>model.embeddingDimensions</c>, #2971): the width of its <c>embed</c>
/// graph's <c>embeddings</c> output, as the engine's embedder reports it, so hosts know a set's vector length without the package file.
/// </summary>
public sealed class EmbeddingDimensionsManifestTests
{
    private static readonly string s_root = CatalogPaths.FindRepositoryRoot(AppContext.BaseDirectory);

    private static VerifiedCatalog Catalog() => VerifiedCatalogSerializer.Parse(File.ReadAllText(Path.Combine(s_root, CatalogPaths.Catalog)));

    private static FeedDefinition Definition() =>
        JsonSerializer.Deserialize(File.ReadAllBytes(Path.Combine(s_root, FeedToolPaths.Models)), FeedToolJsonContext.Default.FeedDefinition)!;

    // A packed-sequence graph with a pooled output of the given width (its last dimension).
    private static ComputeGraph Graph(string name, string output, int width)
    {
        var builder = new GraphBuilder(name, _ => null);
        var x = builder.Input("x", InputRole.Other, DataType.F32, new Shape([Dim.Sym(WellKnown.SequenceSymbol), width]));
        builder.Output(output, x);
        return builder.Build();
    }

    private static ModelDefinition Definition(params ComputeGraph[] graphs) => new()
    {
        Architecture = "bert",
        Weights = new Dictionary<string, WeightInfo>(),
        Graphs = graphs.ToDictionary(graph => graph.Name),
    };

    [Fact]
    public void EmbeddingWidth_IsTheEmbedGraphsOutputWidth()
    {
        Assert.Equal(384, CatalogPackageInspector.EmbeddingWidth(Definition(Graph(WellKnown.EmbedGraph, WellKnown.EmbeddingsOutput, 384))));

        // A sparse-only model (SPLADE) or a reranker has no dense vectors.
        Assert.Null(CatalogPackageInspector.EmbeddingWidth(Definition(Graph(WellKnown.SparseEmbedGraph, WellKnown.SparseEmbeddingsOutput, 30_522))));
        Assert.Null(CatalogPackageInspector.EmbeddingWidth(Definition(Graph(WellKnown.ClassifyGraph, "logits", 1))));
    }

    [Fact]
    public void FeedManifestOfAnEmbedder_CarriesItsWidth_AndTheHostsManifestToo()
    {
        var plan = Definition().Plans(Catalog()).Single(candidate => candidate.PackageId == "multilingual-e5-small.f32");
        var file = new PackageFile { Name = "multilingual-e5-small.f32.1.0.1.slm", Role = PackageFileRoles.Package, Size = 483_462_244, Sha256 = new string('a', 64) };
        var inspection = new CatalogPackageInspection("multilingual-e5-small", "embeddings", "bert", 512, 117_505_920, 470_000_000, 3, false) { EmbeddingDimensions = 384 };

        var manifest = ManifestFactory.Create(plan, inspection, file, "1.0.1", null, "0.6.1-alpha.12", null, DateTimeOffset.UnixEpoch);
        Assert.Equal([PackageTasks.Embedding], manifest.Model!.Tasks);
        Assert.Equal(384, manifest.Model.EmbeddingDimensions);
        Assert.Equal(384, FeedJson.ReadManifest(FeedJson.Write(manifest)).Model!.EmbeddingDimensions);

        var options = new CatalogManifestOptions
        {
            Id = "catalog.multilingual-e5-small",
            Version = "1.0.0",
            Packager = new PackagePackager { Name = "Host" },
            Tool = "host",
            EngineVersion = "0.6.1-alpha.12",
            Built = DateTimeOffset.UnixEpoch,
        };
        var host = CatalogManifestFactory.Create(CatalogInstallPlan.For(plan.Entry, plan.Variant), inspection, file, options);
        Assert.Equal(384, host.Model!.EmbeddingDimensions);

        // Without a measured width (not an embedder) the manifest has none.
        Assert.Null(ManifestFactory.Create(plan, inspection with { EmbeddingDimensions = null }, file, "1.0.1", null, "0.6.1-alpha.12", null, DateTimeOffset.UnixEpoch).Model!.EmbeddingDimensions);
    }

    /// <summary>
    /// The published multilingual-e5-small package (<c>SHARPLIGHT_E5_SMALL_SLM</c>, else <c>~/models/slm/multilingual-e5-small.f32.slm</c>):
    /// inspected as an embedder it returns 384-wide vectors; without the task (no kind in the package) it is not measured as one.
    /// </summary>
    [Fact]
    public void Inspector_ReadsTheWidthOfAPublishedEmbedderPackage()
    {
        var path = Environment.GetEnvironmentVariable("SHARPLIGHT_E5_SMALL_SLM") is { Length: > 0 } set
            ? set
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "slm", "multilingual-e5-small.f32.slm");
        Assert.SkipUnless(File.Exists(path), $"Package not found: {path}");
        var inspection = CatalogPackageInspector.Inspect(path, [PackageTasks.Embedding]);
        Assert.Equal(384, inspection.EmbeddingDimensions);
    }
}
