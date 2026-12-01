using Microsoft.Extensions.DependencyInjection;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Loaders;

/// <summary>
/// Rough footprints from file sizes, for models whose exact size is only known once loaded: the weights plus a quarter for activations
/// and state plus a fixed margin.
/// </summary>
internal static class FileFootprint
{
    private const double OverheadFactor = 1.25;
    private const long OverheadBytes = 256L << 20;

    /// <summary>The estimated device bytes of the model at <paramref name="path"/> with its auxiliary files.</summary>
    public static long Estimate(string path, IEnumerable<string> auxiliary)
    {
        long bytes = (long)(Bytes(path) * OverheadFactor) + OverheadBytes;
        foreach (var file in auxiliary)
        {
            bytes += Bytes(file);
        }

        return bytes;
    }

    /// <summary>
    /// The footprint of a model as <see cref="Estimate"/> gives it for its complete files, where the files may hold only their start: the
    /// weights an importer lists, else the files' sizes.
    /// </summary>
    public static ModelFootprint EstimateFootprint(HostedModelLoadContext context, CancellationToken cancellationToken)
    {
        if (context.Sources is { } sources)
        {
            return Of(WeightBytes(sources.Primary), sources.Auxiliary.Values.Sum(WeightBytes));
        }

        var settings = context.Settings;
        var importers = context.Services.GetService<ModelLoader>()?.Importers;
        long weights = WeightBytes(importers, settings.Path, cancellationToken);
        long auxiliary = settings.Auxiliary.Values.Sum(path => WeightBytes(importers, path, cancellationToken));
        return Of(weights, auxiliary);
    }

    private static ModelFootprint Of(long weights, long auxiliary)
        => new(weights + auxiliary, 0, (long)(weights * (OverheadFactor - 1)) + OverheadBytes);

    private static long WeightBytes(ModelSource source) => source.Weights.Values.Sum(weight => weight.ByteSize);

    private static long WeightBytes(ModelImporterCatalog? importers, string path, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (importers is null || !importers.TryFind(path, out var importer))
        {
            return Bytes(path);
        }

        var source = importer.OpenHeader(path);
        try
        {
            // Formats may store a model without a source weight table (packages): their files are complete.
            return source.Weights.Count > 0 ? WeightBytes(source) : Bytes(path);
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    /// <summary>Size of a file, or of every file under a directory; 0 when it does not exist.</summary>
    public static long Bytes(string path)
    {
        if (File.Exists(path))
        {
            return new FileInfo(path).Length;
        }

        return Directory.Exists(path)
            ? new DirectoryInfo(path).EnumerateFiles("*", SearchOption.AllDirectories).Sum(file => file.Length)
            : 0;
    }
}
