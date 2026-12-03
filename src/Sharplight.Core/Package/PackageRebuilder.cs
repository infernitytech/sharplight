using System.Diagnostics;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Package;

/// <summary>
/// Rebuilds the graphs of an existing package with this engine's architecture adapters from the package's stored weights and canonical
/// metadata (the registered architecture adapters), and writes the result, in place or as a new package: graph corrections of a newer
/// Sharplight reach a package without its original source file, and the KV cache type or context length can be changed. Weights and
/// attachments are carried over unchanged; precompiled artifact sets are kept unless <see cref="PackageWriteOptions.KeepArtifacts"/> is off.
/// </summary>
internal static class PackageRebuilder
{
    /// <summary>Rebuilds <paramref name="path"/> and writes the result.</summary>
    /// <param name="loader">The model loader whose registered architectures rebuild the graphs.</param>
    /// <param name="path">The existing package.</param>
    /// <param name="destinationPath">
    /// The package to write (replaced atomically), or <see langword="null"/> (or <paramref name="path"/> itself) to replace the input package in
    /// place; the input is only replaced after the new package was written completely.
    /// </param>
    /// <param name="options">Options, or <see langword="null"/> for the defaults.</param>
    /// <param name="progress">Receives messages, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels before the write and between weights.</param>
    /// <exception cref="FileNotFoundException">The package does not exist.</exception>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    /// <exception cref="NotSupportedException">The package cannot be rebuilt (built from format-specific data packages do not store, such as an ONNX graph, or no adapter builds its architecture).</exception>
    public static PackageRebuildResult Rebuild(ModelLoader loader, string path, string? destinationPath, PackageBuildOptions? options, IProgress<PackageProgress>? progress,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var log = PackageProgress.Log(progress);
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentException.ThrowIfNullOrEmpty(path);
        options ??= new PackageBuildOptions();
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Package '{path}' does not exist.", path);
        }

        bool inPlace = destinationPath is null || Path.GetFullPath(destinationPath) == Path.GetFullPath(path);
        var file = new PackageFile(path);
        try
        {
            var stopwatch = Stopwatch.StartNew();
            var previous = file.Definition.BuildRecord;
            var adapterOptions = new AdapterOptions
            {
                KvCacheType = options.KvCacheType ?? Tensors.DataType.F16,
                RequireKvCacheType = options.KvCacheType is not null,
                ContextLength = options.ContextLength,
                OptimizeGraphs = options.OptimizeGraphs,
            };
            var rebuilt = GraphOptimizer.PrepareForLoad(loader.Architectures.Rebuild(file.Definition, adapterOptions), options.OptimizeGraphs, log);
            var rebuildTime = stopwatch.Elapsed;
            var artifacts = ReadArtifacts(path, file.ArtifactSets.Count, options, log);
            stopwatch.Restart();
            var finalPath = inPlace ? path : destinationPath!;
            if (inPlace)
            {
                // Save reads the weights from the open mapping: write a sibling temporary package, close the mapping and move it over the input.
                var temporary = path + ".rebuilt";
                try
                {
                    ModelPackage.Save(temporary, rebuilt, artifacts, progress, cancellationToken);
                    file.Dispose();
                    File.Move(temporary, path, overwrite: true);
                }
                catch
                {
                    File.Delete(temporary);
                    throw;
                }
            }
            else
            {
                ModelPackage.Save(destinationPath!, rebuilt, artifacts, progress, cancellationToken);
            }

            return new PackageRebuildResult(finalPath, rebuilt.Graphs.Count, previous, rebuilt.BuildRecord!, artifacts.Count,
                new FileInfo(finalPath).Length, rebuildTime, stopwatch.Elapsed);
        }
        finally
        {
            file.Dispose();
        }
    }

    /// <summary>The package's artifact sets, read into memory so they survive closing the mapping, unless dropped.</summary>
    private static IReadOnlyList<ArtifactSet> ReadArtifacts(string path, int stored, PackageWriteOptions options, Action<string>? log)
    {
        if (stored == 0)
        {
            return [];
        }

        if (!options.KeepArtifacts)
        {
            log?.Invoke($"Dropping the {stored} artifact set(s) of the package.");
            return [];
        }

        return ModelPackage.ReadArtifactSets(path);
    }
}
