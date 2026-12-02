using System.Diagnostics;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Package;

/// <summary>
/// Rebuilds the graphs of an existing package with this engine's architecture adapters from the package's stored weights and canonical
/// metadata (<see cref="ArchitectureCatalog.Rebuild"/>), and writes the result, in place or as a new package: graph corrections of a newer
/// Sharplight reach a package without its original source file, and the KV cache type or context length can be changed. Weights and
/// attachments are carried over unchanged; precompiled artifact sets are kept unless <see cref="PackageRebuildOptions.KeepArtifacts"/> is off.
/// </summary>
public static class PackageRebuilder
{
    /// <summary>Rebuilds <paramref name="path"/> and writes the result.</summary>
    /// <param name="loader">The model loader whose registered architectures rebuild the graphs.</param>
    /// <param name="path">The existing package.</param>
    /// <param name="destinationPath">
    /// The package to write (replaced atomically), or <see langword="null"/> (or <paramref name="path"/> itself) to replace the input package in
    /// place; the input is only replaced after the new package was written completely.
    /// </param>
    /// <param name="options">Options, or <see langword="null"/> for the defaults.</param>
    /// <exception cref="FileNotFoundException">The package does not exist.</exception>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    /// <exception cref="NotSupportedException">The package cannot be rebuilt (see <see cref="ArchitectureCatalog.Rebuild"/>).</exception>
    public static PackageRebuildResult Rebuild(ModelLoader loader, string path, string? destinationPath = null, PackageRebuildOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentException.ThrowIfNullOrEmpty(path);
        options ??= new PackageRebuildOptions();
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
            var rebuilt = GraphOptimizer.PrepareForLoad(loader.Architectures.Rebuild(file.Definition, adapterOptions), options.OptimizeGraphs, options.Log);
            var rebuildTime = stopwatch.Elapsed;
            options.Log?.Invoke($"Rebuilt {rebuilt.Graphs.Count} graph(s) of {rebuilt.Name} [{rebuildTime.TotalMilliseconds:F0} ms]");
            var artifacts = ReadArtifacts(path, file.ArtifactSets.Count, options);
            stopwatch.Restart();
            var finalPath = inPlace ? path : destinationPath!;
            if (inPlace)
            {
                // Save reads the weights from the open mapping: write a sibling temporary package, close the mapping and move it over the input.
                var temporary = path + ".rebuilt";
                try
                {
                    ModelPackage.Save(temporary, rebuilt, artifacts, options.Log);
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
                ModelPackage.Save(destinationPath!, rebuilt, artifacts, options.Log);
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
    private static IReadOnlyList<CompilationCache> ReadArtifacts(string path, int stored, PackageRebuildOptions options)
    {
        if (stored == 0)
        {
            return [];
        }

        if (!options.KeepArtifacts)
        {
            options.Log?.Invoke($"Dropping the {stored} artifact set(s) of the package.");
            return [];
        }

        return ModelPackage.ReadArtifactSets(path);
    }
}
