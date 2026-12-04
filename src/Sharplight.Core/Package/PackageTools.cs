using System.Diagnostics;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Package;

/// <summary>
/// The operations on <c>.slm</c> packages: convert a model from any registered source format (<see cref="Convert(string, string, ConversionOptions?, IEnumerable{KeyValuePair{string, string}}?, IProgress{PackageProgress}?, CancellationToken)"/>),
/// rewrite a package (<see cref="Optimize"/>, <see cref="Quantize"/>, <see cref="Rebuild"/>), precompile it for devices
/// (<see cref="PrecompileAsync"/>) and edit its artifact sets in place (<see cref="AddArtifacts"/>, <see cref="RemoveArtifactSets"/>,
/// <see cref="Strip"/>, <see cref="Compact"/>). Every operation reports to an optional <see cref="IProgress{T}"/> of
/// <see cref="PackageProgress"/> and stops on its <see cref="CancellationToken"/>, leaving the files as they were. Reading needs no service:
/// <see cref="ModelPackage.Inspect"/>, <see cref="ModelPackage.ReadArtifactSets(string)"/>, <see cref="ModelPackage.CheckArtifacts"/>.
/// Registered as a singleton by <c>services.AddPackageImporter()</c> (and every other importer or architecture registration, which add the
/// model loader it builds with); thread-safe.
/// </summary>
/// <param name="loader">Opens and builds sources (<see cref="Convert(string, string, ConversionOptions?, IEnumerable{KeyValuePair{string, string}}?, IProgress{PackageProgress}?, CancellationToken)"/>)
/// and rebuilds stored graphs (<see cref="Rebuild"/>) with the formats and architectures the host registered.</param>
public sealed class PackageTools(ModelLoader loader)
{
    /// <summary>
    /// Opens <paramref name="sourcePath"/> (plus auxiliary sources such as a vision projector), builds the model and writes it as a package;
    /// the precompiled artifact sets of a package source are kept unless <see cref="PackageWriteOptions.KeepArtifacts"/> is off.
    /// </summary>
    /// <param name="sourcePath">A model file or directory any registered importer can open (or a path an importer claims without a file of its own, such as
    /// a Qwen2.5-Omni release folder's <c>talker</c>).</param>
    /// <param name="destinationPath">The package to write; replaced atomically.</param>
    /// <param name="options">Build options, or <see langword="null"/> for the defaults.</param>
    /// <param name="auxiliary">Auxiliary files by role (e.g. <see cref="Vision.AuxiliaryRoles.Mmproj"/>), or <see langword="null"/>.</param>
    /// <param name="progress">Receives build and write messages, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels before the build and between weights; the destination is left as it was.</param>
    /// <returns>A summary of the written package.</returns>
    /// <exception cref="FileNotFoundException">The source does not exist.</exception>
    /// <exception cref="NotSupportedException">No registered importer or adapter handles the source.</exception>
    public ConversionResult Convert(string sourcePath, string destinationPath, ConversionOptions? options = null,
        IEnumerable<KeyValuePair<string, string>>? auxiliary = null, IProgress<PackageProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        if (!File.Exists(sourcePath) && !Directory.Exists(sourcePath) && !loader.Importers.TryFind(sourcePath, out _))
        {
            throw new FileNotFoundException($"Source '{sourcePath}' does not exist.", sourcePath);
        }

        cancellationToken.ThrowIfCancellationRequested();
        var stopwatch = Stopwatch.StartNew();
        var sources = loader.Open(sourcePath, auxiliary);
        return Convert(sources, destinationPath, options ?? new ConversionOptions(), stopwatch, progress, cancellationToken);
    }

    /// <summary>Converts already opened sources (<see cref="Convert(string, string, ConversionOptions?, IEnumerable{KeyValuePair{string, string}}?, IProgress{PackageProgress}?, CancellationToken)"/>). Takes ownership of <paramref name="sources"/> and disposes them.</summary>
    /// <param name="sources">The opened primary and auxiliary sources.</param>
    /// <param name="destinationPath">The package to write; replaced atomically.</param>
    /// <param name="options">Build options, or <see langword="null"/> for the defaults.</param>
    /// <param name="progress">Receives build and write messages, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels before the build and between weights; the destination is left as it was.</param>
    /// <returns>A summary of the written package.</returns>
    /// <exception cref="NotSupportedException">No registered adapter builds the source.</exception>
    public ConversionResult Convert(ModelSourceSet sources, string destinationPath, ConversionOptions? options = null, IProgress<PackageProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sources);
        return Convert(sources, destinationPath, options ?? new ConversionOptions(), Stopwatch.StartNew(), progress, cancellationToken);
    }

    /// <summary>
    /// Runs the device-independent graph optimization phase (<see cref="Graph.Optimization.GraphOptimizer"/>) over the stored definition of an
    /// existing package and writes the result, in place or as a new package: for packages converted with an older pipeline (or with the phase
    /// disabled), so loading them no longer repeats the work. Weights, states, metadata, the description and attachments are carried over;
    /// artifact sets are kept unless <see cref="PackageWriteOptions.KeepArtifacts"/> is off. A package that already carries the pipeline's id
    /// is left as it is unless <see cref="PackageOptimizeOptions.Force"/> is set.
    /// </summary>
    /// <param name="path">The existing package.</param>
    /// <param name="destinationPath">The package to write (replaced atomically), or <see langword="null"/> (or <paramref name="path"/>) to replace
    /// the input in place; the input is only replaced after the new package was written completely.</param>
    /// <param name="options">Options, or <see langword="null"/> for the defaults.</param>
    /// <param name="progress">Receives messages, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels before the write and between weights; the files are left as they were.</param>
    /// <exception cref="FileNotFoundException">The package does not exist.</exception>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    public PackageOptimizeResult Optimize(string path, string? destinationPath = null, PackageOptimizeOptions? options = null,
        IProgress<PackageProgress>? progress = null, CancellationToken cancellationToken = default)
        => PackageOptimizer.Optimize(path, destinationPath, options, progress, cancellationToken);

    /// <summary>
    /// Re-quantizes the matrix weights of an existing package (e.g. F16 / BF16 / Q8_0 → Q4_K) without going back to the model's source, in
    /// place or into a new package: only weights every graph reads as the weight operand of a product or as an embedding table change type;
    /// the graphs are rebuilt against the new types. Artifact sets are dropped unless <see cref="PackageWriteOptions.KeepArtifacts"/> is set.
    /// With <see cref="PackageQuantizeOptions.DryRun"/> it only returns the per-weight decisions.
    /// </summary>
    /// <param name="path">The existing package.</param>
    /// <param name="destinationPath">The package to write (replaced atomically), or <see langword="null"/> (or <paramref name="path"/>) to replace
    /// the input in place; the input is only replaced after the new package was written completely.</param>
    /// <param name="options">What to convert to.</param>
    /// <param name="progress">Receives messages, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels before the write and between weights; the files are left as they were.</param>
    /// <exception cref="FileNotFoundException">The package does not exist.</exception>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    /// <exception cref="NotSupportedException">The requantizer cannot encode the target type (or an override's type).</exception>
    public PackageQuantizeResult Quantize(string path, string? destinationPath, PackageQuantizeOptions options, IProgress<PackageProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        return PackageQuantizer.Quantize(path, destinationPath, options, progress, cancellationToken);
    }

    /// <summary>
    /// Rebuilds the graphs of an existing package with this engine's architecture adapters from its stored weights and canonical metadata, and
    /// writes the result, in place or as a new package: graph corrections of a newer Sharplight reach a package without its source file, and
    /// the KV cache type or context length can be changed. Weights and attachments are carried over; artifact sets are kept unless
    /// <see cref="PackageWriteOptions.KeepArtifacts"/> is off.
    /// </summary>
    /// <param name="path">The existing package.</param>
    /// <param name="destinationPath">The package to write (replaced atomically), or <see langword="null"/> (or <paramref name="path"/>) to replace
    /// the input in place; the input is only replaced after the new package was written completely.</param>
    /// <param name="options">Options (<see cref="PackageBuildOptions.KvCacheType"/> and <see cref="PackageBuildOptions.ContextLength"/> default to
    /// the package's own), or <see langword="null"/> for the defaults.</param>
    /// <param name="progress">Receives messages, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels before the write and between weights; the files are left as they were.</param>
    /// <exception cref="FileNotFoundException">The package does not exist.</exception>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    /// <exception cref="NotSupportedException">The package cannot be rebuilt (built from format-specific data packages do not store, such as an
    /// ONNX graph, or no adapter builds its architecture).</exception>
    public PackageRebuildResult Rebuild(string path, string? destinationPath = null, PackageBuildOptions? options = null, IProgress<PackageProgress>? progress = null,
        CancellationToken cancellationToken = default)
        => PackageRebuilder.Rebuild(loader, path, destinationPath, options, progress, cancellationToken);

    /// <summary>
    /// Precompiles a package for <paramref name="targets"/> through the two-stage contract of the execution providers and stores the result in
    /// the package (<see cref="AddArtifacts"/>: one crash-safe append, without rewriting the weights). Per device, the portable stage
    /// (<see cref="IExecutionProvider.CompilePortableAsync"/>, e.g. SPIR-V) generates the model's code for the device's profile and the
    /// device-specific stage (<see cref="IExecutionProvider.CompileDeviceSpecificAsync"/>, e.g. pipeline binaries) has the driver compile it;
    /// devices with the same profile share one portable set, devices of the same model and driver one device set. Providers without
    /// precompilable code (the CPU) produce empty sets. Graphs are compiled the way loads compile them (<see cref="PrecompileOptions"/>), so the
    /// stored code is what a later load asks for. Targets that cannot run (unavailable provider, unsupported profile) and targets that fail (a
    /// driver or compiler error) are reported in <see cref="PackagePrecompileResult.Skipped"/> (failures with <see cref="SkippedProvider.Failed"/>)
    /// instead of throwing.
    /// </summary>
    /// <remarks>
    /// Appending is safe for readers that have the package open (existing bytes are never modified, the header switches to the new section
    /// table last), but hosts that keep models resident should precompile only models that are not (Sharplight Studio does). A failure or a
    /// cancellation before the switch leaves the file exactly as it was.
    /// </remarks>
    /// <param name="packagePath">The package to compile and update.</param>
    /// <param name="targets">What to compile for (<see cref="PrecompileTarget.AllDevices"/>, <see cref="PrecompileTarget.Device"/>,
    /// <see cref="PrecompileTarget.Profile"/>), in order.</param>
    /// <param name="options">How to compile, or <see langword="null"/> for the defaults.</param>
    /// <param name="progress">Receives a <see cref="PrecompileProgress"/> per stage of each provider, device and profile (with kernel counts) and
    /// plain messages (stored sets, failure details), or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels between kernels; nothing is written then.</param>
    /// <returns>What was produced and stored.</returns>
    /// <exception cref="MissingSymbolBoundException">A non-LLM graph has a symbolic dimension without a bound.</exception>
    public Task<PackagePrecompileResult> PrecompileAsync(string packagePath, IEnumerable<PrecompileTarget> targets, PrecompileOptions? options = null,
        IProgress<PackageProgress>? progress = null, CancellationToken cancellationToken = default)
        => PackagePrecompiler.PrecompileAsync(packagePath, targets, options, progress, cancellationToken);

    /// <summary>
    /// Appends artifact sets to an existing package without rewriting anything else; a stored set with the same descriptor is replaced (its
    /// bytes become dead space, see <see cref="Compact"/>) and retired sections (version 1 kernel sets) leave the section table. Safe while the
    /// package is open for reading in this or another process: existing bytes are never modified except the header's table pointer, which is
    /// switched last. The package is written as <see cref="ModelPackage.Version"/> afterwards.
    /// </summary>
    /// <remarks>
    /// Crash-safe: the new sets and section table are appended and flushed to disk before the 64-byte header (within the first disk sector,
    /// written in one call) switches to the new table, so an interruption leaves a package that opens with its old or its new content, never a
    /// mix. When the write fails with an exception the file is truncated back to its original length.
    /// </remarks>
    /// <param name="path">The existing package.</param>
    /// <param name="artifacts">Sets to store (e.g. <see cref="CompilationArtifacts.Export"/>); sets without entries are skipped.</param>
    /// <param name="progress">Receives a message per stored set, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels before the write.</param>
    /// <returns>The ids (section names) of the stored sets.</returns>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    public IReadOnlyList<string> AddArtifacts(string path, IEnumerable<ArtifactSet> artifacts, IProgress<PackageProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(artifacts);
        cancellationToken.ThrowIfCancellationRequested();
        var ids = ModelPackage.AddArtifacts(path, artifacts);
        foreach (var id in ids)
        {
            progress?.Report(new PackageProgress($"Stored {id}"));
        }

        return ids;
    }

    /// <summary>
    /// Removes the artifact sets <paramref name="remove"/> selects by rewriting only the section table; the removed bytes become dead space
    /// (<see cref="Compact"/>). E.g. the stale sets of <see cref="ArtifactCompatibility.StaleModelSets"/> (<c>sharplight-convert prune</c>).
    /// Safe while the package is open for reading.
    /// </summary>
    /// <param name="path">The existing package.</param>
    /// <param name="remove">Gets a set's id (section name, <see cref="ArtifactSetInfo.Id"/>) and descriptor (for a set this version cannot decode,
    /// what its id names: <see cref="UnreadableArtifactSetInfo.Descriptor"/>); true removes it.</param>
    /// <param name="progress">Receives the number of removed sets, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels before the write.</param>
    /// <returns>The number of sets removed.</returns>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    public int RemoveArtifactSets(string path, Func<string, IReadOnlyDictionary<string, string>, bool> remove, IProgress<PackageProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(remove);
        cancellationToken.ThrowIfCancellationRequested();
        int removed = ModelPackage.RemoveArtifactSets(path, remove);
        progress?.Report(new PackageProgress($"Removed {removed} artifact set(s)"));
        return removed;
    }

    /// <summary>Removes the artifact sets of a provider and / or tier, like <see cref="RemoveArtifactSets"/>.</summary>
    /// <param name="path">The existing package.</param>
    /// <param name="provider">Only sets of this provider, or <see langword="null"/> for every provider.</param>
    /// <param name="tier">Only sets of this tier (<see cref="ArtifactTiers"/>), or <see langword="null"/> for every tier.</param>
    /// <param name="progress">Receives the number of removed sets, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels before the write.</param>
    /// <returns>The number of sets removed.</returns>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    public int Strip(string path, string? provider = null, string? tier = null, IProgress<PackageProgress>? progress = null, CancellationToken cancellationToken = default)
        => RemoveArtifactSets(path, (_, descriptor) => (provider is null || ArtifactDescriptor.Get(descriptor, ArtifactDescriptorKeys.Provider) == provider)
            && (tier is null || ArtifactDescriptor.Get(descriptor, ArtifactDescriptorKeys.Tier) == tier), progress, cancellationToken);

    /// <summary>
    /// Rewrites a package without dead space (superseded or stripped artifact sets, retired sections, old section tables). The model part is
    /// copied byte for byte, so weight offsets do not change; live artifact sets are packed after it. The file is replaced atomically; readers
    /// that have it open keep reading the old file.
    /// </summary>
    /// <param name="path">The existing package.</param>
    /// <param name="progress">Receives the result, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels between sections; the file is left as it was.</param>
    /// <returns>The number of bytes the file shrank by.</returns>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    public long Compact(string path, IProgress<PackageProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        long saved = ModelPackage.Compact(path, cancellationToken);
        progress?.Report(new PackageProgress($"Compacted {path}: {saved} bytes reclaimed"));
        return saved;
    }

    private ConversionResult Convert(ModelSourceSet sources, string destinationPath, ConversionOptions options, Stopwatch stopwatch,
        IProgress<PackageProgress>? progress, CancellationToken cancellationToken)
    {
        var log = PackageProgress.Log(progress);
        var definition = Build(sources, options, log, cancellationToken);
        try
        {
            var buildTime = stopwatch.Elapsed;
            var artifacts = SourceArtifacts(sources.Primary, options, log);
            int dropped = (sources.Primary.Artifacts?.ArtifactSets.Count ?? 0) - artifacts.Count;
            stopwatch.Restart();
            ModelPackage.Save(destinationPath, definition, artifacts, progress, cancellationToken);
            var saveTime = stopwatch.Elapsed;
            var paired = ConvertPaired(sources.Primary.Path, destinationPath, options, progress, cancellationToken);
            return new ConversionResult(
                destinationPath,
                definition.Name,
                definition.Architecture,
                sources.Primary.Format,
                definition.Graphs.Count,
                definition.Weights.Count,
                new FileInfo(destinationPath).Length,
                buildTime,
                saveTime,
                artifacts.Count,
                Math.Max(dropped, 0),
                definition.SourceMetadata.TryGetValue(CanonicalKeys.Architecture, out var architecture) ? architecture as string : null)
            {
                PairedPackages = paired,
            };
        }
        finally
        {
            Dispose(definition.OwnedResources.Concat(SourceResources(sources)));
        }
    }

    /// <summary>
    /// Converts the paired models of the source at <paramref name="sourcePath"/> (<see cref="ConversionOptions.PairedModels"/>) into packages beside
    /// <paramref name="destinationPath"/>, with the destination's graph options (not its KV cache type and context length: those are the primary model's).
    /// On a failure the primary package and the paired packages written so far are deleted.
    /// </summary>
    private Dictionary<string, ConversionResult> ConvertPaired(string? sourcePath, string destinationPath, ConversionOptions options,
        IProgress<PackageProgress>? progress, CancellationToken cancellationToken)
    {
        var results = new Dictionary<string, ConversionResult>(StringComparer.Ordinal);
        if (!options.PairedModels || sourcePath is null)
        {
            return results;
        }

        var log = PackageProgress.Log(progress);
        try
        {
            foreach (var (role, path) in loader.Importers.FindPairedModels(sourcePath).OrderBy(p => p.Key, StringComparer.Ordinal))
            {
                string target = ModelPackageImporter.PairedPackagePath(destinationPath, role);
                if (string.Equals(Path.GetFullPath(target), Path.GetFullPath(path), StringComparison.Ordinal))
                {
                    log?.Invoke($"The {role} is already {target}.");
                    continue;
                }

                log?.Invoke($"Converting the {role} {path} -> {target}");
                var pairedOptions = new ConversionOptions
                {
                    KeepArtifacts = options.KeepArtifacts,
                    OptimizeGraphs = options.OptimizeGraphs,
                    PackageGraphs = options.PackageGraphs,
                };
                results[role] = Convert(path, target, pairedOptions, progress: progress, cancellationToken: cancellationToken);
            }
        }
        catch
        {
            foreach (var written in results.Values.Select(r => r.PackagePath).Append(destinationPath))
            {
                File.Delete(written);
            }

            throw;
        }

        return results;
    }

    /// <summary>The artifact sets of a package source to store with the result, unless dropped.</summary>
    private static IReadOnlyList<ArtifactSet> SourceArtifacts(ModelSource source, ConversionOptions options, Action<string>? log)
    {
        if (source.Artifacts is not { ArtifactSets.Count: > 0 } stored || source.Path is not { } path)
        {
            return [];
        }

        if (!options.KeepArtifacts)
        {
            log?.Invoke($"Dropping the {stored.ArtifactSets.Count} artifact set(s) of the source package.");
            return [];
        }

        var sets = ModelPackage.ReadArtifactSets(path);
        foreach (var set in sets)
        {
            log?.Invoke($"Keeping {ArtifactDescriptor.Format(set.Descriptor)} ({set.Entries.Count} entries)");
        }

        return sets;
    }

    /// <summary>Builds the definition; the graph optimization phase runs inside the build unless disabled.</summary>
    private ModelDefinition Build(ModelSourceSet sources, ConversionOptions options, Action<string>? log, CancellationToken cancellationToken)
    {
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            var adapterOptions = new AdapterOptions
            {
                KvCacheType = options.KvCacheType ?? Tensors.DataType.F16,
                ContextLength = options.ContextLength,
                OptimizeGraphs = options.OptimizeGraphs,
                RequireKvCacheType = options.KvCacheType is not null,
                PackageGraphs = options.PackageGraphs,
            };
            return loader.Build(sources, adapterOptions, log);
        }
        catch
        {
            Dispose(SourceResources(sources));
            throw;
        }
    }

    private static IEnumerable<IDisposable> SourceResources(ModelSourceSet sources)
    {
        return sources.Primary.OwnedResources.Concat(sources.Auxiliary.Values.SelectMany(source => source.OwnedResources));
    }

    private static void Dispose(IEnumerable<IDisposable> resources)
    {
        foreach (var resource in resources.Distinct())
        {
            resource.Dispose();
        }
    }
}
