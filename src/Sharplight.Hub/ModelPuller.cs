using System.Diagnostics;
using Microsoft.Extensions.Logging;
using Sharplight.Hub.Catalog;
using Sharplight.Package;
using Sharplight.Vision;

namespace Sharplight.Hub;

/// <summary>
/// Pulls a model from the Hub into a <see cref="ModelStore"/>: resolves the revision to a commit, chooses the variant's files,
/// checks the free disk space, downloads (resumable, verified), converts to a package with graph optimization, verifies that
/// the package opens, optionally precompiles it for a device, registers it (manifest written last) and deletes the sources.
/// An interrupted pull leaves the model unregistered; running it again resumes the downloads. Conversion goes through the
/// <see cref="PackageTools"/>, so the formats and architectures it can convert are the ones registered with the container
/// (<c>services.AddSharplight()</c>).
/// </summary>
public sealed class ModelPuller
{
    private const long SpaceMargin = 256L << 20;
    private const double PackageSizeFactor = 1.05;

    /// <summary>The folder under <c>source/</c> that holds a catalog install's companions.</summary>
    private const string CompanionDirectoryName = "companions";

    /// <summary>The roles of the paired packages a conversion may write beside the package (<see cref="ConversionOptions.PairedModels"/>).</summary>
    private static readonly string[] PairedRoles = [AuxiliaryRoles.SpeechGenerator, AuxiliaryRoles.SpeechDecoder];

    private readonly HubClient _hub;
    private readonly FileDownloader _downloader;
    private readonly ModelStore _store;
    private readonly PackageTools _converter;

    /// <summary>Creates a puller.</summary>
    /// <param name="hub">Resolves repositories and file addresses.</param>
    /// <param name="downloader">Downloads the files.</param>
    /// <param name="store">Receives the models.</param>
    /// <param name="converter">Converts the downloaded files to packages and precompiles them.</param>
    public ModelPuller(HubClient hub, FileDownloader downloader, ModelStore store, PackageTools converter)
    {
        ArgumentNullException.ThrowIfNull(hub);
        ArgumentNullException.ThrowIfNull(downloader);
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(converter);
        _hub = hub;
        _downloader = downloader;
        _store = store;
        _converter = converter;
        Converter = ConvertAndVerify;
        CompositeConverter = ConvertWithCompanions;
    }

    /// <summary>Free bytes on the volume of a directory (replaceable for tests).</summary>
    internal Func<string, long> FreeSpace { get; init; } = directory => new DriveInfo(directory).AvailableFreeSpace;

    /// <summary>Builds and verifies the package: primary source, vision projector (or null), destination, log (replaceable for tests).</summary>
    internal Func<string, string?, string?, string, Action<string>?, ConversionResult> Converter { get; init; }

    /// <summary>Builds and verifies a catalog install's package: primary source, companions by role, destination, log (replaceable for tests).</summary>
    internal Func<string, IReadOnlyList<KeyValuePair<string, string>>, string, Action<string>?, ConversionResult> CompositeConverter { get; init; }

    /// <summary>Pulls <paramref name="reference"/> unless it is already stored at the resolved commit.</summary>
    /// <param name="reference">The repository and optional variant tag.</param>
    /// <param name="options">Revision, precompile device, logging; or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels downloads (they resume on the next pull) and the steps between them.</param>
    /// <returns>The stored model and timings.</returns>
    /// <exception cref="HubException">The repository is not accessible, has no matching variant, a download failed, the disk is too full, or the model cannot be converted.</exception>
    public async Task<PullResult> PullAsync(ModelReference reference, PullOptions? options = null, CancellationToken cancellationToken = default)
    {
        options ??= new PullOptions();
        var logger = options.Logger;
        var log = ConversionLog.For(logger);
        logger?.LogInformation("Resolving {Reference} ({Revision})", reference, options.Revision);
        var repository = await _hub.GetRepositoryAsync(reference.Repository, options.Revision, cancellationToken).ConfigureAwait(false);
        var selection = await SelectAsync(repository, reference.Tag, cancellationToken).ConfigureAwait(false);
        var name = selection.Tag.Length == 0 ? repository.Id : $"{repository.Id}:{selection.Tag}";
        var directory = _store.GetModelDirectory(repository.Id, selection.Tag);

        using var pullLock = ModelStore.Lock(directory, name);
        var existing = ModelStore.ReadManifest(directory);
        if (existing is not null && existing.Commit == repository.Commit && !options.Force && existing.PackagesExist)
        {
            logger?.LogInformation("{Name} is up to date (commit {Commit}).", name, Short(repository.Commit));
            return new PullResult(existing, true, 0, TimeSpan.Zero, TimeSpan.Zero, TimeSpan.Zero);
        }

        if (repository.Gated && _hub.Options.Token is null)
        {
            throw new HubException($"{repository.Id} is a gated repository. Accept its terms on {new Uri(_hub.Options.Endpoint, repository.Id)}, "
                + $"create an access token and set {HubClientOptions.TokenVariable}.");
        }

        logger?.LogInformation("Pulling {Name} at commit {Commit}: {FileCount} file(s), {Size}", name, Short(repository.Commit), selection.Files.Count,
            ByteCount.Format(selection.TotalBytes));
        var sourceDirectory = PrepareDirectories(directory, repository.Commit);

        // Files go into a directory named like the repository: importers name checkpoint models after their directory.
        var filesDirectory = Path.Combine(sourceDirectory, RepoPath.Name(repository.Id));
        var planned = selection.Files.Select(file => new PlannedFile(repository, file, RepoPath.ToLocal(filesDirectory, file.Path))).ToList();
        EnsureFreeSpace(directory, planned);

        var stopwatch = Stopwatch.StartNew();
        long transferred = await DownloadAsync(planned, options, cancellationToken).ConfigureAwait(false);
        var downloadTime = stopwatch.Elapsed;

        cancellationToken.ThrowIfCancellationRequested();
        stopwatch.Restart();
        var pending = Path.Combine(directory, ModelStore.PendingPackageFileName);
        var primary = selection.PrimaryPath.Length == 0 ? filesDirectory : RepoPath.ToLocal(filesDirectory, selection.PrimaryPath);
        var projector = selection.ProjectorPath is { } projectorPath ? RepoPath.ToLocal(filesDirectory, projectorPath) : null;
        var audio = selection.AudioPath is { } audioPath ? RepoPath.ToLocal(filesDirectory, audioPath) : null;
        logger?.LogInformation("Converting to {PackageFileName}", ModelStore.PackageFileName);
        var conversion = await Task.Run(() => Converter(primary, projector, audio, pending, log), cancellationToken).ConfigureAwait(false);
        var convertTime = stopwatch.Elapsed;
        logger?.LogInformation("Built {ModelName} ({Architecture}): {GraphCount} graph(s), {WeightCount} weights, {Size} [{Seconds:F1} s]", conversion.ModelName,
            conversion.SourceArchitecture ?? conversion.Architecture, conversion.GraphCount, conversion.WeightCount, ByteCount.Format(conversion.PackageBytes),
            convertTime.TotalSeconds);

        cancellationToken.ThrowIfCancellationRequested();
        stopwatch.Restart();
        var precompiled = options.Precompile is { } target ? await PrecompileAsync(pending, target, logger, cancellationToken).ConfigureAwait(false) : [];
        var precompileTime = options.Precompile is null ? TimeSpan.Zero : stopwatch.Elapsed;

        var manifest = Register(directory, pending, repository, selection, conversion, precompiled, options);
        if (!options.KeepSource)
        {
            Directory.Delete(sourceDirectory, recursive: true);
        }

        logger?.LogInformation("Stored {Name} as {ShortName} ({Size})", manifest.Name, manifest.ShortName, ByteCount.Format(manifest.PackageBytes));
        return new PullResult(manifest, false, transferred, downloadTime, convertTime, precompileTime);
    }

    /// <summary>
    /// Installs a verified-catalog variant: downloads exactly its pinned files and those of its companions (no Hub request is needed to
    /// choose them), converts them to one package with each companion in its auxiliary role, optionally precompiles it and registers it
    /// under <see cref="CatalogInstallPlan.Reference"/>. A model already installed from the same variant at the same commit is kept.
    /// </summary>
    /// <param name="plan">The variant and its companions (<see cref="CatalogInstallPlan.For"/>).</param>
    /// <param name="options">Precompile device, logging, progress (the revision is the catalog's); or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels downloads (they resume on the next install) and the steps between them.</param>
    /// <returns>The stored model and timings.</returns>
    /// <exception cref="HubException">The variant needs a host feature this version lacks, a repository is gated without a token, a download failed or did not match its checksum, the disk is too full, or the model cannot be converted.</exception>
    public async Task<PullResult> PullAsync(CatalogInstallPlan plan, PullOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(plan);
        options ??= new PullOptions();
        var logger = options.Logger;
        var log = ConversionLog.For(logger);
        var variant = plan.Variant;
        var name = plan.Reference.ToString();
        var directory = _store.GetModelDirectory(variant.Repository, plan.StoreTag);

        using var pullLock = ModelStore.Lock(directory, name);
        var existing = ModelStore.ReadManifest(directory);
        if (existing is not null && plan.IsInstalledAs(existing) && !options.Force && existing.PackagesExist)
        {
            logger?.LogInformation("{Name} ({Variant}) is installed (commit {Commit}).", plan.Entry.Name, variant.Label, Short(variant.Revision));
            return new PullResult(existing, true, 0, TimeSpan.Zero, TimeSpan.Zero, TimeSpan.Zero);
        }

        if (plan.MissingFeatures is { Count: > 0 } missing)
        {
            throw new HubException($"{plan.Entry.Name} ({variant.Label}) needs a newer version of Sharplight (catalog features: {string.Join(", ", missing)}).");
        }

        if (plan.Entry.Gated && _hub.Options.Token is null)
        {
            // Catalogs resolved before #1907 mark only the entry: then the variant's repository is the one to accept.
            var gated = new CatalogFileSet[] { variant }.Concat(plan.Companions).Where(set => set.Gated == true).Select(set => set.Repository)
                .Distinct(StringComparer.OrdinalIgnoreCase).DefaultIfEmpty(variant.Repository)
                .Select(repository => new Uri(_hub.Options.Endpoint, repository).ToString()).ToList();
            throw new HubException($"{plan.Entry.Name} needs {(gated.Count == 1 ? "a gated repository" : "gated repositories")}. Accept the terms on {string.Join(" and ", gated)}, "
                + $"create an access token and set {HubClientOptions.TokenVariable}.");
        }

        logger?.LogInformation("Installing {Name} ({Variant}) at commit {Commit}: {FileCount} file(s), {Size}", plan.Entry.Name, variant.Label, Short(variant.Revision),
            plan.FileCount, ByteCount.Format(plan.TotalBytes));
        var sourceDirectory = PrepareDirectories(directory, variant.Revision);
        var filesDirectory = Path.Combine(sourceDirectory, RepoPath.Name(variant.Repository));
        var planned = Plan(variant, filesDirectory).ToList();
        var joins = PlannedJoin.Of(variant, filesDirectory).ToList();
        var auxiliary = new List<KeyValuePair<string, string>>();
        foreach (var companion in plan.Companions)
        {
            if (companion.IntoVariantFolder)
            {
                planned.AddRange(Plan(companion, filesDirectory));
                joins.AddRange(PlannedJoin.Of(companion, filesDirectory));
                continue;
            }

            if (companion.BesideVariantFolder)
            {
                var besideDirectory = Path.Combine(sourceDirectory, RepoPath.Name(companion.Repository));
                planned.AddRange(Plan(companion, besideDirectory));
                joins.AddRange(PlannedJoin.Of(companion, besideDirectory));
                continue;
            }

            var companionDirectory = Path.Combine(sourceDirectory, CompanionDirectoryName, companion.Id, RepoPath.Name(companion.Repository));
            planned.AddRange(Plan(companion, companionDirectory));
            joins.AddRange(PlannedJoin.Of(companion, companionDirectory));
            auxiliary.AddRange(companion.AllRoles.Select(role => new KeyValuePair<string, string>(role, PrimaryPath(companionDirectory, companion))));
        }

        foreach (var join in joins)
        {
            join.Resume();
        }

        // Parts of a file joined by an earlier, interrupted install are not downloaded again.
        var joinedParts = joins.Where(join => join.IsDone).SelectMany(join => join.Parts.Select(part => part.Path)).ToHashSet(StringComparer.Ordinal);
        var downloads = planned.Where(file => !joinedParts.Contains(file.LocalPath)).ToList();
        EnsureFreeSpace(directory, downloads, planned.Sum(file => file.File.Size), joins.Sum(join => join.ExtraBytes));
        var stopwatch = Stopwatch.StartNew();
        long transferred = await DownloadAsync(downloads, options, cancellationToken).ConfigureAwait(false);
        foreach (var join in joins)
        {
            logger?.LogInformation("Joining {PartCount} parts into {FileName} ({Size})", join.Parts.Count, Path.GetFileName(join.Into), ByteCount.Format(join.Size));
            await join.RunAsync(cancellationToken).ConfigureAwait(false);
        }

        var downloadTime = stopwatch.Elapsed;

        cancellationToken.ThrowIfCancellationRequested();
        stopwatch.Restart();
        var pending = Path.Combine(directory, ModelStore.PendingPackageFileName);
        logger?.LogInformation("Converting to {PackageFileName}{Companions}", ModelStore.PackageFileName,
            auxiliary.Count == 0 ? "" : $" with {string.Join(", ", auxiliary.Select(pair => pair.Key))}");
        var conversion = await Task.Run(() => CompositeConverter(PrimaryPath(filesDirectory, variant), auxiliary, pending, log), cancellationToken).ConfigureAwait(false);
        var convertTime = stopwatch.Elapsed;

        cancellationToken.ThrowIfCancellationRequested();
        stopwatch.Restart();
        var precompiled = options.Precompile is { } target ? await PrecompileAsync(pending, target, logger, cancellationToken).ConfigureAwait(false) : [];
        var precompileTime = options.Precompile is null ? TimeSpan.Zero : stopwatch.Elapsed;

        var sourceFiles = planned.Select(file => new ManifestFile
        {
            Path = Path.GetRelativePath(sourceDirectory, file.LocalPath).Replace(Path.DirectorySeparatorChar, '/'),
            Size = file.File.Size,
            Sha256 = file.File.Sha256,
        });
        var manifest = Register(directory, pending, conversion, (packageBytes, paired) => new ModelManifest
        {
            PackageBytes = packageBytes,
            PairedPackages = paired,
            Repository = variant.Repository,
            Tag = plan.StoreTag,
            Alias = ModelManifest.AliasFor(variant.Repository),
            Revision = variant.Revision,
            Commit = variant.Revision,
            Format = ModelFormat.FromId(variant.Format),
            ModelName = conversion.ModelName,
            Architecture = conversion.SourceArchitecture ?? plan.Entry.Architecture ?? conversion.Architecture,
            SourceFiles = [.. sourceFiles],
            SourceKept = options.KeepSource,
            Precompiled = precompiled,
            PulledAt = DateTimeOffset.UtcNow,
            Directory = directory,
            Catalog = plan.Key,
        });
        if (!options.KeepSource)
        {
            Directory.Delete(sourceDirectory, recursive: true);
        }

        logger?.LogInformation("Stored {Name} as {ShortName} ({Size})", manifest.Name, manifest.ShortName, ByteCount.Format(manifest.PackageBytes));
        return new PullResult(manifest, false, transferred, downloadTime, convertTime, precompileTime);
    }

    /// <summary>The downloads of a catalog file set: its pinned files, checked against the catalog's sizes and checksums.</summary>
    private static IEnumerable<PlannedFile> Plan(CatalogFileSet set, string directory)
    {
        var repository = new HubRepository
        {
            Id = set.Repository,
            Revision = set.Revision,
            Commit = set.Revision,
            Files = [.. set.Files.Select(file => new HubFile(file.Path, file.Size, file.Sha256, file.GitOid))],
        };
        return repository.Files.Select(file => new PlannedFile(repository, file, RepoPath.ToLocal(directory, file.Path)));
    }

    private static string PrimaryPath(string directory, CatalogFileSet set) => set.Primary.Length == 0 ? directory : RepoPath.ToLocal(directory, set.Primary);

    private async Task<ModelSelection> SelectAsync(HubRepository repository, string? tag, CancellationToken cancellationToken)
    {
        var indexPath = ModelFileSelector.IndexPath(repository, tag);
        var index = indexPath is null ? null : await _hub.GetFileTextAsync(repository, indexPath, cancellationToken).ConfigureAwait(false);
        return ModelFileSelector.Select(repository, tag, index);
    }

    /// <summary>
    /// Creates the model and source directories. Sources of another commit (an interrupted pull of an older revision) are
    /// discarded, and so is a package left over from an interrupted conversion.
    /// </summary>
    private static string PrepareDirectories(string directory, string commit)
    {
        var sourceDirectory = Path.Combine(directory, ModelStore.SourceDirectoryName);
        var commitFile = Path.Combine(sourceDirectory, ModelStore.CommitFileName);
        if (Directory.Exists(sourceDirectory) && (!File.Exists(commitFile) || File.ReadAllText(commitFile).Trim() != commit))
        {
            Directory.Delete(sourceDirectory, recursive: true);
        }

        Directory.CreateDirectory(sourceDirectory);
        File.WriteAllText(commitFile, commit);
        DeletePackages(Path.Combine(directory, ModelStore.PendingPackageFileName));
        return sourceDirectory;
    }

    /// <summary>Checks that the remaining downloads plus the package (written next to the sources) fit on the volume.</summary>
    private void EnsureFreeSpace(string directory, IReadOnlyList<PlannedFile> files) => EnsureFreeSpace(directory, files, files.Sum(planned => planned.File.Size), 0);

    /// <summary>
    /// Checks that the remaining downloads plus the larger of the package (from <paramref name="sourceBytes"/>) and the extra space
    /// of joining parts (<paramref name="joinBytes"/>, <see cref="PlannedJoin.ExtraBytes"/>; the package is written after the joins)
    /// fit on the volume.
    /// </summary>
    private void EnsureFreeSpace(string directory, IReadOnlyList<PlannedFile> files, long sourceBytes, long joinBytes)
    {
        long remaining = 0;
        foreach (var (_, file, local) in files)
        {
            long onDisk = File.Exists(local) ? new FileInfo(local).Length
                : SegmentedTransfer.BytesOnDisk(local + DownloadRequest.PartialExtension, file.Size);
            remaining += Math.Max(0, file.Size - onDisk);
        }

        long package = (long)(sourceBytes * PackageSizeFactor);
        long needed = remaining + Math.Max(package, joinBytes) + SpaceMargin;
        long free = FreeSpace(directory);
        if (free < needed)
        {
            throw new HubException($"Not enough disk space in {_store.Root}: {ByteCount.Format(needed)} needed ({ByteCount.Format(remaining)} to download, "
                + $"about {ByteCount.Format(package)} for the package), {ByteCount.Format(free)} free.");
        }
    }

    private async Task<long> DownloadAsync(IReadOnlyList<PlannedFile> files, PullOptions options, CancellationToken cancellationToken)
    {
        var progress = new AggregateProgress(options.Progress, files.Sum(planned => planned.File.Size));
        foreach (var (repository, file, local) in files)
        {
            var request = DownloadRequest.For(_hub, repository, file, local);
            await _downloader.DownloadAsync(request, progress, options.Logger, cancellationToken).ConfigureAwait(false);
            progress.CompleteFile(file.Size);
        }

        return progress.Transferred;
    }

    private async Task<IReadOnlyList<string>> PrecompileAsync(string package, PullPrecompile target, ILogger? logger,
        CancellationToken cancellationToken)
    {
        try
        {
            var report = await Task.Run(() => _converter.PrecompileAsync(package, target.Targets, target.Options, target.Progress, cancellationToken),
                cancellationToken).ConfigureAwait(false);
            logger?.LogInformation("Precompiled for {DeviceCount} device(s): {SetCount} artifact set(s), {Size}",
                report.Devices.Count(d => d.Portable is not null || d.DeviceCode is not null), report.StoredSets.Count + report.UnchangedSets.Count,
                ByteCount.Format(report.StoredBytes));
            foreach (var failure in report.Skipped.Where(skipped => skipped.Failed))
            {
                logger?.LogWarning("Precompiling for {Provider} {Device} {Reason}; its kernels are compiled at the first load instead.", failure.Provider, failure.Device,
                    failure.Reason);
            }

            return [.. report.StoredSets, .. report.UnchangedSets];
        }
        catch (NotSupportedException error)
        {
            logger?.LogWarning("Not precompiled: {Reason}", error.Message);
            return [];
        }
        catch (Exception error) when (error is not OperationCanceledException)
        {
            // A failed precompile (device unavailable, driver error) only costs compile time at the first load, unless it
            // damaged the package.
            logger?.LogWarning(error, "Precompiling failed ({Reason}); kernels are compiled at the first load instead.", error.Message);
            Verify(package);
            return [];
        }
    }

    private static ModelManifest Register(string directory, string pending, HubRepository repository, ModelSelection selection,
        ConversionResult conversion, IReadOnlyList<string> precompiled, PullOptions options)
    {
        return Register(directory, pending, conversion, (packageBytes, paired) => new ModelManifest
        {
            PackageBytes = packageBytes,
            PairedPackages = paired,
            Repository = repository.Id,
            Tag = selection.Tag,
            Alias = ModelManifest.AliasFor(repository.Id),
            Revision = options.Revision,
            Commit = repository.Commit,
            Format = selection.Format,
            ModelName = conversion.ModelName,
            Architecture = repository.Architecture ?? conversion.SourceArchitecture ?? conversion.Architecture,
            SourceFiles = [.. selection.Files.Select(file => new ManifestFile { Path = file.Path, Size = file.Size, Sha256 = file.Sha256 })],
            SourceKept = options.KeepSource,
            Precompiled = precompiled,
            PulledAt = DateTimeOffset.UtcNow,
            Directory = directory,
        });
    }

    /// <summary>
    /// Moves the pending package and its paired packages (<see cref="ConversionResult.PairedPackages"/>: <c>model.slm.pending</c>'s
    /// <c>model.slm.speech-generator.slm</c> becomes <c>model.speech-generator.slm</c>, which the package importer pairs with <c>model.slm</c> by name) into
    /// place, deletes paired packages an earlier pull left that this conversion did not write, and writes the manifest last (the model counts as stored only then).
    /// </summary>
    private static ModelManifest Register(string directory, string pending, ConversionResult conversion,
        Func<long, IReadOnlyDictionary<string, string>, ModelManifest> manifest)
    {
        var packagePath = Path.Combine(directory, ModelStore.PackageFileName);
        File.Delete(Path.Combine(directory, ModelStore.ManifestFileName));
        File.Move(pending, packagePath, overwrite: true);
        long bytes = new FileInfo(packagePath).Length;
        var paired = new SortedDictionary<string, string>(StringComparer.Ordinal);
        foreach (var role in PairedRoles)
        {
            var target = ModelPackageImporter.PairedPackagePath(packagePath, role);
            if (conversion.PairedPackages.TryGetValue(role, out var written))
            {
                File.Move(written.PackagePath, target, overwrite: true);
                bytes += new FileInfo(target).Length;
                paired[role] = Path.GetFileName(target);
            }
            else
            {
                File.Delete(target);
            }
        }

        var stored = manifest(bytes, paired);
        ModelStore.WriteManifest(stored);
        return stored;
    }

    /// <summary>Deletes a package and the paired packages named after it (<see cref="ModelPackageImporter.PairedPackagePath"/>).</summary>
    private static void DeletePackages(string package)
    {
        File.Delete(package);
        foreach (var role in PairedRoles)
        {
            File.Delete(ModelPackageImporter.PairedPackagePath(package, role));
        }
    }

    private ConversionResult ConvertAndVerify(string primary, string? projector, string? audio, string destination, Action<string>? log)
    {
        var options = new ConversionOptions { PairedModels = true };
        ConversionResult result;
        try
        {
            result = projector is null && audio is null
                ? _converter.Convert(primary, destination, options, progress: PackageLogProgress.For(log))
                : ConvertWithAuxiliaries(primary, projector, audio, destination, options, log);
        }
        catch (NotSupportedException error)
        {
            throw new HubException($"Cannot convert the model: {error.Message}", inner: error);
        }

        Verify(destination, result);
        return result;
    }

    private ConversionResult ConvertWithCompanions(string primary, IReadOnlyList<KeyValuePair<string, string>> auxiliary, string destination, Action<string>? log)
    {
        ConversionResult result;
        try
        {
            result = _converter.Convert(primary, destination, new ConversionOptions { PairedModels = true }, auxiliary.Count == 0 ? null : auxiliary, PackageLogProgress.For(log));
        }
        catch (NotSupportedException error)
        {
            throw new HubException($"Cannot convert the model: {error.Message}", inner: error);
        }

        Verify(destination, result);
        return result;
    }

    /// <summary>
    /// Converts with the vision projector and the audio tower together; when that is not supported, drops the audio tower, then the projector, logging each step.
    /// </summary>
    private ConversionResult ConvertWithAuxiliaries(string primary, string? projector, string? audio, string destination, ConversionOptions options, Action<string>? log)
    {
        var auxiliary = new List<KeyValuePair<string, string>>();
        if (projector is not null)
        {
            auxiliary.Add(new(AuxiliaryRoles.Mmproj, projector));
        }

        if (audio is not null)
        {
            auxiliary.Add(new(AuxiliaryRoles.Audio, audio));
        }

        while (auxiliary.Count > 0)
        {
            try
            {
                return _converter.Convert(primary, destination, options, auxiliary, PackageLogProgress.For(log));
            }
            catch (NotSupportedException error)
            {
                // The last auxiliary added (the audio tower) goes first.
                var dropped = auxiliary[^1];
                auxiliary.RemoveAt(auxiliary.Count - 1);
                string what = dropped.Key == AuxiliaryRoles.Audio ? "audio tower" : "vision projector";
                log?.Invoke($"The {what} is not supported ({error.Message}); converting without it.");
            }
        }

        return _converter.Convert(primary, destination, options, progress: PackageLogProgress.For(log));
    }

    /// <summary>Checks that the package and its paired packages open and hold at least one graph; deletes them all when one does not.</summary>
    private static void Verify(string package, ConversionResult conversion)
    {
        try
        {
            Verify(package);
            foreach (var paired in conversion.PairedPackages.Values)
            {
                Verify(paired.PackagePath);
            }
        }
        catch (HubException)
        {
            DeletePackages(package);
            throw;
        }
    }

    /// <summary>Checks that the package opens and holds at least one graph.</summary>
    private static void Verify(string package)
    {
        try
        {
            var info = ModelPackage.Inspect(package);
            if (info.Definition.Graphs.Count == 0)
            {
                throw new InvalidDataException("the package has no graphs");
            }
        }
        catch (InvalidDataException error)
        {
            throw new HubException($"The converted package does not open: {error.Message}", inner: error);
        }
    }

    private static string Short(string commit) => commit.Length > 12 ? commit[..12] : commit;
}
