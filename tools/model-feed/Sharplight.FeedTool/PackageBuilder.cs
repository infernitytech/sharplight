using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hub;
using Sharplight.Hub.Catalog;
using Sharplight.ModelFeed;
using Sharplight.ModelFeed.Publishing;
using Sharplight.Package;

namespace Sharplight.FeedTool;

/// <summary>
/// Builds one feed package from a feed variant (<see cref="FeedBuildPlan"/>): downloads exactly the pinned files of its catalog source
/// (checksums verified), converts them with companions merged into one <c>.slm</c> as <see cref="ModelPuller"/> does, re-quantizes the
/// result when the variant names a mix, opens the package, hashes and chunks it, chooses the version and writes a staging folder with the
/// package file and <c>manifest.json</c> (signed when published).
/// Unless the store is kept, the converted file is moved (not copied) into the staging folder and the model's store folder is removed,
/// so a build needs disk for the sources plus one package. With <c>keepSource</c> the converted source stays in the store for the next
/// variant built from it (another process too: the builder marks the store copies it created).
/// </summary>
/// <remarks>
/// A variant with <see cref="FeedBuildPlan.Calibrate"/> first runs the pass of <c>calibration</c> on the converted source and quantizes
/// with the resulting importance matrix, which the manifest records.
/// </remarks>
internal sealed class PackageBuilder(string storeRoot, Action<string> log, bool keepStore = false, FeedCalibration? calibration = null)
{
    /// <summary>Marks a store folder the feed builder created (and may delete) rather than found.</summary>
    public const string OwnedMarker = ".feedtool-owned";

    /// <summary>Builds <paramref name="plan"/> into <paramref name="outputFolder"/>.</summary>
    /// <param name="plan">The feed variant.</param>
    /// <param name="outputFolder">Staging root; the package goes to <c>&lt;id&gt;-&lt;version&gt;/</c>.</param>
    /// <param name="feedFolder">The feed (for versioning), or <see langword="null"/>.</param>
    /// <param name="overlay">Feed-only data.</param>
    /// <param name="feedUrl">The public feed URL for the manifest, or <see langword="null"/>.</param>
    /// <param name="keepSource">Keep the converted source in the store (another variant of the same source follows).</param>
    /// <param name="cancellationToken">Cancellation.</param>
    /// <returns>The staging folder; it holds only the stored manifest when the feed already has an identical package.</returns>
    public async Task<string> BuildAsync(FeedBuildPlan plan, string outputFolder, string? feedFolder, FeedOverlay overlay, string? feedUrl, bool keepSource, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(overlay);
        var id = plan.PackageId;
        var source = plan.Source;
        log($"{id}: building from {source.Variant.Repository}@{source.Variant.Revision[..12]} ({source.Key}){(plan.Quantize is { } q ? $", quantized to {q.Name}" : "")}");
        Directory.CreateDirectory(outputFolder);
        string packagePath;
        string storeDirectory;
        bool ownsStoreCopy;
        string? quantized = null;
        ImportanceCalibrationResult? importance = null;
        if (plan.Calibrate && calibration is null)
        {
            throw new InvalidOperationException($"{id} is quantized with an importance matrix, but the build has no calibration settings.");
        }

        using (var services = SharplightDefaults.CreateServiceProvider(collection => collection.AddCudaProvider()))
        {
            using var http = HubClientOptions.CreateHttpClient();
            var options = HubClientOptions.FromEnvironment();
            var tools = services.GetRequiredService<PackageTools>();
            var puller = new ModelPuller(new HubClient(http, options), new FileDownloader(http, options), new ModelStore(storeRoot), tools);
            var result = await puller.PullAsync(source, new PullOptions { Logger = new LineLogger(log) }, cancellationToken).ConfigureAwait(false);
            packagePath = result.Manifest.PackagePath;
            storeDirectory = result.Manifest.Directory;
            var marker = Path.Combine(storeDirectory, OwnedMarker);
            if (!keepStore && !result.UpToDate)
            {
                File.WriteAllText(marker, id);
            }

            // A model that was in the store before (and not put there by a feed build) belongs to someone else: copy it and leave it.
            ownsStoreCopy = !keepStore && File.Exists(marker);
            if (plan.Quantize is not null)
            {
                if (plan.Calibrate)
                {
                    importance = calibration!.Collect(services, packagePath, message => log($"{id}: {message}"), cancellationToken);
                }

                quantized = Path.Combine(outputFolder, $"{id}.quantizing.slm");
                var quantizeResult = tools.Quantize(packagePath, quantized, plan.QuantizeOptions(importance?.Importance), new LogProgress(message => log($"{id}: {message}")), cancellationToken);
                log($"{id}: quantized {quantizeResult.Converted.Count()} weight(s) to {plan.Quantize.Name}{(importance is not null ? " with the importance matrix" : "")}");
            }
        }

        try
        {
            return quantized is not null
                ? await StageAsync(plan, quantized, move: true, outputFolder, feedFolder, overlay, feedUrl, importance, cancellationToken).ConfigureAwait(false)
                : await StageAsync(plan, packagePath, move: ownsStoreCopy && !keepSource, outputFolder, feedFolder, overlay, feedUrl, null, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            if (quantized is not null && File.Exists(quantized))
            {
                File.Delete(quantized);
            }

            if (ownsStoreCopy && !keepSource && Directory.Exists(storeDirectory))
            {
                Directory.Delete(storeDirectory, recursive: true);
                log($"{id}: removed the store copy {storeDirectory}");
            }
        }
    }

    private async Task<string> StageAsync(FeedBuildPlan plan, string packagePath, bool move, string outputFolder, string? feedFolder, FeedOverlay overlay, string? feedUrl, ImportanceCalibrationResult? importance, CancellationToken cancellationToken)
    {
        var id = plan.PackageId;
        var inspection = CatalogPackageInspector.Inspect(packagePath, CatalogManifestFactory.Describe(plan.Entry).Tasks);
        var described = await PackageFileHasher.DescribeAsync(packagePath, "pending.slm", cancellationToken: cancellationToken).ConfigureAwait(false);
        var engineVersion = EngineVersion();
        var draft = ManifestFactory.Create(plan, inspection, described, "1.0.0", overlay.For(plan.ModelId, id), engineVersion, feedUrl, DateTimeOffset.UtcNow, importance);
        var versionPlan = VersionPlanner.Plan(feedFolder, draft);
        if (versionPlan is null)
        {
            // Stage the stored manifest alone: publishing lists the version in a channel that does not list it yet (a run interrupted
            // after the package objects were stored) and reports it unchanged otherwise.
            var latest = VersionPlanner.LatestManifest(feedFolder!, id)!;
            var relist = Path.Combine(outputFolder, $"{id}-{latest.Version}");
            Directory.CreateDirectory(relist);
            File.Copy(Path.Combine(feedFolder!, FeedLayout.Manifest(id, latest.Version)), Path.Combine(relist, FeedLayout.ManifestFileName), overwrite: true);
            log($"{id}: the feed already stores this exact package (file and metadata) as {latest.Version}; staged its manifest only, so publishing lists it where it is missing.");
            return relist;
        }

        var version = versionPlan.Version;
        var fileName = FeedLayout.PackageFileName(id, version);
        var folder = Path.Combine(outputFolder, $"{id}-{version}");
        Directory.CreateDirectory(folder);
        var manifest = draft with
        {
            Version = version,
            Files = [described with { Name = fileName }],
        };
        if (versionPlan.ReusesPayloadOf is { } earlier)
        {
            // Same package file, new manifest: the file is stored once, the feed copies it under the new version.
            log($"{id}: the package file is unchanged but the manifest metadata differs; publishing {version} (manifest only) that reuses the file of {earlier.Version}.");
            var reuse = new PayloadReuse { Version = earlier.Version, File = earlier.PrimaryFile!.Name };
            await File.WriteAllBytesAsync(Path.Combine(folder, FeedLayout.PayloadReuseFileName), FeedJson.Write(reuse), cancellationToken).ConfigureAwait(false);
        }
        else if (move)
        {
            File.Move(packagePath, Path.Combine(folder, fileName), overwrite: true);
        }
        else
        {
            File.Copy(packagePath, Path.Combine(folder, fileName), overwrite: true);
        }

        await File.WriteAllBytesAsync(Path.Combine(folder, FeedLayout.ManifestFileName), FeedJson.Write(manifest), cancellationToken).ConfigureAwait(false);
        log($"{id} {version}: {described.Size} bytes, sha256 {described.Sha256[..16]}…, staged in {folder}");
        return folder;
    }

    /// <summary>The engine version (informational version of the package reader's assembly, without build metadata).</summary>
    public static string EngineVersion()
    {
        var attribute = typeof(ModelPackage).Assembly.GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
            .OfType<System.Reflection.AssemblyInformationalVersionAttribute>().FirstOrDefault();
        var version = attribute?.InformationalVersion ?? "0.0.0";
        var plus = version.IndexOf('+', StringComparison.Ordinal);
        return plus < 0 ? version : version[..plus];
    }
}
