using Sharplight.Hub.Catalog;
using Sharplight.ModelFeed;
using Sharplight.ModelFeed.Versioning;

namespace Sharplight.FeedTool;

/// <summary>
/// Writes a package manifest from a verified-catalog variant, the built package and the feed overlay. The parts a catalog variant determines
/// (model description, license, memory, kernels, provenance, verification) come from the Hub's <see cref="CatalogManifestFactory"/>, which
/// Sharplight Server's verified-catalog installs use too (#1787).
/// </summary>
internal static class ManifestFactory
{
    /// <summary>The packager name in manifests.</summary>
    public const string PackagerName = "Sharplight";

    /// <summary>Builds the manifest.</summary>
    /// <param name="plan">The feed variant with its catalog source.</param>
    /// <param name="inspection">What the built package says about itself.</param>
    /// <param name="file">The package file entry (name, size, hashes).</param>
    /// <param name="version">The package version.</param>
    /// <param name="overlay">Feed-only data, or <see langword="null"/>.</param>
    /// <param name="engineVersion">The engine version that built the package.</param>
    /// <param name="feed">The feed the package is published to, or <see langword="null"/>.</param>
    /// <param name="built">Build time.</param>
    /// <param name="importance">The importance matrix the weights were quantized with (<see cref="FeedBuildPlan.Calibrate"/>), or <see langword="null"/>.</param>
    /// <returns>The manifest.</returns>
    public static PackageManifest Create(FeedBuildPlan plan, CatalogPackageInspection inspection, PackageFile file, string version, FeedOverlayPackage? overlay, string engineVersion, string? feed, DateTimeOffset built, ImportanceCalibrationResult? importance = null)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(inspection);
        var entry = plan.Entry;
        var variant = plan.Variant;
        var (tasks, capabilities, modalities) = CatalogManifestFactory.Describe(entry, inspection);
        var engine = SemanticVersion.TryParse(engineVersion, out var parsedEngine) ? parsedEngine : SemanticVersion.Create(0, 0, 0);
        // The catalog's memory estimate is for the source's weights; a re-quantized package is sized from itself.
        var memory = CatalogManifestFactory.Memory(plan.Quantize is null ? variant.MemoryBytes : 0, inspection);
        var options = new Dictionary<string, string> { ["optimize"] = "true" };
        if (plan.Quantize is { } mix)
        {
            options["quantize"] = mix.Name;
        }

        if (importance is not null)
        {
            options["imatrix"] = importance.Text;
            options["imatrix.sha256"] = importance.Sha256;
            options["imatrix.chunks"] = $"{importance.Chunks}x{importance.Chunk}";
            options["imatrix.device"] = importance.Device;
        }

        return new PackageManifest
        {
            Id = plan.PackageId,
            Version = version,
            Display = new PackageDisplay { Name = plan.ModelName, Variant = plan.Label, Family = entry.Family.Length == 0 ? null : entry.Family, Summary = overlay?.Summary, Tags = CatalogManifestFactory.Tags(entry, inspection) },
            Group = Group(plan, inspection, file),
            Publisher = entry.Publisher is { } publisher ? new PackagePublisher { Name = publisher.Name, CountryOfOrigin = publisher.CountryOfOrigin, Url = publisher.Url } : null,
            Packager = new PackagePackager { Name = PackagerName, Feed = feed },
            License = CatalogLicenseTable.Describe(entry.License, entry.Gated),
            Model = new PackageModel
            {
                Kind = entry.Kind,
                Tasks = tasks,
                Capabilities = capabilities,
                Architecture = entry.Architecture ?? inspection.Architecture,
                Parameters = inspection.Parameters > 0 ? inspection.Parameters : null,
                Quantization = plan.Quantization,
                ContextLength = inspection.ContextLength,
                EmbeddingDimensions = inspection.EmbeddingDimensions,
                Languages = overlay?.Languages ?? [],
                Modalities = modalities,
                Defaults = inspection.HasChatTemplate ? new PackageDefaults { ChatTemplate = "embedded" } : null,
            },
            Ratings = overlay?.Ratings is { IsEmpty: false } ratings ? ratings : null,
            Requirements = new PackageRequirements
            {
                Server = overlay?.Server,
                Engine = $">={engine.Major}.{engine.Minor}.0",
                PackageFormat = inspection.FormatVersion,
                Kernels = PackageWeightKernels.For(inspection.WeightTypes),
                Memory = memory,
                Disk = file.Size,
            },
            Dependencies = overlay?.Dependencies ?? [],
            Provenance = new PackageProvenance
            {
                CatalogEntry = entry.Id,
                CatalogVariant = variant.Id,
                Sources = CatalogManifestFactory.Sources(plan.Source),
                Converter = new ConverterInfo { Engine = engineVersion, Tool = $"feedtool {engineVersion}", Options = options },
                Built = built,
            },
            Verification = Verification(plan, importance),
            Files = [file],
            State = new PackageState { Listed = overlay?.Listed ?? true },
            Notes = entry.Notes,
        };
    }

    /// <summary>
    /// The verification of a feed variant: the catalog's for the source; a variant Sharplight re-quantized is at most partial, since its
    /// own weights were not compared with the reference (the catalog's rule for variants whose files were not compared), unless the feed
    /// definition records a passed comparison (<see cref="FeedBuildPlan.Verified"/>): then it keeps the source's level and its summary
    /// carries the comparison's note.
    /// </summary>
    /// <param name="plan">The feed variant.</param>
    /// <param name="importance">The importance matrix the weights were quantized with, or <see langword="null"/>.</param>
    /// <returns>The verification.</returns>
    public static PackageVerification Verification(FeedBuildPlan plan, ImportanceCalibrationResult? importance = null)
    {
        ArgumentNullException.ThrowIfNull(plan);
        var verification = CatalogManifestFactory.Verification(plan.Entry, plan.Variant);
        if (plan.Quantize is not { } mix)
        {
            return verification;
        }

        var variant = plan.Variant;
        var level = plan.Entry.LevelOf(variant);
        var matrix = importance?.Describe() ?? (plan.Calibrate ? "with an importance matrix" : "no importance matrix");
        var quantized = $"Quantized by Sharplight to {mix.Name} (llama-quantize's rules, {matrix}) from {variant.Repository} ({variant.Label})";
        string summary;
        if (plan.Verified is { Length: > 0 } comparison)
        {
            summary = $"{quantized}; the quantized weights were compared with the source: {comparison} Source: {verification.Summary}";
        }
        else
        {
            level = level == CatalogLevel.Verified ? CatalogLevel.Partial : level;
            summary = $"{quantized}; the quantized weights were not compared with the reference. Source: {verification.Summary}";
        }

        return verification with { Level = CatalogManifestFactory.LevelName(level), Summary = summary };
    }

    /// <summary>The variant's place in its model group (the feed model).</summary>
    /// <param name="plan">The feed variant.</param>
    /// <param name="inspection">The built package.</param>
    /// <param name="file">The package file.</param>
    /// <returns>The group.</returns>
    public static PackageGroup Group(FeedBuildPlan plan, CatalogPackageInspection inspection, PackageFile file)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(inspection);
        ArgumentNullException.ThrowIfNull(file);
        return new PackageGroup
        {
            Id = plan.ModelId,
            Name = plan.ModelName,
            Variant = plan.VariantId,
            Label = plan.Label,
            Format = plan.Variant.Format,
            Quantization = plan.Quantization,
            BitsPerWeight = CatalogManifestFactory.BitsPerWeight(inspection),
            Recommended = plan.Recommended,
            Quality = plan.Quality,
            QualityNote = plan.QualityNote,
            Reference = plan.Reference,
            Size = file.Size,
            SourceSize = plan.Source.TotalBytes,
        };
    }
}
