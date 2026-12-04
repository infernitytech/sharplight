using Sharplight.Hub.Catalog;
using Sharplight.ModelFeed;
using Sharplight.ModelFeed.Versioning;

namespace Sharplight.FeedTool;

/// <summary>Writes a package manifest from a verified-catalog variant, the built package and the feed overlay.</summary>
internal static class ManifestFactory
{
    /// <summary>The packager name in manifests.</summary>
    public const string PackagerName = "Sharplight";

    /// <summary>Runtime allowance in the overhead (command buffers, staging, tokenizer, host buffers).</summary>
    private const long RuntimeBytes = 384L << 20;

    private static readonly Dictionary<string, string> TaskOfKind = new(StringComparer.Ordinal)
    {
        ["speech-recognition"] = PackageTasks.Transcription,
        ["speech-synthesis"] = PackageTasks.Speech,
        ["voice-activity"] = PackageTasks.VoiceActivity,
        ["image-generation"] = PackageTasks.ImageGeneration,
        ["video-generation"] = PackageTasks.VideoGeneration,
        ["image-embedding"] = PackageTasks.ImageEmbedding,
        ["image-classification"] = PackageTasks.ImageClassification,
        ["object-detection"] = PackageTasks.ObjectDetection,
        ["image-segmentation"] = PackageTasks.ImageSegmentation,
        ["image-segmentation-semantic"] = PackageTasks.ImageSegmentation,
        ["depth-estimation"] = PackageTasks.DepthEstimation,
        ["ocr"] = PackageTasks.Ocr,
        ["image-upscaling"] = PackageTasks.ImageUpscaling,
        ["audio-codec"] = PackageTasks.AudioCodec,
        ["video-enhancement"] = PackageTasks.VideoEnhancement,
        ["time-series"] = PackageTasks.TimeSeries,
        ["text-classification"] = PackageTasks.TextClassification,
        ["zero-shot-classification"] = PackageTasks.ZeroShotClassification,
        ["token-classification"] = PackageTasks.TokenClassification,
        ["3d-generation"] = PackageTasks.ThreeDGeneration,
    };

    private static readonly string[] CapabilityTags = [PackageCapabilities.Tools, PackageCapabilities.Reasoning, PackageCapabilities.Vision];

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
    public static PackageManifest Create(FeedBuildPlan plan, PackageInspection inspection, PackageFile file, string version, FeedOverlayPackage? overlay, string engineVersion, string? feed, DateTimeOffset built, ImportanceCalibrationResult? importance = null)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(inspection);
        var entry = plan.Entry;
        var variant = plan.Variant;
        var (tasks, capabilities, modalities) = Describe(entry);
        var engine = SemanticVersion.TryParse(engineVersion, out var parsedEngine) ? parsedEngine : SemanticVersion.Create(0, 0, 0);
        // The catalog's memory estimate is for the source's weights; a re-quantized package is sized from itself.
        var memory = Memory(plan.Quantize is null ? variant.MemoryBytes : 0, inspection);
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
            Display = new PackageDisplay { Name = plan.ModelName, Variant = plan.Label, Family = entry.Family.Length == 0 ? null : entry.Family, Summary = overlay?.Summary, Tags = entry.Tags },
            Group = Group(plan, inspection, file),
            Publisher = entry.Publisher is { } publisher ? new PackagePublisher { Name = publisher.Name, CountryOfOrigin = publisher.CountryOfOrigin, Url = publisher.Url } : null,
            Packager = new PackagePackager { Name = PackagerName, Feed = feed },
            License = LicenseCatalog.Describe(entry.License, entry.Gated),
            Model = new PackageModel
            {
                Kind = entry.Kind,
                Tasks = tasks,
                Capabilities = capabilities,
                Architecture = entry.Architecture ?? inspection.Architecture,
                Parameters = inspection.Parameters > 0 ? inspection.Parameters : null,
                Quantization = plan.Quantization,
                ContextLength = inspection.ContextLength,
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
                Kernels = WeightKernels.For(inspection.WeightTypes),
                Memory = memory,
                Disk = file.Size,
            },
            Dependencies = overlay?.Dependencies ?? [],
            Provenance = new PackageProvenance
            {
                CatalogEntry = entry.Id,
                CatalogVariant = variant.Id,
                Sources = [Source(variant.Repository, variant.Revision, variant.Files, "primary"), .. plan.Source.Companions.Select(companion => Source(companion.Repository, companion.Revision, companion.Files, string.Join(",", companion.AllRoles)))],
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
        var entry = plan.Entry;
        var variant = plan.Variant;
        var level = entry.LevelOf(variant);
        var summary = variant.Verification is { Length: > 0 } note ? $"{note} Model: {entry.Verification.Summary}" : entry.Verification.Summary;
        if (plan.Quantize is { } mix)
        {
            var matrix = importance?.Describe() ?? (plan.Calibrate ? "with an importance matrix" : "no importance matrix");
            var quantized = $"Quantized by Sharplight to {mix.Name} (llama-quantize's rules, {matrix}) from {variant.Repository} ({variant.Label})";
            if (plan.Verified is { Length: > 0 } comparison)
            {
                summary = $"{quantized}; the quantized weights were compared with the source: {comparison} Source: {summary}";
            }
            else
            {
                level = level == CatalogLevel.Verified ? CatalogLevel.Partial : level;
                summary = $"{quantized}; the quantized weights were not compared with the reference. Source: {summary}";
            }
        }

        return new PackageVerification
        {
            Level = LevelName(level),
            Reference = entry.Verification.Reference,
            Summary = summary,
            Providers = entry.Verification.Providers,
            Date = entry.Verification.Date,
            PackageCheck = new PackageCheck { Loaded = true },
        };
    }

    /// <summary>The variant's place in its model group (the feed model).</summary>
    /// <param name="plan">The feed variant.</param>
    /// <param name="inspection">The built package.</param>
    /// <param name="file">The package file.</param>
    /// <returns>The group.</returns>
    public static PackageGroup Group(FeedBuildPlan plan, PackageInspection inspection, PackageFile file)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(inspection);
        ArgumentNullException.ThrowIfNull(file);
        double? bits = inspection.Parameters > 0 && inspection.WeightBytes > 0 ? Math.Round(inspection.WeightBytes * 8.0 / inspection.Parameters, 2) : null;
        return new PackageGroup
        {
            Id = plan.ModelId,
            Name = plan.ModelName,
            Variant = plan.VariantId,
            Label = plan.Label,
            Format = plan.Variant.Format,
            Quantization = plan.Quantization,
            BitsPerWeight = bits,
            Recommended = plan.Recommended,
            Quality = plan.Quality,
            QualityNote = plan.QualityNote,
            Reference = plan.Reference,
            Size = file.Size,
            SourceSize = plan.Source.TotalBytes,
        };
    }

    /// <summary>
    /// Memory per device kind: the package's weights, the overhead (activations of a prefill batch plus the runtime, at least what the
    /// catalog's estimate leaves beyond the weights) and, for decoders, the per-slot state at the default and the maximum context with the
    /// KV bytes per token. The same figures are given for <c>gpu</c> and <c>cpu</c>: the engine keeps one copy of the weights on the device
    /// that runs them.
    /// </summary>
    /// <param name="catalogMemoryBytes">The catalog's memory estimate of the source (<see cref="CatalogVariant.MemoryBytes"/>), or 0.</param>
    /// <param name="inspection">The built package.</param>
    /// <returns>The requirements; empty when neither the package nor the catalog give a figure.</returns>
    public static IReadOnlyList<MemoryRequirement> Memory(long catalogMemoryBytes, PackageInspection inspection)
    {
        ArgumentNullException.ThrowIfNull(inspection);
        var context = inspection.Context;
        if (catalogMemoryBytes <= 0 && context is null)
        {
            return [];
        }

        long catalogOverhead = Math.Max(0, catalogMemoryBytes - inspection.WeightBytes);
        long overhead = context is null ? catalogOverhead : Math.Max(context.ActivationBytes + RuntimeBytes, catalogOverhead - context.DefaultBytes);
        MemoryRequirement For(string device) => new()
        {
            Device = device,
            Weights = inspection.WeightBytes,
            Overhead = overhead,
            PerSlotContext = context is null ? null : new SlotContextMemory { Tokens = context.DefaultTokens, Bytes = context.DefaultBytes },
            PerSlotContextMax = context is null ? null : new SlotContextMemory { Tokens = context.MaxTokens, Bytes = context.MaxBytes },
            KvBytesPerToken = context?.KvBytesPerToken,
            StateBytesPerSlot = context?.StateBytesPerSlot,
            ExpertWeights = inspection.Experts?.Bytes,
            ExpertBytesPerToken = inspection.Experts?.BytesPerToken,
        };
        return [For("gpu"), For("cpu")];
    }

    private static string LevelName(CatalogLevel level) => level switch
    {
        CatalogLevel.VerifiedTiny => "verified-tiny",
        _ => level.ToString().ToLowerInvariant(),
    };

    /// <summary>Tasks, capabilities and modalities of a catalog entry.</summary>
    /// <param name="entry">Catalog entry.</param>
    /// <returns>The model description parts.</returns>
    public static (IReadOnlyList<string> Tasks, IReadOnlyList<string> Capabilities, PackageModalities Modalities) Describe(CatalogEntry entry)
    {
        ArgumentNullException.ThrowIfNull(entry);
        var capabilities = entry.Tags.Where(tag => CapabilityTags.Contains(tag, StringComparer.Ordinal)).ToList();
        switch (entry.Kind)
        {
            case "text-generation":
                capabilities.Add(PackageCapabilities.StructuredOutput);
                var input = capabilities.Contains(PackageCapabilities.Vision) ? new[] { "text", "image" } : ["text"];
                return ([PackageTasks.Chat, PackageTasks.Completion], capabilities, new PackageModalities { Input = input, Output = ["text"] });
            case "reranker":
                return ([PackageTasks.Rerank], capabilities, new PackageModalities { Input = ["text"], Output = ["score"] });
            case "text-classification" or "zero-shot-classification":
                return ([TaskOfKind[entry.Kind]], capabilities, new PackageModalities { Input = ["text"], Output = ["labels"] });
            case "token-classification":
                return ([PackageTasks.TokenClassification], capabilities, new PackageModalities { Input = ["text"], Output = ["entities"] });
            case "embeddings":
                return ([PackageTasks.Embedding], capabilities, new PackageModalities { Input = ["text"], Output = ["embedding"] });
            case "multi-vector-embedding":
                // Late interaction is served on the embedding routes; visual models (ColPali) embed page images.
                var sources = capabilities.Contains(PackageCapabilities.Vision) ? new[] { "text", "image" } : ["text"];
                return ([PackageTasks.Embedding], capabilities, new PackageModalities { Input = sources, Output = ["embedding"] });
            case "speech-recognition":
                return ([PackageTasks.Transcription], capabilities, new PackageModalities { Input = ["audio"], Output = ["text"] });
            case "speech-synthesis":
                return ([PackageTasks.Speech], capabilities, new PackageModalities { Input = ["text"], Output = ["audio"] });
            case "voice-activity":
                return ([PackageTasks.VoiceActivity], capabilities, new PackageModalities { Input = ["audio"], Output = ["segments"] });
            case "video-enhancement":
                return ([PackageTasks.VideoEnhancement], capabilities, new PackageModalities { Input = ["video", "image"], Output = ["video", "image"] });
            case "3d-generation":
                return ([PackageTasks.ThreeDGeneration], capabilities, new PackageModalities { Input = ["image"], Output = ["mesh"] });
            default:
                return ([TaskOfKind.GetValueOrDefault(entry.Kind, entry.Kind)], capabilities, new PackageModalities());
        }
    }

    private static ProvenanceSource Source(string repository, string revision, IReadOnlyList<CatalogFile> files, string role) => new()
    {
        Repository = repository,
        Revision = revision,
        Role = role,
        Files = [.. files.Select(file => new ProvenanceFile { Path = file.Path, Size = file.Size, Sha256 = file.Sha256, GitOid = file.GitOid })],
    };
}
