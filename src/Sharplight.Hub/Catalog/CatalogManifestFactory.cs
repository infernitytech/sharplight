using Sharplight.ModelFeed;
using Sharplight.ModelFeed.Versioning;

namespace Sharplight.Hub.Catalog;

/// <summary>
/// The package manifest of a converted verified-catalog variant: the model description by catalog kind (tasks, capabilities, modalities), the license
/// table, the verification text, the provenance and the memory and kernel requirements from the inspected package (<see cref="CatalogPackageInspector"/>).
/// The model feed's tool builds feed manifests from these parts, and hosts that convert catalog variants themselves (Sharplight Server) call
/// <see cref="Create"/>, so a local conversion is described like the feed package of the same variant.
/// </summary>
public static class CatalogManifestFactory
{
    /// <summary>Runtime allowance in the overhead (command buffers, staging, tokenizer, host buffers).</summary>
    public const long RuntimeBytes = 384L << 20;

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
        ["bio-sequence"] = PackageTasks.BioSequence,
        ["protein-structure"] = PackageTasks.ProteinStructure,
    };

    private static readonly string[] CapabilityTags = [PackageCapabilities.Tools, PackageCapabilities.Reasoning, PackageCapabilities.Vision, PackageCapabilities.Audio];

    /// <summary>
    /// The manifest of a catalog variant converted as the catalog installs it (no re-quantization): the catalog's display, group, publisher, license
    /// (with the entry's notice as attribution), model description and verification, the package's memory (<see cref="Memory"/>) and kernels
    /// (<see cref="PackageWeightKernels"/>), the provenance of the variant and its companions, and <paramref name="file"/>.
    /// </summary>
    /// <param name="plan">The variant with its companions.</param>
    /// <param name="inspection">The converted package.</param>
    /// <param name="file">The package file (name, size, hashes).</param>
    /// <param name="options">Id, version, packager, tool, engine and time.</param>
    /// <returns>The manifest.</returns>
    public static PackageManifest Create(CatalogInstallPlan plan, CatalogPackageInspection inspection, PackageFile file, CatalogManifestOptions options)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(inspection);
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(options);
        var entry = plan.Entry;
        var variant = plan.Variant;
        var (tasks, capabilities, modalities) = Describe(entry, inspection);
        var license = CatalogLicenseTable.Describe(entry.License, entry.Gated);
        return new PackageManifest
        {
            Id = options.Id,
            Version = options.Version,
            Display = new PackageDisplay { Name = entry.Name, Variant = variant.Label, Family = entry.Family.Length == 0 ? null : entry.Family, Tags = Tags(entry, inspection) },
            Group = new PackageGroup
            {
                Id = entry.Id,
                Name = entry.Name,
                Variant = variant.Id,
                Label = variant.Label,
                Format = variant.Format,
                Quantization = variant.Quantization,
                BitsPerWeight = BitsPerWeight(inspection),
                Recommended = variant.Recommended,
                Quality = variant.Quality,
                QualityNote = variant.QualityNote,
                Reference = entry.ReferencePrecision,
                Size = file.Size,
                SourceSize = plan.TotalBytes,
            },
            Publisher = entry.Publisher is { } publisher ? new PackagePublisher { Name = publisher.Name, CountryOfOrigin = publisher.CountryOfOrigin, Url = publisher.Url } : null,
            Packager = options.Packager,
            License = license is not null && entry.LicenseNotice is { Length: > 0 } notice ? license with { Attribution = notice } : license,
            Model = new PackageModel
            {
                Kind = entry.Kind,
                Tasks = tasks,
                Capabilities = capabilities,
                Architecture = entry.Architecture ?? inspection.Architecture,
                Parameters = inspection.Parameters > 0 ? inspection.Parameters : null,
                Quantization = variant.Quantization,
                ContextLength = inspection.ContextLength,
                EmbeddingDimensions = inspection.EmbeddingDimensions,
                Modalities = modalities,
                Defaults = inspection.HasChatTemplate ? new PackageDefaults { ChatTemplate = "embedded" } : null,
            },
            Requirements = new PackageRequirements
            {
                Engine = EngineRange(options.EngineVersion),
                PackageFormat = inspection.FormatVersion,
                Kernels = PackageWeightKernels.For(inspection.WeightTypes),
                Memory = Memory(variant.MemoryBytes, inspection),
                Disk = file.Size,
            },
            Provenance = new PackageProvenance
            {
                CatalogEntry = entry.Id,
                CatalogVariant = variant.Id,
                Sources = Sources(plan),
                Converter = new ConverterInfo { Engine = options.EngineVersion, Tool = options.Tool, Options = new Dictionary<string, string> { ["optimize"] = "true" } },
                Built = options.Built,
            },
            Verification = Verification(entry, variant),
            Files = [file],
            Notes = entry.Notes,
        };
    }

    /// <summary>The engine requirement for packages an engine version converted: <c>&gt;=major.minor.0</c>, or <see langword="null"/> when the version is not a semantic version.</summary>
    /// <param name="engineVersion">The engine version, or <see langword="null"/>.</param>
    /// <returns>The range.</returns>
    public static string? EngineRange(string? engineVersion) =>
        engineVersion is not null && SemanticVersion.TryParse(engineVersion, out var engine) ? $">={engine.Major}.{engine.Minor}.0" : null;

    /// <summary>Bits per weight of a package (weight bytes · 8 / parameters, two decimals), or <see langword="null"/> when either is unknown.</summary>
    /// <param name="inspection">The package.</param>
    /// <returns>The bits.</returns>
    public static double? BitsPerWeight(CatalogPackageInspection inspection)
    {
        ArgumentNullException.ThrowIfNull(inspection);
        return inspection.Parameters > 0 && inspection.WeightBytes > 0 ? Math.Round(inspection.WeightBytes * 8.0 / inspection.Parameters, 2) : null;
    }

    /// <summary>The verification of a catalog variant as converted from its own files: the catalog's level and summary (the variant's note first).</summary>
    /// <param name="entry">The entry.</param>
    /// <param name="variant">The variant.</param>
    /// <returns>The verification.</returns>
    public static PackageVerification Verification(CatalogEntry entry, CatalogVariant variant)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentNullException.ThrowIfNull(variant);
        return new PackageVerification
        {
            Level = LevelName(entry.LevelOf(variant)),
            Reference = entry.Verification.Reference,
            Summary = variant.Verification is { Length: > 0 } note ? $"{note} Model: {entry.Verification.Summary}" : entry.Verification.Summary,
            Providers = entry.Verification.Providers,
            Date = entry.Verification.Date,
            PackageCheck = new PackageCheck { Loaded = true },
        };
    }

    /// <summary>The manifest name of a catalog level (<c>verified</c>, <c>verified-tiny</c>, <c>partial</c>, ...).</summary>
    /// <param name="level">The level.</param>
    /// <returns>The name.</returns>
    public static string LevelName(CatalogLevel level) => level switch
    {
        CatalogLevel.VerifiedTiny => "verified-tiny",
        _ => level.ToString().ToLowerInvariant(),
    };

    /// <summary>
    /// Memory per device kind: the package's weights, the overhead (activations of a prefill batch, a multimodal chat model's media towers' workspace once
    /// (<see cref="CatalogPackageInspection.Media"/>, #2758; its growth per image token of the host's budget as <c>imageInput</c>, #2985) plus the runtime, at least what the
    /// catalog's estimate leaves beyond the weights; for text embedders and rerankers the measured activations of a pass of the longest input plus
    /// the runtime, with their growth per token as <c>longestInput</c>, #2722) and, for decoders, the per-slot state at the default and the maximum context with the
    /// KV bytes per token and the routed experts. The same figures are given for <c>gpu</c> and <c>cpu</c>: the engine keeps one copy of the
    /// weights on the device that runs them.
    /// </summary>
    /// <param name="catalogMemoryBytes">The catalog's memory estimate of the source (<see cref="CatalogVariant.MemoryBytes"/>), or 0 (a re-quantized package is sized from itself).</param>
    /// <param name="inspection">The built package.</param>
    /// <returns>The requirements; empty when neither the package nor the catalog give a figure.</returns>
    public static IReadOnlyList<MemoryRequirement> Memory(long catalogMemoryBytes, CatalogPackageInspection inspection)
    {
        ArgumentNullException.ThrowIfNull(inspection);
        var context = inspection.Context;
        var encoder = inspection.Encoder;
        if (catalogMemoryBytes <= 0 && context is null && encoder is null)
        {
            return [];
        }

        long catalogOverhead = Math.Max(0, catalogMemoryBytes - inspection.WeightBytes);
        // A text embedder / reranker holds the activations of a pass of its longest input (#2707, #2722): measured, not the catalog's estimate, which
        // predates passes beyond the batch tokens.
        long overhead = encoder is not null ? encoder.MaxActivationBytes + RuntimeBytes
            : context is null ? catalogOverhead
            : Math.Max(context.ActivationBytes + (inspection.Media?.Bytes ?? 0) + RuntimeBytes, catalogOverhead - context.DefaultBytes);
        var longestInput = encoder is { BytesPerToken: > 0 }
            ? new InputActivationMemory { Tokens = encoder.MaxTokens, BatchTokens = encoder.BatchTokens, BytesPerToken = encoder.BytesPerToken }
            : null;
        // The vision encoder's growth with the host's image token budget (#2985): overhead counts the engine's default.
        var imageInput = context is not null && inspection.Media?.VisionGrowth is { } growth
            ? new ImageInputMemory { Tokens = growth.Tokens, MinTokens = growth.MinTokens, BytesPerToken = growth.BytesPerToken }
            : null;
        MemoryRequirement For(string device) => new()
        {
            Device = device,
            Weights = inspection.WeightBytes,
            Overhead = overhead,
            LongestInput = longestInput,
            ImageInput = imageInput,
            PerSlotContext = context is null ? null : new SlotContextMemory { Tokens = context.DefaultTokens, Bytes = context.DefaultBytes },
            PerSlotContextMax = context is null ? null : new SlotContextMemory { Tokens = context.MaxTokens, Bytes = context.MaxBytes },
            KvBytesPerToken = context?.KvBytesPerToken,
            StateBytesPerSlot = context?.StateBytesPerSlot,
            ExpertWeights = inspection.Experts?.Bytes,
            ExpertBytesPerToken = inspection.Experts?.BytesPerToken,
        };
        return [For("gpu"), For("cpu")];
    }

    /// <summary>
    /// Tasks, capabilities and modalities of a package built from a catalog entry: <see cref="Describe(CatalogEntry)"/>, without the <c>vision</c>
    /// capability (and the image input) for a chat package the inspection found no vision tower in (<see cref="CatalogPackageInspection.HasVisionTower"/>,
    /// #2080), and without <c>audio</c> (and the audio input) for one without an audio tower (<see cref="CatalogPackageInspection.HasAudioTower"/>, #2154).
    /// </summary>
    /// <param name="entry">Catalog entry.</param>
    /// <param name="inspection">The built package.</param>
    /// <returns>The model description parts.</returns>
    public static (IReadOnlyList<string> Tasks, IReadOnlyList<string> Capabilities, PackageModalities Modalities) Describe(CatalogEntry entry, CatalogPackageInspection inspection)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentNullException.ThrowIfNull(inspection);
        var (tasks, capabilities, modalities) = Describe(entry);
        if (LacksVisionTower(entry, inspection))
        {
            capabilities = [.. capabilities.Where(capability => capability != PackageCapabilities.Vision)];
            modalities = modalities with { Input = [.. modalities.Input.Where(input => input != "image")] };
        }

        if (LacksAudioTower(entry, inspection))
        {
            capabilities = [.. capabilities.Where(capability => capability != PackageCapabilities.Audio)];
            modalities = modalities with { Input = [.. modalities.Input.Where(input => input != "audio")] };
        }

        return (tasks, capabilities, modalities);
    }

    /// <summary>The display tags of a package built from a catalog entry: the entry's tags, without <c>vision</c> / <c>audio</c> when <see cref="Describe(CatalogEntry, CatalogPackageInspection)"/> drops the capability.</summary>
    /// <param name="entry">Catalog entry.</param>
    /// <param name="inspection">The built package.</param>
    /// <returns>The tags.</returns>
    public static IReadOnlyList<string> Tags(CatalogEntry entry, CatalogPackageInspection inspection)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentNullException.ThrowIfNull(inspection);
        bool vision = LacksVisionTower(entry, inspection);
        bool audio = LacksAudioTower(entry, inspection);
        return vision || audio
            ? [.. entry.Tags.Where(tag => !(vision && tag == PackageCapabilities.Vision) && !(audio && tag == PackageCapabilities.Audio))]
            : entry.Tags;
    }

    // A chat model's images go through its vision tower; other kinds with the tag (visual embedding models) take images in their main graphs.
    private static bool LacksVisionTower(CatalogEntry entry, CatalogPackageInspection inspection) =>
        entry.Kind == "text-generation" && inspection.HasVisionTower == false;

    // A chat model's recordings go through its audio tower.
    private static bool LacksAudioTower(CatalogEntry entry, CatalogPackageInspection inspection) =>
        entry.Kind == "text-generation" && inspection.HasAudioTower == false;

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
                string[] input = ["text", .. capabilities.Contains(PackageCapabilities.Vision) ? ["image"] : Array.Empty<string>(),
                    .. capabilities.Contains(PackageCapabilities.Audio) ? ["audio"] : Array.Empty<string>()];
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
            case "bio-sequence":
                return ([PackageTasks.BioSequence], capabilities, new PackageModalities { Input = ["sequence"], Output = ["embedding", "scores"] });
            case "protein-structure":
                return ([PackageTasks.ProteinStructure], capabilities, new PackageModalities { Input = ["sequence"], Output = ["structure", "scores"] });
            default:
                return ([TaskOfKind.GetValueOrDefault(entry.Kind, entry.Kind)], capabilities, new PackageModalities());
        }
    }

    /// <summary>The provenance sources of a plan: the variant (<c>primary</c>) and its companions (their roles).</summary>
    /// <param name="plan">The plan.</param>
    /// <returns>The sources.</returns>
    public static IReadOnlyList<ProvenanceSource> Sources(CatalogInstallPlan plan)
    {
        ArgumentNullException.ThrowIfNull(plan);
        return [Source(plan.Variant, "primary"), .. plan.Companions.Select(companion => Source(companion, string.Join(",", companion.AllRoles)))];
    }

    /// <summary>The provenance source of a file set.</summary>
    /// <param name="set">The variant or companion.</param>
    /// <param name="role">Its role.</param>
    /// <returns>The source.</returns>
    public static ProvenanceSource Source(CatalogFileSet set, string role)
    {
        ArgumentNullException.ThrowIfNull(set);
        return new ProvenanceSource
        {
            Repository = set.Repository,
            Revision = set.Revision,
            Role = role,
            Files = [.. set.Files.Select(file => new ProvenanceFile { Path = file.Path, Size = file.Size, Sha256 = file.Sha256, GitOid = file.GitOid })],
        };
    }
}
