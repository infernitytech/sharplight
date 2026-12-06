using Sharplight.Import.PyTorch;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face checkpoint importer: a directory with <c>config.json</c>, <c>*.safetensors</c> shards and tokenizer
/// files is translated to the same canonical <see cref="ModelSource"/> a GGUF conversion would yield, so
/// architecture adapters run unchanged. Per-architecture knowledge (hyper-parameter and tensor name maps) is selected by the
/// config's <c>model_type</c>; Hugging Face naming stays inside this assembly.
/// </summary>
/// <remarks>
/// Register the importer with <c>services.AddHuggingFaceImporter()</c> to let the <see cref="ModelLoader"/> open checkpoint
/// directories, or call <see cref="Open"/> directly. Weights are zero-copy views over the memory-mapped safetensors
/// shards where names are the only change, and lazily derived otherwise.
/// </remarks>
/// <param name="options">Import options used when opened through the <see cref="ModelLoader"/>; null for the defaults.</param>
/// <param name="torch">The configured pickle limits (<see cref="TorchCheckpointOptions"/> from the container), or <see langword="null"/> for the defaults.</param>
public sealed class HuggingFaceImporter(HuggingFaceImportOptions? options = null, TorchCheckpointOptions? torch = null) : IModelImporter
{
    /// <summary>Subfolder with the conventional transformers tokenizer when the model folder's own needs remote code (Qwen4).</summary>
    private const string CompatTokenizerFolder = "tokenizer-compat";

    /// <inheritdoc/>
    public string Format => ModelFormats.Safetensors;

    /// <inheritdoc/>
    /// <remarks>
    /// Judges the checkpoint from its <c>config.json</c> (and <c>hf_quant_config.json</c>): the model type's mapping, the quantization method and the
    /// mapping's checks of the hyper-parameters; from a model type alone (and a quantization method) only those are judged.
    /// </remarks>
    public ModelInspection? Inspect(ModelInspectionSource source) => HfInspector.Inspect(source);

    /// <inheritdoc/>
    /// <remarks>True for a directory (or a <c>.safetensors</c> file inside one) that holds <c>config.json</c> and at least one <c>*.safetensors</c> file (a Decision 2.0 package keeps its weights in <c>backbone/</c>) or PyTorch <c>pytorch_model*.bin</c> shard (read through the restricted unpickler); also a Prismatic VLA training run (<c>config.json</c> and <c>checkpoints/step-*.pt</c>, or one of those checkpoints).</remarks>
    public bool CanOpen(string path)
    {
        try
        {
            string? dir = ResolveDirectory(path);
            return dir != null && (IsMistralForm(path, dir) || File.Exists(Path.Combine(dir, "config.json"))
                   && (SafetensorsCheckpoint.HasWeights(dir) || HfDecisionPackage.Find(dir) != null || PrismaticVlaHfMapping.Checkpoint(dir) != null));
        }
        catch (InvalidDataException)
        {
            return false;
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }

    ModelSource IModelImporter.Open(string path) => Open(path, options, torch);

    /// <inheritdoc/>
    /// <remarks>The companions the checkpoint's architecture mapping finds in its folder (the codec of a Qwen3-TTS model).</remarks>
    public IReadOnlyDictionary<string, string> FindCompanions(string path)
    {
        string? dir = ResolveDirectory(path);
        if (dir is null || !File.Exists(Path.Combine(dir, "config.json")) || IsMistralForm(path, dir))
        {
            return new Dictionary<string, string>();
        }

        using var config = HfConfig.Load(dir);
        return HfArchitectureMappings.Find(config)?.FindCompanions(dir) ?? new Dictionary<string, string>();
    }

    /// <inheritdoc/>
    /// <remarks>The paired models the checkpoint's architecture mapping finds in its folder (Qwen2.5-Omni's talker and token2wav, #1029).</remarks>
    public IReadOnlyDictionary<string, string> FindPairedModels(string path)
    {
        try
        {
            string? dir = ResolveDirectory(path);
            if (dir is null || !File.Exists(Path.Combine(dir, "config.json")) || IsMistralForm(path, dir))
            {
                return new Dictionary<string, string>();
            }

            using var config = HfConfig.Load(dir);
            return HfArchitectureMappings.Find(config)?.FindPairedModels(dir) ?? new Dictionary<string, string>();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidDataException or System.Text.Json.JsonException)
        {
            return new Dictionary<string, string>();
        }
    }

    private static string? ResolveDirectory(string path)
    {
        if (Directory.Exists(path))
        {
            return Path.GetFullPath(path);
        }

        // Inkling 2's DSpark drafter (#918) and DeepSeek-V4's (#890): <target>/mtp.safetensors, also when the drafter is bundled into the shards and the file
        // does not exist.
        if (IsInkling2DrafterPath(path) && Path.GetDirectoryName(Path.GetFullPath(path)) is { } parent && File.Exists(Path.Combine(parent, "config.json")))
        {
            return parent;
        }

        // A Prismatic VLA run's training checkpoint (<run>/checkpoints/step-*.pt): the run folder.
        if (File.Exists(path) && path.EndsWith(".pt", StringComparison.OrdinalIgnoreCase) && Path.GetDirectoryName(Path.GetFullPath(path)) is { } checkpoints
            && Path.GetFileName(checkpoints) == "checkpoints" && Path.GetDirectoryName(checkpoints) is { } run && File.Exists(Path.Combine(run, "config.json")))
        {
            return run;
        }

        if (File.Exists(path) && (path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || Path.GetFileName(path) == HfConfig.MistralParamsFile
                                || Path.GetFileName(path).StartsWith("pytorch_model", StringComparison.OrdinalIgnoreCase) && path.EndsWith(".bin", StringComparison.OrdinalIgnoreCase)))
        {
            return Path.GetDirectoryName(Path.GetFullPath(path));
        }

        return null;
    }

    private static bool IsInkling2DrafterPath(string path)
        => Path.GetFileName(path) == Inkling2DsparkHfMapping.DrafterFile && !Directory.Exists(path);

    /// <summary>
    /// Whether <paramref name="path"/> names Mistral's native form of the checkpoint in <paramref name="dir"/> (<c>params.json</c> and
    /// <c>consolidated*.safetensors</c>: DSpark drafters, <see cref="MistralDsparkHfMapping"/>, and Mistral Large 4 targets without one): the
    /// <c>params.json</c> file itself, or a folder that has no <c>config.json</c>.
    /// </summary>
    private static bool IsMistralForm(string path, string dir)
        => File.Exists(Path.Combine(dir, HfConfig.MistralParamsFile)) && SafetensorsCheckpoint.HasConsolidated(dir)
           && (Path.GetFileName(path) == HfConfig.MistralParamsFile || (Directory.Exists(path) && !File.Exists(Path.Combine(dir, "config.json"))));

    /// <summary>Opens a Hugging Face checkpoint directory (or any <c>.safetensors</c> file inside one).</summary>
    /// <param name="path">
    /// The checkpoint directory, or a <c>.safetensors</c> file whose directory is the checkpoint. Mistral's native form (<c>params.json</c> +
    /// <c>consolidated*.safetensors</c>) is read for DSpark drafters and Mistral Large 4 targets: give the <c>params.json</c> file, or a folder without
    /// <c>config.json</c>. A params.json with <c>mtp.dspark</c> opens as the drafter; its target then opens through config.json (the release has one).
    /// </param>
    /// <param name="options">Import options; null for <see cref="HuggingFaceImportOptions.Default"/>.</param>
    /// <param name="torch">The configured pickle limits (<see cref="TorchCheckpointOptions"/> from the container), or <see langword="null"/> for the defaults.</param>
    /// <returns>
    /// A model source named after the directory. It owns the memory-mapped shards; dispose it to unmap them.
    /// </returns>
    /// <exception cref="FileNotFoundException"><paramref name="path"/> is neither a directory nor a <c>.safetensors</c> file, or the checkpoint has no shards.</exception>
    /// <exception cref="NotSupportedException">
    /// Tensors have no canonical mapping, or the mapping rejects the checkpoint's hyper-parameters or features (as
    /// <see cref="HfSupport.Validate"/> reports them).
    /// </exception>
    /// <exception cref="UnsupportedArchitectureException">The <c>model_type</c> has no mapping.</exception>
    /// <exception cref="UnsupportedWeightFormatException">The checkpoint is quantized with a method the importer does not read (see <see cref="HfSupport.GetQuantizationSupport"/>).</exception>
    public static ModelSource Open(string path, HuggingFaceImportOptions? options = null, TorchCheckpointOptions? torch = null)
    {
        options ??= HuggingFaceImportOptions.Default;
        string dir = ResolveDirectory(path) ?? throw new FileNotFoundException($"'{path}' is neither a directory nor a .safetensors file.");
        HfConfig? translated = null;
        if (IsMistralForm(path, dir))
        {
            // Mistral's native form: the DSpark drafter when params.json describes one (mtp.dspark), else a Mistral Large 4 target translated to the
            // transformers config its release's config.json holds (#928).
            using var mistral = HfConfig.LoadMistral(dir);
            if (!mistral.IsMistralLarge4Params || MistralDsparkHfMapping.IsDrafter(mistral))
            {
                return OpenMistral(path, dir, mistral);
            }

            translated = mistral.ToMistralLarge4Transformers();
        }

        if (translated is null && IsInkling2DrafterPath(path))
        {
            using var target = HfConfig.Load(dir);
            if (Inkling2DsparkHfMapping.MtpConfig(target) is not null)
            {
                return OpenInkling2Drafter(path, dir, target, torch);
            }

            if (DeepseekV4DsparkHfMapping.HasDrafter(target))
            {
                return OpenDeepseekV4Drafter(path, dir, target, torch);
            }
        }

        // A Decision 2.0 package keeps the backbone checkpoint in a subdirectory and the span scoring head beside it.
        var decision = translated is null ? HfDecisionPackage.Find(dir) : null;
        string weightsDir = decision?.BackboneDirectory ?? dir;
        using var config = translated ?? HfConfig.Load(weightsDir);
        config.Torch = torch;
        var mapping = HfArchitectureMappings.Find(config)
            ?? throw new UnsupportedArchitectureException(config.ModelType ?? string.Join(", ", config.Architectures),
                $"Hugging Face model_type '{config.ModelType}' ({string.Join(", ", config.Architectures)}) is not supported. " +
                $"Supported: {string.Join(", ", HfArchitectureMappings.All.SelectMany(m => m.ModelTypes))}.");
        RejectUnsupportedQuantization(config, dir);
        if (mapping.Validate(config).ToList() is { Count: > 0 } problems)
        {
            throw new NotSupportedException($"{dir}: {string.Join(" ", problems)}");
        }

        // A Prismatic VLA run keeps its weights in a training checkpoint (checkpoints/step-*.pt, the state dicts under "model").
        var checkpoint = config.ModelType == PrismaticVlaHfMapping.ModelType && PrismaticVlaHfMapping.Checkpoint(dir, path) is { } trainingCheckpoint
            ? SafetensorsCheckpoint.OpenFiles(dir, [trainingCheckpoint], PrismaticVlaHfMapping.CheckpointOptions(torch))
            : SafetensorsCheckpoint.Open(weightsDir, torch);
        List<IDisposable> owned = [checkpoint];
        try
        {
            // KRAFTON's releases (Raon-1 nano) ship the multi-token-prediction block beside the model, in mtp/ with an mtp_config.json.
            if (options.IncludeMultiTokenPredictionLayers && File.Exists(Path.Combine(weightsDir, "mtp", "mtp_config.json"))
                && Path.Combine(weightsDir, "mtp", "model.safetensors") is var mtpFile && File.Exists(mtpFile))
            {
                checkpoint.AddSideFile(mtpFile);
            }

            foreach (var (sidePath, sidePrefix) in mapping.SideCheckpoints(config, weightsDir))
            {
                checkpoint.AddSideFile(sidePath, sidePrefix, torch);
            }

            var md = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Architecture] = mapping.Architecture,
                [CanonicalKeys.Name] = new DirectoryInfo(dir).Name,
            };
            if (config.ModelType is { } modelType)
            {
                md[CanonicalKeys.SourceArchitecture] = modelType;
            }

            foreach (var (k, v) in mapping.MapHyperParameters(config, options))
            {
                md[k] = v;
            }

            if (decision != null)
            {
                decision.AddHyperParameters(md);
            }

            // Cloudflare Clef: a joint schema head beside the checkpoint.
            bool jointHead = HfJointSchemaHead.IsPresent(dir);
            if (jointHead)
            {
                HfJointSchemaHead.AddHyperParameters(md, dir);
            }

            // EAGLE-3 drafters ship without a tokenizer: they use their target's.
            if (mapping.NeedsTokenizer && (!Eagle3HfMapping.IsDrafter(config) || File.Exists(Path.Combine(dir, "tokenizer.json"))))
            {
                HfTokenizerTranslator.AddTo(md, TokenizerFolder(dir, weightsDir), config);
            }
            HfSentenceTransformers.AddTo(md, dir, config);
            mapping.AddMetadata(md, config, dir);

            using var modelOpt = ModelOptQuantization(dir);
            System.Text.Json.JsonElement? modelOptQuantization = modelOpt is not null && modelOpt.RootElement.TryGetProperty("quantization", out var q) ? q : null;
            if (HfKvCacheScheme.Declared(config, modelOpt?.RootElement) is { } kvCacheQuantization)
            {
                md[CanonicalKeys.KvCacheQuantization] = kvCacheQuantization;
                if (kvCacheQuantization == HfKvCacheScheme.Fp8)
                {
                    bool unit = HfKvCacheScheme.UnitScales(checkpoint.Tensors);
                    md[CanonicalKeys.KvCacheUnitScales] = unit;
                    if (!unit && HfKvCacheScheme.PerLayerScales(checkpoint.Tensors) is { } perLayer)
                    {
                        md[CanonicalKeys.KvCacheKeyScales] = perLayer.Keys;
                        md[CanonicalKeys.KvCacheValueScales] = perLayer.Values;
                    }
                }
            }

            var weights = HfQuantizedHead.Apply(mapping.MapWeights(config, HfQuantizedWeights.Resolve(config, checkpoint.Tensors, modelOptQuantization), options), options);
            if (decision != null)
            {
                weights = weights.Concat(decision.HeadWeights(owned)).ToDictionary(StringComparer.Ordinal);
            }

            if (jointHead)
            {
                weights = weights.Concat(HfJointSchemaHead.Weights(dir, owned)).ToDictionary(StringComparer.Ordinal);
            }

            var dense = HfSentenceTransformers.DenseWeights(dir, owned);
            if (dense.Count > 0)
            {
                weights = weights.Concat(dense).ToDictionary(StringComparer.Ordinal);
            }

            var sparseQuery = HfSentenceTransformers.SparseQueryWeights(dir, owned);
            if (sparseQuery.Count > 0)
            {
                weights = weights.Concat(sparseQuery).ToDictionary(StringComparer.Ordinal);
            }

            return new ModelSource
            {
                Format = ModelFormats.Safetensors,
                Architecture = mapping.Architecture,
                Metadata = md,
                Weights = weights,
                Attachments = mapping.MapAttachments(config, dir),
                OwnedResources = owned,
                Path = path,
            };
        }
        catch
        {
            foreach (var resource in owned)
            {
                resource.Dispose();
            }

            throw;
        }
    }

    /// <summary>
    /// Opens Mistral's native form (<c>params.json</c>, <c>consolidated*.safetensors</c>) of a DSpark drafter (<c>mtp.dspark</c>), with the shards that
    /// hold its <c>mtp_dspark.*</c> tensors (Mistral Large 4 targets without a drafter go through the transformers path, see <see cref="Open"/>).
    /// </summary>
    private static ModelSource OpenMistral(string path, string dir, HfConfig config)
    {
        if (HfArchitectureMappings.Find(config) is not { } mapping)
        {
            throw new UnsupportedArchitectureException("mistral",
                $"{dir}: Mistral's native format (params.json) is read only for DSpark drafters (mtp.dspark) and Mistral Large 4 targets; open the transformers checkpoint (config.json) instead.");
        }

        if (mapping.Validate(config).ToList() is { Count: > 0 } problems)
        {
            throw new NotSupportedException($"{dir}: {string.Join(" ", problems)}");
        }

        var checkpoint = SafetensorsCheckpoint.OpenConsolidated(dir, static name => name.StartsWith(MistralDsparkHfMapping.TensorPrefix, StringComparison.Ordinal));
        try
        {
            var md = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Architecture] = mapping.Architecture,
                [CanonicalKeys.Name] = new DirectoryInfo(dir).Name,
                [CanonicalKeys.SourceArchitecture] = MistralDsparkHfMapping.ModelType,
            };
            foreach (var (k, v) in mapping.MapHyperParameters(config, HuggingFaceImportOptions.Default))
            {
                md[k] = v;
            }

            var weights = mapping.MapWeights(config, checkpoint.Tensors, HuggingFaceImportOptions.Default);
            if (!weights.ContainsKey("fc.weight"))
            {
                throw new InvalidDataException($"{dir}: the consolidated shards hold no {MistralDsparkHfMapping.TensorPrefix}* tensors.");
            }

            return new ModelSource
            {
                Format = ModelFormats.Safetensors,
                Architecture = mapping.Architecture,
                Metadata = md,
                Weights = weights,
                Attachments = new Dictionary<string, IWeightSource>(),
                OwnedResources = [checkpoint],
                Path = path,
            };
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Opens Inkling 2's DSpark drafter (#918, <see cref="Inkling2DsparkHfMapping"/>) of the target checkpoint in <paramref name="dir"/>: the tensors of
    /// <c>mtp.safetensors</c> (vLLM's form) or the ones bundled at the top level of the shards (EXL3 <c>sc_*</c>), plus the target's unembed and embedding
    /// norm the drafter reads.
    /// </summary>
    private static ModelSource OpenInkling2Drafter(string path, string dir, HfConfig config, TorchCheckpointOptions? torch)
    {
        if (Inkling2DsparkHfMapping.Validate(config).ToList() is { Count: > 0 } problems)
        {
            throw new NotSupportedException($"{dir}: {string.Join(" ", problems)}");
        }

        RejectUnsupportedQuantization(config, dir);
        var checkpoint = SafetensorsCheckpoint.Open(dir, torch);
        try
        {
            // Without an index, the folder's shards already include mtp.safetensors.
            string file = Path.Combine(dir, Inkling2DsparkHfMapping.DrafterFile);
            if (File.Exists(file) && !checkpoint.Tensors.Values.Any(t => Path.GetFullPath(t.File.Path) == Path.GetFullPath(file)))
            {
                checkpoint.AddSideFile(file);
            }

            var md = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Architecture] = "dflash",
                [CanonicalKeys.Name] = new DirectoryInfo(dir).Name + "-dspark",
                [CanonicalKeys.SourceArchitecture] = "inkling2_dspark",
            };
            foreach (var (k, v) in Inkling2DsparkHfMapping.MapHyperParameters(config))
            {
                md[k] = v;
            }

            using var modelOpt = ModelOptQuantization(dir);
            System.Text.Json.JsonElement? modelOptQuantization = modelOpt is not null && modelOpt.RootElement.TryGetProperty("quantization", out var q) ? q : null;
            var weights = Inkling2DsparkHfMapping.MapWeights(config, HfQuantizedWeights.Resolve(config, checkpoint.Tensors, modelOptQuantization));
            return new ModelSource
            {
                Format = ModelFormats.Safetensors,
                Architecture = "dflash",
                Metadata = md,
                Weights = weights,
                Attachments = new Dictionary<string, IWeightSource>(),
                OwnedResources = [checkpoint],
                Path = path,
            };
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Opens the DSpark drafter (#890, <see cref="DeepseekV4DsparkHfMapping"/>) that deepseek-ai bundles into a DeepSeek-V4 / V4.1 checkpoint in
    /// <paramref name="dir"/>: its <c>mtp.N.*</c> tensors of the target's shards (FP8 / FP4 resolved as for the target).
    /// </summary>
    private static ModelSource OpenDeepseekV4Drafter(string path, string dir, HfConfig config, TorchCheckpointOptions? torch)
    {
        if (DeepseekV4DsparkHfMapping.Validate(config).ToList() is { Count: > 0 } problems)
        {
            throw new NotSupportedException($"{dir}: {string.Join(" ", problems)}");
        }

        RejectUnsupportedQuantization(config, dir);
        var checkpoint = SafetensorsCheckpoint.Open(dir, torch);
        try
        {
            var drafter = checkpoint.Tensors.Where(p => DeepseekV4DsparkHfMapping.IsDrafterTensor(p.Key)).ToDictionary(StringComparer.Ordinal);
            int stages = DeepseekV4DsparkHfMapping.Stages(config, drafter.Keys);
            if (drafter.Count == 0 || stages <= 0)
            {
                throw new InvalidDataException($"{dir}: the checkpoint's shards hold no DSpark drafter tensors (mtp.N.*).");
            }

            var md = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Architecture] = "dflash",
                [CanonicalKeys.Name] = new DirectoryInfo(dir).Name + "-dspark",
                [CanonicalKeys.SourceArchitecture] = DeepseekV4DsparkHfMapping.SourceArchitecture,
            };
            foreach (var (k, v) in DeepseekV4DsparkHfMapping.MapHyperParameters(config, stages))
            {
                md[k] = v;
            }

            var weights = DeepseekV4DsparkHfMapping.MapWeights(config, HfQuantizedWeights.Resolve(config, drafter, null), stages);
            return new ModelSource
            {
                Format = ModelFormats.Safetensors,
                Architecture = "dflash",
                Metadata = md,
                Weights = weights,
                Attachments = new Dictionary<string, IWeightSource>(),
                OwnedResources = [checkpoint],
                Path = path,
            };
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    /// <summary>Fails early, with the method's name, for checkpoints whose quantized weights cannot be read.</summary>
    /// <exception cref="UnsupportedWeightFormatException">The quantization method is not read.</exception>
    private static void RejectUnsupportedQuantization(HfConfig config, string dir)
    {
        using var modelOpt = ModelOptQuantization(dir);
        var quantization = HfSupport.AssessQuantization(config, modelOpt?.RootElement);
        if (quantization.Level == SupportLevel.Unsupported)
        {
            throw new UnsupportedWeightFormatException(quantization.Method!,
                $"{new DirectoryInfo(dir).Name}: weights quantized with {quantization.Method} are not supported (supported: unquantized, FP8, NVFP4, MXFP4, GPTQ, AWQ, compressed-tensors, bitsandbytes).");
        }
    }

    /// <summary>The parsed <c>hf_quant_config.json</c> of a ModelOpt checkpoint in <paramref name="dir"/>, or null when there is none.</summary>
    private static System.Text.Json.JsonDocument? ModelOptQuantization(string dir)
    {
        string path = Path.Combine(dir, "hf_quant_config.json");
        return File.Exists(path) ? System.Text.Json.JsonDocument.Parse(File.ReadAllText(path)) : null;
    }

    /// <summary>
    /// The folder with the tokenizer: the model folder, the weights folder, or for the text encoder of a diffusers pipeline
    /// (<c>text_encoder{suffix}</c>) the sibling <c>tokenizer{suffix}</c> folder (Z-Image's Qwen3), <c>tokenizer/</c> (LeRobot policies) or <c>tokenizer-compat/</c> (Qwen4).
    /// </summary>
    private static string TokenizerFolder(string dir, string weightsDir)
    {
        if (File.Exists(Path.Combine(dir, "tokenizer.json")) || File.Exists(Path.Combine(weightsDir, "tokenizer.json")))
        {
            return File.Exists(Path.Combine(dir, "tokenizer.json")) ? dir : weightsDir;
        }

        // LeRobot policies save a local tokenizer with their processors in tokenizer/.
        string lerobot = Path.Combine(dir, "tokenizer");
        if (File.Exists(Path.Combine(lerobot, "tokenizer.json")))
        {
            return lerobot;
        }

        // Qwen4 keeps a remote-code tiktoken tokenizer in the model folder (tiktoken.model, which is not Kimi's) and the conventional
        // transformers tokenizer with its Jinja chat template in tokenizer-compat/.
        string compat = Path.Combine(dir, CompatTokenizerFolder);
        if (File.Exists(Path.Combine(compat, "tokenizer.json")))
        {
            return compat;
        }

        string name = Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(dir)));
        string? parent = Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(dir)));
        if (parent is not null && name.StartsWith("text_encoder", StringComparison.Ordinal))
        {
            string sibling = Path.Combine(parent, "tokenizer" + name["text_encoder".Length..]);
            // Qwen-Image's tokenizer folder has only the slow tokenizer's files (vocab.json, merges.txt).
            if (File.Exists(Path.Combine(sibling, "tokenizer.json")) || (Directory.Exists(sibling) && HfTokenizerTranslator.IsSlowByteLevelBpe(sibling)))
            {
                return sibling;
            }

            // Qwen-Image 2.1 keeps its tokenizer with the vision-language processor.
            string processor = Path.Combine(parent, "processor");
            if (File.Exists(Path.Combine(processor, "tokenizer.json")))
            {
                return processor;
            }
        }

        return weightsDir;
    }
}
