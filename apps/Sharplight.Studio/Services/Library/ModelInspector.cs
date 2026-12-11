using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Compatibility;
using Sharplight.Studio.Services.Runtime;

namespace Sharplight.Studio.Services.Library;

/// <summary>Reads a package's capabilities without loading it (graphs, chat template, trained context length, precompiled artifact sets).</summary>
internal static class ModelInspector
{
    /// <summary>
    /// Capabilities, trained context, kind and precompiled artifact sets of a <c>.slm</c> package (the kind its model description names, for packages without
    /// one the resolved default); for other files and unreadable packages no capabilities and the kind their file type suggests
    /// (<see cref="InspectedModel.KindInferred"/>), except that checkpoint folders of decoder-only OCR models (config.json <c>model_type</c> <c>glm_ocr</c>,
    /// <c>got_ocr2</c>) read text from images (<see cref="ModelCapabilities.TextRecognition"/> with the tasks the importer writes, <see cref="ModelInspection.Tasks"/>), and so
    /// do GLM-OCR GGUF files with their <c>glm4v</c> mmproj beside them (#969).
    /// </summary>
    public static InspectedModel Inspect(string path)
    {
        if (!path.EndsWith(".slm", StringComparison.OrdinalIgnoreCase) || !File.Exists(path))
        {
            string kind = InferKind(path);
            var tasks = kind != ModelKinds.TextGeneration ? []
                : Directory.Exists(path) ? TaskNames(ModelInspections.InspectAs(ModelFormats.Safetensors, ModelInspectionSource.FromPath(path))?.Tasks ?? [])
                : path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? TaskNames(ModelInspections.InspectAs(ModelFormats.Gguf, ModelInspectionSource.FromPath(path))?.Tasks ?? [])
                : [];
            var capabilities = tasks.Count > 0 ? ModelCapabilities.Vision | ModelCapabilities.TextRecognition : ModelCapabilities.None;
            return new InspectedModel(capabilities, null, null, kind, KindInferred: true, Precompiled: [], tasks);
        }

        try
        {
            var package = ModelPackage.Inspect(path);
            var definition = package.Definition;
            var graphs = definition.Graphs.Select(graph => graph.Name).ToHashSet(StringComparer.Ordinal);
            var template = definition.Metadata.TryGetValue(CanonicalKeys.ChatTemplate, out var value) ? value as string : null;
            var capabilities = TemplateCapabilities.From(template);
            if (graphs.Contains(WellKnown.VisionEncodeGraph))
            {
                capabilities |= ModelCapabilities.Vision;
            }

            IReadOnlyList<string> tasks = [];
            if (RecognitionTasks.Recognizes(graphs, definition.Metadata))
            {
                capabilities |= ModelCapabilities.TextRecognition;
                tasks = [.. RecognitionTasks.Read(definition.Metadata).Select(task => task.Key)];
            }

            string kind = KindOf(definition.Description.Kind, graphs, definition.Name, definition.Metadata.TryGetValue(CanonicalKeys.Name, out var general) ? general as string : null,
                definition.Metadata.ContainsKey(CanonicalKeys.LateInteractionQueryMarker) || definition.Metadata.ContainsKey(CanonicalKeys.LateInteractionImagePrompt), ClassifierLabelsOf(definition));
            if (kind == ModelKinds.TextGeneration && graphs.Contains(WellKnown.DecodeGraph) && definition.Metadata.TryGetValue(CanonicalKeys.BioSequenceAlphabet, out var alphabet) && alphabet is string)
            {
                // A causal DNA language model (Evo 1 / StripedHyena: a language model marked with its alphabet) runs on the Bio page, as the engine's
                // BioSequenceModelFactory serves it (sequence likelihoods, log-likelihood-ratio variant scores, embeddings).
                kind = ModelKinds.BioSequence;
            }

            if (kind == ModelKinds.TextGeneration && graphs.Contains(AudioEncodeGraph) && graphs.Contains(WellKnown.DecodeMultimodalGraph))
            {
                // A package built with a chat audio tower (MiniCPM-o's audio GGUF as the audio auxiliary): LlmModel.SupportsAudio.
                capabilities |= ModelCapabilities.AudioInput;
            }

            if (kind is ModelKindCatalog.Embeddings or ModelKinds.MultiVectorEmbedding or ModelKinds.SparseEmbedding)
            {
                capabilities = (capabilities & ~ModelCapabilities.Chat) | ModelCapabilities.Embedding;
            }

            int? context = definition.Properties.TryGetValue(WellKnown.ContextLength, out var raw) ? ToInt(raw) : null;
            var precompiled = package.ArtifactSets.Select(set => set.ToString()).ToList();
            return new InspectedModel(capabilities, context, definition.Architecture, kind, KindInferred: false, precompiled, tasks);
        }
        catch (Exception error) when (error is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            return new InspectedModel(ModelCapabilities.None, null, null, ModelKinds.TextGeneration, KindInferred: true, Precompiled: []);
        }
    }

    /// <summary>
    /// Whether the checkpoint's tokenizer is Evo's remote-code <c>ByteTokenizer</c> (<c>auto_map.AutoTokenizer</c> of <c>tokenizer_config.json</c> or
    /// <c>config.json</c>), the HF importer's mark of a DNA model (<c>HfTokenizerTranslator.IsByteTokenizer</c>).
    /// </summary>
    private static bool NamesByteTokenizer(System.Text.Json.JsonElement config, string directory)
    {
        static bool Names(System.Text.Json.JsonElement root)
            => root.ValueKind == System.Text.Json.JsonValueKind.Object && root.TryGetProperty("auto_map", out var map) && map.ValueKind == System.Text.Json.JsonValueKind.Object
               && map.TryGetProperty("AutoTokenizer", out var entry)
               && (entry.ValueKind == System.Text.Json.JsonValueKind.Array ? entry.EnumerateArray().FirstOrDefault() : entry) is { ValueKind: System.Text.Json.JsonValueKind.String } name
               && name.GetString()!.EndsWith(".ByteTokenizer", StringComparison.Ordinal);

        if (Names(config))
        {
            return true;
        }

        try
        {
            string path = System.IO.Path.Combine(directory, "tokenizer_config.json");
            if (!File.Exists(path))
            {
                return false;
            }

            using var document = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(path));
            return Names(document.RootElement);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or System.Text.Json.JsonException)
        {
            return false;
        }
    }

    /// <summary>The graph of a chat audio tower (the engine's internal <c>ChunkedAudioTowerGraph.AudioEncodeGraph</c>).</summary>
    private const string AudioEncodeGraph = "audio_encode";

    /// <summary>The task names of <c>name=prompt</c> entries (<see cref="CanonicalKeys.RecognitionTasks"/>), in order.</summary>
    private static IReadOnlyList<string> TaskNames(IReadOnlyList<string> entries)
        => [.. RecognitionTasks.Read(new Dictionary<string, object> { [CanonicalKeys.RecognitionTasks] = entries }).Select(task => task.Key)];

    /// <summary>
    /// The kind of a package. A declared kind other than text generation (which is also what a package without a description resolves to) wins.
    /// Text generation is refined only where the graphs prove it is not one: no decode graph means an encoder, scoring pairs through the classify
    /// graph (a reranker) or pooling through the embed graph (embeddings). A model with a decode graph stays a language model whatever auxiliary
    /// graphs it carries (the decoder adapters add embed and classify graphs to every model); only a name that says so (Qwen3-Reranker) makes it a reranker.
    /// A declared <c>embeddings</c> kind (older feed packages of cross-encoders) becomes a reranker only for an encoder with a classify graph and no decode graph.
    /// Late-interaction encoders (ColBERT: the <see cref="CanonicalKeys.LateInteractionQueryMarker"/> key, <paramref name="lateInteraction"/>) are
    /// <see cref="ModelKinds.MultiVectorEmbedding"/> and SPLADE encoders (a <see cref="WellKnown.SparseEmbedGraph"/>) <see cref="ModelKinds.SparseEmbedding"/>.
    /// An encoder with the <see cref="WellKnown.ExtractEntitiesGraph"/> (GLiNER) is a <see cref="ModelKinds.EntityExtraction"/> model.
    /// An encoder with the <see cref="WellKnown.TokenClassifyGraph"/> is a <see cref="ModelKinds.TokenClassification"/> model; one with a classify graph and several
    /// labels (<paramref name="labels"/>; a single label, or none known, is a cross-encoder) that is not named a reranker is a <see cref="ModelKinds.TextClassification"/>
    /// model, a <see cref="ModelKinds.ZeroShotClassification"/> model when one of its labels starts with "entail" (an NLI head).
    /// </summary>
    internal static string KindOf(string declared, IReadOnlySet<string> graphs, string name, string? generalName, bool lateInteraction = false, ClassifierLabelInfo? labels = null)
    {
        if (declared is ModelKinds.TextGeneration or ModelKindCatalog.Embeddings && !graphs.Contains(WellKnown.DecodeGraph))
        {
            if (graphs.Contains(WellKnown.ExtractEntitiesGraph))
            {
                return ModelKinds.EntityExtraction;
            }

            if (graphs.Contains(WellKnown.TokenClassifyGraph))
            {
                return ModelKinds.TokenClassification;
            }

            bool reranker = name.Contains("rerank", StringComparison.OrdinalIgnoreCase) || generalName?.Contains("rerank", StringComparison.OrdinalIgnoreCase) == true;
            if (graphs.Contains(WellKnown.ClassifyGraph) && labels is { Count: > 1 } && !reranker)
            {
                return labels.IsNli ? ModelKinds.ZeroShotClassification : ModelKinds.TextClassification;
            }
        }

        if (declared is ModelKinds.TextGeneration or ModelKindCatalog.Embeddings && !graphs.Contains(WellKnown.DecodeGraph))
        {
            if (lateInteraction && graphs.Contains(WellKnown.EmbedGraph))
            {
                return ModelKinds.MultiVectorEmbedding;
            }

            if (graphs.Contains(WellKnown.SparseEmbedGraph))
            {
                return ModelKinds.SparseEmbedding;
            }
        }

        // Packages published before the feed declared cross-encoders as rerankers say "embeddings": an encoder (no decode graph) that scores
        // pairs through a classify graph is a reranker. Embedding models carry the embed graph only.
        if (declared == ModelKindCatalog.Embeddings)
        {
            return graphs.Contains(WellKnown.ClassifyGraph) && !graphs.Contains(WellKnown.DecodeGraph)
                ? ModelKindCatalog.Reranker
                : declared;
        }

        if (declared != ModelKinds.TextGeneration)
        {
            return declared;
        }

        if (!graphs.Contains(WellKnown.DecodeGraph))
        {
            if (graphs.Contains(WellKnown.ClassifyGraph))
            {
                return ModelKindCatalog.Reranker;
            }

            return graphs.Contains(WellKnown.EmbedGraph) ? ModelKindCatalog.Embeddings : declared;
        }

        bool named = name.Contains("rerank", StringComparison.OrdinalIgnoreCase) || generalName?.Contains("rerank", StringComparison.OrdinalIgnoreCase) == true;
        return named && graphs.Contains(WellKnown.ClassifyGraph) ? ModelKindCatalog.Reranker : declared;
    }

    /// <summary>
    /// The kind a model file that is not a package probably has: whisper.cpp model files (by their ggml magic number, whatever their
    /// extension: some repositories ship them as <c>.gguf</c>), GGUF files of the <c>whisper</c>, <c>parakeet</c>, <c>canary</c> and <c>qwen3_asr</c>
    /// architectures (transcribe.cpp) and checkpoint folders of
    /// the speech-recognition families (<see cref="s_speechRecognitionModelTypes"/>) recognize speech, a GGUF named like OuteTTS speaks,
    /// Kokoro and Orpheus folders speak (see <see cref="KindOfConfig"/>), Pocket TTS folders speak, Stable Diffusion checkpoints and the vision checkpoints are recognized by <see cref="ImageModelProbe"/>, TripoSR and Hunyuan3D folders are 3D models, other GGUF files and
    /// checkpoint folders are language models.
    /// </summary>
    private static string InferKind(string path)
    {
        // Formats whose importer knows the kind from the folder layout alone: SeedVR (its checkpoint folder or transformer file), Hunyuan3D (config.yaml),
        // GLiNER (gliner_config.json), Pocket TTS (model.safetensors and tokenizer.json, no config.json), Kyutai's Moshi / STT / TTS releases and
        // Demucs in the demucs package's Hub layout (a bag .yaml and one .safetensors per model), SpeechBrain's ECAPA language identifiers (hyperparams.yaml + checkpoints).
        if (KindByImporter(path, s_layoutFormats) is { } layoutKind)
        {
            return layoutKind;
        }

        if (ImageModelProbe.KindOf(path) is { } imageKind)
        {
            return imageKind;
        }

        // TripoSR: its repository folder (or model.ckpt) has no config.json, only config.yaml and the pickle checkpoint.
        if (KindByImporter(path, ["triposr"]) is { } threeD)
        {
            return threeD;
        }

        if (File.Exists(path) && HasGgmlMagic(path))
        {
            return ModelKinds.SpeechRecognition;
        }

        if (path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            // The GGUF importer's kind: whisper.cpp / transcribe.cpp speech files, llama.cpp's encoders (embeddings, or rerankers by pooling type or
            // name), OuteTTS files and decoder rerankers by name; everything else is a language model.
            return ModelInspections.InspectAs(ModelFormats.Gguf, ModelInspectionSource.FromPath(path))?.Kind switch
            {
                ModelKinds.TextEmbedding => ModelKindCatalog.Embeddings,
                ModelKinds.TextReranking => ModelKindCatalog.Reranker,
                { } known => known,
                null when System.IO.Path.GetFileName(path).Contains("outetts", StringComparison.OrdinalIgnoreCase) => ModelKinds.SpeechSynthesis,
                null => System.IO.Path.GetFileName(path).Contains("rerank", StringComparison.OrdinalIgnoreCase) ? ModelKindCatalog.Reranker : ModelKinds.TextGeneration,
            };
        }

        if (IsSileroVad(path))
        {
            return ModelKinds.VoiceActivity;
        }

        if (IsAceStepFolder(path) || IsStableAudio3Folder(path))
        {
            return ModelKinds.AudioGeneration;
        }

        string config = System.IO.Path.Combine(path, "config.json");
        if (Directory.Exists(path) && File.Exists(config))
        {
            return KindOfConfig(config, System.IO.Path.GetFileName(path.TrimEnd(System.IO.Path.DirectorySeparatorChar)));
        }

        return ModelKindCatalog.Other;
    }

    /// <summary>The importers asked for a kind from the folder layout, in order (see <see cref="InferKind"/>).</summary>
    private static readonly string[] s_layoutFormats = ["seedvr", "hunyuan3d", "gliner", "pocket-tts", "moshi", "demucs", "speechbrain-language-id"];

    /// <summary>The kind the first of <paramref name="formats"/> whose importer recognizes <paramref name="path"/> reports, or null.</summary>
    private static string? KindByImporter(string path, IReadOnlyList<string> formats)
    {
        var source = ModelInspectionSource.FromPath(path);
        foreach (var format in formats)
        {
            if (ModelInspections.InspectAs(format, source) is { Kind: { } kind })
            {
                return kind;
            }
        }

        return null;
    }

    /// <summary>
    /// Whether <paramref name="path"/> is an ACE-Step checkpoint folder: it has no <c>config.json</c> of its own (and so no <c>model_type</c>) but a diffusion transformer folder
    /// <c>acestep-v15-*</c> with its <c>config.json</c>, a <c>vae</c> folder and a <c>Qwen3-Embedding*</c> text encoder folder.
    /// </summary>
    internal static bool IsAceStepFolder(string path)
    {
        try
        {
            return Directory.Exists(path) && Directory.Exists(System.IO.Path.Combine(path, "vae"))
                && Directory.EnumerateDirectories(path, "acestep-v15-*").Any(dir => File.Exists(System.IO.Path.Combine(dir, "config.json")))
                && Directory.EnumerateDirectories(path, "Qwen3-Embedding*").Any();
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>
    /// Whether <paramref name="path"/> is a Stable Audio 3 checkpoint folder: it has no <c>config.json</c> of its own but a <c>model_config.json</c> of the stable-audio-3
    /// layout (a conditioned diffusion model with a <c>t5gemma</c> prompt conditioner) and <c>model.safetensors</c>.
    /// </summary>
    internal static bool IsStableAudio3Folder(string path)
    {
        try
        {
            string config = System.IO.Path.Combine(path, "model_config.json");
            if (!Directory.Exists(path) || !File.Exists(config) || !File.Exists(System.IO.Path.Combine(path, "model.safetensors")))
            {
                return false;
            }

            string text = File.ReadAllText(config);
            return text.Contains("\"diffusion_cond", StringComparison.Ordinal) && text.Contains("\"t5gemma\"", StringComparison.Ordinal);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>Whether <paramref name="path"/> is a Silero VAD ONNX file or a folder holding one.</summary>
    private static bool IsSileroVad(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                string file = System.IO.Path.GetFileName(path);
                return file.StartsWith("silero", StringComparison.OrdinalIgnoreCase) && file.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase);
            }

            return Directory.Exists(path) && Directory.EnumerateFiles(path, "silero*.onnx").Any();
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>The kinds of the audio checkpoint folders by their Hugging Face <c>model_type</c>.</summary>
    private static readonly Dictionary<string, string> s_audioModelTypes = new(StringComparer.Ordinal)
    {
        ["qwen3_asr"] = ModelKinds.SpeechRecognition,
        ["encodec"] = ModelKinds.AudioCodec,
        ["mimi"] = ModelKinds.AudioCodec,
        ["dac"] = ModelKinds.AudioCodec,
        ["qwen3_tts_tokenizer_12hz"] = ModelKinds.AudioCodec,
        ["higgs_audio_v2_tokenizer"] = ModelKinds.AudioCodec,
        ["musicgen"] = ModelKinds.MusicGeneration,
        ["musicgen_melody"] = ModelKinds.MusicGeneration,
        ["clap"] = ModelKinds.AudioEmbedding,
    };

    /// <summary>The Hugging Face <c>model_type</c> values of the speech-recognition checkpoints Sharplight imports.</summary>
    private static readonly HashSet<string> s_speechRecognitionModelTypes = new(StringComparer.Ordinal)
    {
        "whisper", "moonshine", "parakeet_ctc", "parakeet_tdt", "parakeet_rnnt", "canary", "cohere_asr", "voxtral",
    };

    /// <summary>Whether the file starts with the ggml magic number of whisper.cpp model files.</summary>
    private static bool HasGgmlMagic(string path)
    {
        try
        {
            using var stream = File.OpenRead(path);
            Span<byte> magic = stackalloc byte[4];
            return stream.Read(magic) == 4 && System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(magic) == 0x67676d6c;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>
    /// The kind of a checkpoint folder by its <c>config.json</c>: the speech-recognition families recognize speech, a Kokoro configuration (the <c>istftnet</c> section) and a folder
    /// named like Orpheus (a language model that speaks through a codec) synthesize it, a <c>chronos_config</c> section, a TimesFM model type or uni2ts' Moirai module arguments forecast time series, everything else is a language model.
    /// </summary>
    private static string KindOfConfig(string config, string folder)
    {
        System.Text.Json.JsonElement root;
        try
        {
            using var document = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(config));
            root = document.RootElement.Clone();
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or System.Text.Json.JsonException)
        {
            return ModelKinds.TextGeneration;
        }

        if (root.ValueKind != System.Text.Json.JsonValueKind.Object)
        {
            return ModelKinds.TextGeneration;
        }

        string? modelType = root.TryGetProperty("model_type", out var type) && type.ValueKind == System.Text.Json.JsonValueKind.String ? type.GetString() : null;
        if (root.TryGetProperty("chronos_config", out var chronos) && chronos.ValueKind == System.Text.Json.JsonValueKind.Object)
        {
            return ModelKinds.TimeSeriesForecasting;   // Chronos and Chronos-Bolt: T5 configs with the forecaster's settings
        }

        if (modelType is "timesfm" or "timesfm2_5")
        {
            return ModelKinds.TimeSeriesForecasting;   // TimesFM 2.0, 2.5 (the timesfm package's config says timesfm too)
        }

        if (modelType is null && root.TryGetProperty("d_model", out _)
            && ((root.TryGetProperty("distr_output", out _) && root.TryGetProperty("patch_sizes", out _))
                || (root.TryGetProperty("quantile_levels", out _) && root.TryGetProperty("num_predict_token", out _))))
        {
            return ModelKinds.TimeSeriesForecasting;   // Moirai 1.x (mixture head over several patch sizes), Moirai-MoE (same keys), Moirai 2.0 (quantile decoder): uni2ts module kwargs, no model type
        }

        if (modelType == "esm" && ((root.TryGetProperty("is_folding_model", out var foldingModel) && foldingModel.ValueKind == System.Text.Json.JsonValueKind.True)
            || (root.TryGetProperty("architectures", out var foldingArchitectures) && foldingArchitectures.ValueKind == System.Text.Json.JsonValueKind.Array
                && foldingArchitectures.EnumerateArray().Any(entry => entry.GetString() == "EsmForProteinFolding"))))
        {
            return ModelKinds.ProteinStructure;   // ESMFold (EsmForProteinFolding: ESM-2 3B + folding trunk)
        }

        if (modelType == "esm"
            && !(root.TryGetProperty("architectures", out var esmArchitectures) && esmArchitectures.ValueKind == System.Text.Json.JsonValueKind.Array
                && esmArchitectures.EnumerateArray().Any(entry => entry.GetString() is { } name && name.EndsWith("Classification", StringComparison.Ordinal))))
        {
            return ModelKinds.BioSequence;   // ESM-2 protein language models (EsmForMaskedLM); not fine-tuned classifiers
        }

        if (modelType == "stripedhyena" && NamesByteTokenizer(root, System.IO.Path.GetDirectoryName(config)!))
        {
            return ModelKinds.BioSequence;   // Evo 1 (StripedHyena with Evo's ByteTokenizer): a causal DNA model, served as IBioSequenceModel (#1849, #1865)
        }

        if (modelType == "openvla" || (modelType is null && root.TryGetProperty("vla", out var vla) && vla.ValueKind == System.Text.Json.JsonValueKind.Object
                                       && vla.TryGetProperty("base_vlm", out _)))
        {
            return ModelKinds.RobotAction;   // OpenVLA (OpenVLAForActionPrediction: Prismatic vision towers + Llama 2 decoding action tokens); Prismatic VLA training runs (MiniVLA, #1911: a "vla" run config)
        }

        if (modelType is not null && s_speechRecognitionModelTypes.Contains(modelType))
        {
            return ModelKinds.SpeechRecognition;
        }

        if (modelType is not null && s_audioModelTypes.TryGetValue(modelType, out string? audioKind))
        {
            return audioKind;
        }

        if (modelType == "vibevoice")
        {
            // The synthesis and the recognition model share the model_type; the recognizer's architecture is VibeVoiceForASRTraining (or the transformers' VibeVoiceAsr...).
            var names = root.TryGetProperty("architectures", out var declared) && declared.ValueKind == System.Text.Json.JsonValueKind.Array
                ? declared.EnumerateArray().Select(entry => entry.GetString() ?? "")
                : [];
            return names.Any(name => name.Contains("ASR", StringComparison.OrdinalIgnoreCase)) || folder.Contains("asr", StringComparison.OrdinalIgnoreCase)
                ? ModelKinds.SpeechRecognition
                : ModelKinds.SpeechSynthesis;
        }

        if (folder.Contains("demucs", StringComparison.OrdinalIgnoreCase))
        {
            return ModelKinds.AudioSeparation;
        }

        if (root.TryGetProperty("istftnet", out _) && root.TryGetProperty("plbert", out _) || modelType is "qwen3_tts" or "omnivoice" or "csm" or "dia" || IsDiaOriginalConfig(root)
            || root.TryGetProperty("architecture", out var voxcpm) && voxcpm.ValueKind == System.Text.Json.JsonValueKind.String && voxcpm.GetString() == "voxcpm2")
        {
            return ModelKinds.SpeechSynthesis;
        }

        var architectures = root.TryGetProperty("architectures", out var list) && list.ValueKind == System.Text.Json.JsonValueKind.Array
            ? list.EnumerateArray().Select(entry => entry.GetString() ?? "").ToList()
            : [];
        if (RetrievalKindOfFolder(System.IO.Path.GetDirectoryName(config)!, architectures) is { } retrieval)
        {
            return retrieval;
        }
        bool encoder = modelType is not null && s_encoderModelTypes.Contains(modelType);
        bool named = folder.Contains("rerank", StringComparison.OrdinalIgnoreCase);
        if (!named && encoder && ClassifierKindOfConfig(root, architectures) is { } classifier)
        {
            return classifier;
        }

        if (named || encoder && architectures.Any(name => name.EndsWith("ForSequenceClassification", StringComparison.Ordinal)) && LabelCount(root) <= 1)
        {
            // Cross-encoders (one score per pair) and the decoder rerankers (Qwen3-Reranker, scored by a yes/no answer).
            return ModelKindCatalog.Reranker;
        }

        if (architectures.Count > 0 && architectures.All(name => name.EndsWith("Model", StringComparison.Ordinal))
            && (encoder || File.Exists(System.IO.Path.Combine(System.IO.Path.GetDirectoryName(config)!, "modules.json")) || folder.Contains("embed", StringComparison.OrdinalIgnoreCase)))
        {
            return ModelKindCatalog.Embeddings;
        }

        if (folder.Contains("embedding", StringComparison.OrdinalIgnoreCase) && architectures.Any(name => name.EndsWith("ForCausalLM", StringComparison.Ordinal))
            && File.Exists(System.IO.Path.Combine(System.IO.Path.GetDirectoryName(config)!, "modules.json")))
        {
            return ModelKindCatalog.Embeddings;
        }

        return folder.Contains("orpheus", StringComparison.OrdinalIgnoreCase) ? ModelKinds.SpeechSynthesis : ModelKinds.TextGeneration;
    }

    /// <summary>
    /// The kind of a ColBERT or SPLADE checkpoint folder, or null: Stanford ColBERT checkpoints declare the <c>HF_ColBERT</c> architecture
    /// (ColPali / ColQwen2 / ColModernVBERT theirs),
    /// PyLate models score by <c>MaxSim</c> in <c>config_sentence_transformers.json</c>, sentence-transformers 6 says <c>MultiVectorEncoder</c> there (all <see cref="ModelKinds.MultiVectorEmbedding"/>), and
    /// sentence-transformers SparseEncoder folders pool with <c>SpladePooling</c> in <c>modules.json</c> (<see cref="ModelKinds.SparseEmbedding"/>).
    /// </summary>
    internal static string? RetrievalKindOfFolder(string directory, IReadOnlyList<string> architectures)
    {
        if (architectures.Any(name => name is "HF_ColBERT" or "ColPaliForRetrieval" or "ColQwen2ForRetrieval" or "ColModernVBertForRetrieval")
            || File.Exists(System.IO.Path.Combine(directory, "artifact.metadata")) && architectures.Any(name => name.Contains("ColBERT", StringComparison.OrdinalIgnoreCase)))
        {
            return ModelKinds.MultiVectorEmbedding;
        }

        try
        {
            string sentenceTransformers = System.IO.Path.Combine(directory, "config_sentence_transformers.json");
            if (File.Exists(sentenceTransformers))
            {
                using var document = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(sentenceTransformers));
                if (Declares(document.RootElement, "similarity_fn_name", "MaxSim") || Declares(document.RootElement, "model_type", "MultiVectorEncoder"))
                {
                    return ModelKinds.MultiVectorEmbedding;
                }
            }

            string modules = System.IO.Path.Combine(directory, "modules.json");
            if (File.Exists(modules) && File.ReadAllText(modules).Contains("SpladePooling", StringComparison.Ordinal))
            {
                return ModelKinds.SparseEmbedding;
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or System.Text.Json.JsonException)
        {
            return null;
        }

        return null;
    }

    private static bool Declares(System.Text.Json.JsonElement root, string key, string value)
        => root.ValueKind == System.Text.Json.JsonValueKind.Object && root.TryGetProperty(key, out var v) && v.ValueKind == System.Text.Json.JsonValueKind.String
           && string.Equals(v.GetString(), value, StringComparison.OrdinalIgnoreCase);

    /// <summary>The Hugging Face <c>model_type</c> values of the bidirectional encoders Sharplight imports as embedding models and cross-encoder rerankers.</summary>
    // The original checkpoint of Dia (the dia package's layout): a data section with the delay pattern and a model section with the decoder, and no model_type.
    private static bool IsDiaOriginalConfig(System.Text.Json.JsonElement root)
        => root.TryGetProperty("data", out var data) && data.ValueKind == System.Text.Json.JsonValueKind.Object && data.TryGetProperty("delay_pattern", out _)
           && root.TryGetProperty("model", out var model) && model.ValueKind == System.Text.Json.JsonValueKind.Object && model.TryGetProperty("decoder", out _);

    private static readonly HashSet<string> s_encoderModelTypes = new(StringComparer.Ordinal)
    {
        "bert", "xlm-roberta", "roberta", "modernbert", "nomic_bert", "distilbert", "electra", "eurobert", "jina_bert", "deberta-v2",
    };

    /// <summary>
    /// The classification kind of an encoder checkpoint, or null: <c>*ForTokenClassification</c> is <see cref="ModelKinds.TokenClassification"/>, a
    /// <c>*ForSequenceClassification</c> with several labels is <see cref="ModelKinds.TextClassification"/>, or <see cref="ModelKinds.ZeroShotClassification"/>
    /// when its <c>id2label</c> has an "entail" label (one label is a cross-encoder reranker).
    /// </summary>
    internal static string? ClassifierKindOfConfig(System.Text.Json.JsonElement root, IReadOnlyList<string> architectures)
    {
        if (architectures.Any(name => name.EndsWith("ForTokenClassification", StringComparison.Ordinal)))
        {
            return ModelKinds.TokenClassification;
        }

        if (!architectures.Any(name => name.EndsWith("ForSequenceClassification", StringComparison.Ordinal)) || LabelCount(root) <= 1)
        {
            return null;
        }

        var names = root.TryGetProperty("id2label", out var map) && map.ValueKind == System.Text.Json.JsonValueKind.Object
            ? map.EnumerateObject().Select(entry => entry.Value.GetString() ?? "").ToList()
            : [];
        return names.Any(ClassifierLabelInfo.IsEntailment) ? ModelKinds.ZeroShotClassification : ModelKinds.TextClassification;
    }

    /// <summary>The classifier labels of a package: the names of its <see cref="CanonicalKeys.ClassifierLabels"/> metadata, else the count of its <see cref="WellKnown.ClassifierLabelCount"/> property, or null.</summary>
    private static ClassifierLabelInfo? ClassifierLabelsOf(Sharplight.Package.DefinitionInfo definition)
    {
        if (definition.Metadata.TryGetValue(CanonicalKeys.ClassifierLabels, out var value) && value is System.Collections.IEnumerable list && value is not string)
        {
            var names = list.Cast<object?>().Select(entry => entry?.ToString() ?? "").ToList();
            if (names.Count > 0)
            {
                return new ClassifierLabelInfo(names.Count, names.Any(ClassifierLabelInfo.IsEntailment));
            }
        }

        return definition.Properties.TryGetValue(WellKnown.ClassifierLabelCount, out var count) && ToInt(count) is { } labels ? new ClassifierLabelInfo(labels, false) : null;
    }

    private static int LabelCount(System.Text.Json.JsonElement root)
    {
        if (root.TryGetProperty("num_labels", out var labels) && labels.ValueKind == System.Text.Json.JsonValueKind.Number)
        {
            return labels.GetInt32();
        }

        return root.TryGetProperty("id2label", out var map) && map.ValueKind == System.Text.Json.JsonValueKind.Object ? map.EnumerateObject().Count() : 1;
    }

    private static bool IsSpeechRecognitionConfig(string config)
    {
        try
        {
            using var document = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(config));
            return document.RootElement.TryGetProperty("model_type", out var type) && type.GetString() is { } name && s_speechRecognitionModelTypes.Contains(name);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or System.Text.Json.JsonException)
        {
            return false;
        }
    }

    private static int? ToInt(object value)
    {
        return value switch
        {
            int i => i,
            long l => (int)Math.Min(int.MaxValue, l),
            uint u => (int)Math.Min(int.MaxValue, u),
            ulong ul => (int)Math.Min(int.MaxValue, ul),
            _ => null,
        };
    }
}
