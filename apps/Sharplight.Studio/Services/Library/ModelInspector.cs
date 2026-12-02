using Sharplight.Import.HuggingFace;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;

namespace Sharplight.Studio.Services.Library;

/// <summary>Reads a package's capabilities without loading it (graphs, chat template, trained context length, precompiled artifact sets).</summary>
internal static class ModelInspector
{
    /// <summary>
    /// Capabilities, trained context, kind and precompiled artifact sets of a <c>.slm</c> package (the kind its model description names, for packages without
    /// one the resolved default); for other files and unreadable packages no capabilities and the kind their file type suggests
    /// (<see cref="InspectedModel.KindInferred"/>), except that checkpoint folders of decoder-only OCR models (config.json <c>model_type</c> <c>glm_ocr</c>,
    /// <c>got_ocr2</c>) read text from images (<see cref="ModelCapabilities.TextRecognition"/> with the tasks the importer writes, <see cref="HfRecognitionTasks"/>), and so
    /// do GLM-OCR GGUF files with their <c>glm4v</c> mmproj beside them (<see cref="Sharplight.Import.Gguf.GgufRecognitionTasks"/>, #969).
    /// </summary>
    public static InspectedModel Inspect(string path)
    {
        if (!path.EndsWith(".slm", StringComparison.OrdinalIgnoreCase) || !File.Exists(path))
        {
            string kind = InferKind(path);
            var tasks = kind != ModelKinds.TextGeneration ? []
                : Directory.Exists(path) ? TaskNames(HfRecognitionTasks.ForFolder(path))
                : path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? TaskNames(Sharplight.Import.Gguf.GgufRecognitionTasks.ForFile(path))
                : [];
            var capabilities = tasks.Count > 0 ? ModelCapabilities.Vision | ModelCapabilities.TextRecognition : ModelCapabilities.None;
            return new InspectedModel(capabilities, null, null, kind, KindInferred: true, Precompiled: [], tasks);
        }

        try
        {
            var package = ModelPackageReader.Open(path);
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
        // A video enhancement model given as its checkpoint folder or transformer file (the files of the importer's layout beside it).
        if (new Sharplight.Import.SeedVr.SeedVrImporter().CanOpen(path))
        {
            return ModelKinds.VideoEnhancement;
        }

        // Hunyuan3D: the hunyuan3d-dit-* folder (or its checkpoint), described by config.yaml.
        if (new Sharplight.Import.HuggingFace.Hunyuan3DImporter().CanOpen(path))
        {
            return ModelKinds.ThreeDGeneration;
        }

        // GLiNER: a folder with gliner_config.json and the weights (no config.json; the backbone tokenizer is found beside it).
        if (new Sharplight.Import.HuggingFace.GlinerImporter().CanOpen(path))
        {
            return ModelKinds.EntityExtraction;
        }

        // Pocket TTS: a language folder of kyutai/pocket-tts (or the repository folder) has model.safetensors and tokenizer.json but no config.json.
        if (new Sharplight.Import.HuggingFace.PocketTtsImporter().CanOpen(path))
        {
            return ModelKinds.SpeechSynthesis;
        }

        // Moshi (kyutai/moshiko-pytorch-bf16: model.safetensors, a Mimi codec and the SentencePiece model, no config.json) and Kyutai's releases with the package's
        // config.json: the delayed-streams STT models have no depformer (dep_q 0), the TTS models say model_type "tts".
        if (new Sharplight.Import.HuggingFace.MoshiImporter().CanOpen(path))
        {
            return KyutaiKindOf(path);
        }

        // Demucs in the demucs package's Hub layout (adefossez/HTDemucs-ft: a bag .yaml and one .safetensors per model, no config.json).
        if (new Sharplight.Import.HuggingFace.DemucsImporter().CanOpen(path))
        {
            return ModelKinds.AudioSeparation;
        }

        if (ImageModelProbe.KindOf(path) is { } imageKind)
        {
            return imageKind;
        }

        // TripoSR: its repository folder (or model.ckpt) has no config.json, only config.yaml and the pickle checkpoint.
        if (new Sharplight.Import.PyTorch.TripoSrImporter().CanOpen(path))
        {
            return ModelKinds.ThreeDGeneration;
        }

        if (File.Exists(path) && HasGgmlMagic(path))
        {
            return ModelKinds.SpeechRecognition;
        }

        if (path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            string? architecture = GgufArchitecture(path);
            // whisper.cpp / transcribe.cpp speech files (transcribe.cpp also writes parakeet, canary and qwen3_asr files).
            if (architecture is "whisper" or "parakeet" or "canary" or "qwen3_asr")
            {
                return ModelKinds.SpeechRecognition;
            }

            if (architecture is not null && s_encoderGgufArchitectures.Contains(architecture))
            {
                return System.IO.Path.GetFileName(path).Contains("rerank", StringComparison.OrdinalIgnoreCase) || GgufPooling(path, architecture) == 4
                    ? ModelKindCatalog.Reranker
                    : ModelKindCatalog.Embeddings;
            }

            string file = System.IO.Path.GetFileName(path);
            if (file.Contains("outetts", StringComparison.OrdinalIgnoreCase))
            {
                return ModelKinds.SpeechSynthesis;
            }

            // Decoder rerankers (Qwen3-Reranker) are named so; a chat model never becomes one.
            return file.Contains("rerank", StringComparison.OrdinalIgnoreCase) ? ModelKindCatalog.Reranker : ModelKinds.TextGeneration;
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

    /// <summary>The kind of a folder (or its model.safetensors) the Moshi importer opens: speech to speech unless its package config.json says STT or TTS.</summary>
    private static string KyutaiKindOf(string path)
    {
        string folder = Directory.Exists(path) ? path : System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(path)) ?? path;
        string config = System.IO.Path.Combine(folder, "config.json");
        if (!File.Exists(config))
        {
            return ModelKinds.SpeechToSpeech;
        }

        try
        {
            using var document = System.Text.Json.JsonDocument.Parse(File.ReadAllText(config));
            var root = document.RootElement;
            string? modelType = root.TryGetProperty("model_type", out var type) && type.ValueKind == System.Text.Json.JsonValueKind.String ? type.GetString() : null;
            bool noDepformer = root.TryGetProperty("dep_q", out var depQ) && depQ.ValueKind == System.Text.Json.JsonValueKind.Number && depQ.GetInt32() == 0;
            return modelType == "tts" ? ModelKinds.SpeechSynthesis : noDepformer || modelType == "stt" ? ModelKinds.SpeechRecognition : ModelKinds.SpeechToSpeech;
        }
        catch (Exception error) when (error is IOException or System.Text.Json.JsonException or UnauthorizedAccessException or InvalidOperationException or FormatException)
        {
            return ModelKinds.SpeechToSpeech;
        }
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

    /// <summary>The <c>general.architecture</c> values of llama.cpp's bidirectional encoders (embedding models and cross-encoder rerankers).</summary>
    private static readonly HashSet<string> s_encoderGgufArchitectures = new(StringComparer.Ordinal)
    {
        "bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3",
    };

    /// <summary>The <c>pooling_type</c> of an encoder GGUF file (4 marks a ranking model), or -1.</summary>
    private static long GgufPooling(string path, string architecture)
    {
        try
        {
            using var file = Sharplight.Import.Gguf.GgufFile.Open(path);
            return file.Metadata.TryGetValue($"{architecture}.pooling_type", out var value) ? Convert.ToInt64(value, System.Globalization.CultureInfo.InvariantCulture) : -1;
        }
        catch (Exception error) when (error is IOException or InvalidDataException or NotSupportedException or UnauthorizedAccessException or FormatException or InvalidCastException)
        {
            return -1;
        }
    }

    /// <summary>The <c>general.architecture</c> of a GGUF file, or null when it has none or cannot be read.</summary>
    private static string? GgufArchitecture(string path)
    {
        try
        {
            using var file = Sharplight.Import.Gguf.GgufFile.Open(path);
            return file.Architecture;
        }
        catch (Exception error) when (error is IOException or InvalidDataException or NotSupportedException or UnauthorizedAccessException)
        {
            return null;
        }
    }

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

    /// <summary>The classifier labels of a package: the names of its <see cref="CanonicalKeys.ClassifierLabels"/> metadata, else the count of its <see cref="WellKnown.ClassifierLabels"/> property, or null.</summary>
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

        return definition.Properties.TryGetValue(WellKnown.ClassifierLabels, out var count) && ToInt(count) is { } labels ? new ClassifierLabelInfo(labels, false) : null;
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
