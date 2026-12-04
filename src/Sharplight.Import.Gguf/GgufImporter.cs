using Sharplight.Models;

namespace Sharplight.Import.Gguf;

/// <summary>
/// GGUF importer: maps GGUF files (llama.cpp's format) onto the canonical <see cref="ModelSource"/>.
/// llama.cpp's architecture ids, hyper-parameter keys and tensor names are translated by an architecture mapping
/// per <c>general.architecture</c>; tokenizer keys (<c>tokenizer.ggml.*</c>) map to
/// <see cref="CanonicalKeys"/>. Weight data is shared zero-copy (only names change); where the file layout differs from
/// the canonical one (fused or permuted projections) weights are derived lazily on first read.
/// </summary>
/// <remarks>
/// Register the importer with <c>services.AddGgufImporter()</c> to let the <see cref="ModelLoader"/> open <c>.gguf</c>
/// paths, or call <see cref="Open"/> directly. Split models are opened through their first shard.
/// </remarks>
public sealed class GgufImporter : IModelImporter
{
    private const string GgmlTokenizerPrefix = "tokenizer.ggml.";
    private const int MaxUnmappedNamesReported = 10;

    /// <inheritdoc/>
    public string Format => ModelFormats.Gguf;

    /// <inheritdoc/>
    /// <remarks>
    /// Reads the header and tensor table of the file (of every shard of a split model) and checks them against the importer's mapping without reading
    /// tensor data; from an architecture name alone only the architecture is judged.
    /// </remarks>
    public ModelInspection? Inspect(ModelInspectionSource source) => GgufInspector.Inspect(source);

    /// <inheritdoc/>
    /// <remarks>True when <paramref name="path"/> is an existing file starting with the GGUF magic bytes.</remarks>
    public bool CanOpen(string path)
    {
        if (!File.Exists(path))
        {
            return false;
        }

        try
        {
            using var file = File.OpenRead(path);
            Span<byte> magic = stackalloc byte[4];
            return file.Read(magic) == 4 && magic.SequenceEqual("GGUF"u8);
        }
        catch (IOException)
        {
            return false;
        }
    }

    ModelSource IModelImporter.Open(string path) => Open(path);

    /// <inheritdoc/>
    /// <remarks>
    /// A speech model llama.cpp splits into a text model and a gen projector (<c>pockettts</c>, <c>qwen3tts</c>) finds its projector beside it: the <c>*mmproj*.gguf</c> in the folder
    /// whose <c>clip.gen.audio.projector_type</c> belongs to the text model's architecture becomes the <see cref="Vision.AuxiliaryRoles.Mmproj"/> source; of several, the one
    /// whose name without "mmproj" shares the longest prefix with the text model's. A GLM-OCR text model (<see cref="GgufRecognitionTasks"/>) finds its vision tower the same
    /// way: the <c>*mmproj*.gguf</c> with <c>clip.projector_type</c> <c>glm4v</c>.
    /// A text model finds openbmb's MiniCPM-o audio tower (<c>whisper</c> with <c>audio_pool_step</c>) as the <see cref="Vision.AuxiliaryRoles.Audio"/> source:
    /// the first such <c>.gguf</c> in the folder's <c>audio/</c> subfolder (the Hub repo's layout), else in the folder with "audio" in its name.
    /// </remarks>
    public IReadOnlyDictionary<string, string> FindCompanions(string path)
    {
        var companions = new Dictionary<string, string>(StringComparer.Ordinal);
        try
        {
            if (!File.Exists(path) || Path.GetDirectoryName(Path.GetFullPath(path)) is not { } folder)
            {
                return companions;
            }

            var metadata = ReadMetadataPrefix(path);
            if (metadata.GetValueOrDefault("general.architecture") is not string architecture)
            {
                return companions;
            }

            if (s_genProjectors.TryGetValue(architecture, out var projectorType)
                && FindProjector(folder, path, candidate => candidate.GetValueOrDefault("clip.gen.audio.projector_type") as string == projectorType) is { } gen)
            {
                companions[Vision.AuxiliaryRoles.Mmproj] = gen;
            }
            else if (GgufRecognitionTasks.IsGlmOcr(path, metadata) && GgufRecognitionTasks.FindGlmOcrProjector(path) is { } tower)
            {
                companions[Vision.AuxiliaryRoles.Mmproj] = tower;
            }

            if (architecture is not ("clip" or "whisper") && FindChatAudioTower(folder, path) is { } audio)
            {
                companions[Vision.AuxiliaryRoles.Audio] = audio;
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }

        return companions;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// A text model with openbmb's MiniCPM-o 4.5 speech models beside it (the Hub repo's layout) speaks itself (#1058): the first <c>tts/*.gguf</c> that is MiniCPM-o's TTS
    /// (<c>llama</c> with the code embedding and head, not a <c>*projector*</c> file: the TTS GGUF holds the projector) becomes the
    /// <see cref="Vision.AuxiliaryRoles.SpeechGenerator"/>, the <c>token2wav-gguf/</c> folder (all five files) the <see cref="Vision.AuxiliaryRoles.SpeechDecoder"/>.
    /// Both or neither. MiniCPM-o 2.6 (#1162): a <c>tts/</c> folder that is its TTS (the release's <c>config.json</c> with a <c>conditional_chattts</c>
    /// <c>tts_config</c>, <c>Vocos.pt</c> and the ChatTTS tokenizer, as <c>fetch_minicpmo26_tts.py</c> builds it) becomes the
    /// <see cref="Vision.AuxiliaryRoles.SpeechGenerator"/> alone: it decodes to audio itself.
    /// </remarks>
    public IReadOnlyDictionary<string, string> FindPairedModels(string path)
    {
        var paired = new Dictionary<string, string>(StringComparer.Ordinal);
        try
        {
            if (!File.Exists(path) || Path.GetDirectoryName(Path.GetFullPath(path)) is not { } folder)
            {
                return paired;
            }

            string ttsFolder = Path.Combine(folder, "tts");
            string token2wav = Path.Combine(folder, "token2wav-gguf");
            if (!Directory.Exists(ttsFolder) || ReadMetadataPrefix(path).GetValueOrDefault("general.architecture") is not string architecture || architecture is "clip" or "whisper")
            {
                return paired;
            }

            if (IsMiniCpmo26TtsFolder(ttsFolder))
            {
                paired[Vision.AuxiliaryRoles.SpeechGenerator] = ttsFolder;
                return paired;
            }

            if (MiniCpmoToken2WavImporter.Folder(token2wav) is null)
            {
                return paired;
            }

            foreach (string candidate in Directory.EnumerateFiles(ttsFolder, "*.gguf").Order(StringComparer.Ordinal))
            {
                if (!Path.GetFileName(candidate).Contains("projector", StringComparison.OrdinalIgnoreCase) && IsMiniCpmoTts(candidate))
                {
                    paired[Vision.AuxiliaryRoles.SpeechGenerator] = candidate;
                    paired[Vision.AuxiliaryRoles.SpeechDecoder] = token2wav;
                    break;
                }
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
        catch (InvalidDataException)
        {
        }

        return paired;
    }

    /// <summary>
    /// Whether <paramref name="folder"/> is MiniCPM-o 2.6's TTS folder (#995, the Hugging Face importer's <c>minicpmo_chattts</c>): the release's <c>config.json</c>
    /// with a <c>conditional_chattts</c> <c>tts_config</c>, <c>assets/Vocos.pt</c> (or <c>Vocos.pt</c>) and the ChatTTS tokenizer. The importer that opens it checks the
    /// tensors when the speech output loads.
    /// </summary>
    private static bool IsMiniCpmo26TtsFolder(string folder)
    {
        string config = Path.Combine(folder, "config.json");
        if (!File.Exists(config) || !File.Exists(Path.Combine(folder, "assets", "chattts_tokenizer", "tokenizer.json"))
            || !File.Exists(Path.Combine(folder, "assets", "Vocos.pt")) && !File.Exists(Path.Combine(folder, "Vocos.pt")))
        {
            return false;
        }

        try
        {
            using var json = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(config));
            return json.RootElement.TryGetProperty("tts_config", out var tts) && tts.ValueKind == System.Text.Json.JsonValueKind.Object
                && tts.TryGetProperty("model_type", out var type) && type.ValueKind == System.Text.Json.JsonValueKind.String && type.GetString() == "conditional_chattts";
        }
        catch (System.Text.Json.JsonException)
        {
            return false;
        }
    }

    /// <summary>Whether a GGUF file is MiniCPM-o 4.5's TTS (<see cref="MiniCpmoTtsGgufMapping.Matches"/>), from its header.</summary>
    private static bool IsMiniCpmoTts(string path)
    {
        if (ReadMetadataPrefix(path).GetValueOrDefault("general.architecture") as string != "llama")
        {
            return false;
        }

        using var file = GgufFile.OpenHeader(path);
        var names = file.Tensors.Select(t => t.Name).ToHashSet(StringComparer.Ordinal);
        return MiniCpmoTtsGgufMapping.TensorNames.All(names.Contains);
    }

    /// <summary>
    /// The <c>*mmproj*.gguf</c> in <paramref name="folder"/> whose metadata (the start of it) passes <paramref name="accepts"/>; of several, the one whose name without
    /// "mmproj" shares the longest prefix with the text model's (mmproj-qwen3-tts-0.6b-base-f32 for qwen3-tts-0.6b-base-f32 / -q8_0), the first in name order on a tie.
    /// </summary>
    internal static string? FindProjector(string folder, string textModel, Func<IReadOnlyDictionary<string, object>, bool> accepts)
    {
        string stem = Path.GetFileNameWithoutExtension(textModel);
        string? best = null;
        int bestShared = -1;
        foreach (string candidate in Directory.EnumerateFiles(folder, "*.gguf").Order(StringComparer.Ordinal))
        {
            if (Path.GetFileName(candidate).Contains("mmproj", StringComparison.OrdinalIgnoreCase) && accepts(ReadMetadataPrefix(candidate)))
            {
                int shared = SharedPrefix(ProjectorStem(candidate), stem);
                if (shared > bestShared)
                {
                    (best, bestShared) = (candidate, shared);
                }
            }
        }

        return best;
    }

    // A projector's file name without the extension and the "mmproj" word with its separator ("mmproj-x-f16" → "x-f16", "x.mmproj-f16" → "x.f16").
    private static string ProjectorStem(string path)
    {
        string name = Path.GetFileNameWithoutExtension(path);
        int at = name.IndexOf("mmproj", StringComparison.OrdinalIgnoreCase);
        string after = name[(at + "mmproj".Length)..];
        return at == 0 ? after.TrimStart('-', '_', '.') : name[..at] + after.TrimStart('-', '_', '.');
    }

    private static int SharedPrefix(string a, string b)
    {
        int n = 0;
        while (n < a.Length && n < b.Length && char.ToLowerInvariant(a[n]) == char.ToLowerInvariant(b[n]))
        {
            n++;
        }

        return n;
    }

    /// <summary>The MiniCPM-o audio tower beside a text GGUF in <paramref name="folder"/> (see <see cref="FindCompanions"/>), or null.</summary>
    private static string? FindChatAudioTower(string folder, string primary)
    {
        string audioFolder = Path.Combine(folder, "audio");
        var candidates = (Directory.Exists(audioFolder) ? Directory.EnumerateFiles(audioFolder, "*.gguf").Order(StringComparer.Ordinal) : Enumerable.Empty<string>())
            .Concat(Directory.EnumerateFiles(folder, "*.gguf").Order(StringComparer.Ordinal)
                .Where(f => Path.GetFileName(f).Contains("audio", StringComparison.OrdinalIgnoreCase)));
        foreach (string candidate in candidates)
        {
            if (!string.Equals(Path.GetFullPath(candidate), Path.GetFullPath(primary), StringComparison.Ordinal) && IsChatAudioTower(candidate))
            {
                return candidate;
            }
        }

        return null;
    }

    /// <summary>Whether a GGUF file is openbmb's MiniCPM-o audio tower (<see cref="MiniCpmoAudioGgufMapping"/>), from the start of its metadata.</summary>
    private static bool IsChatAudioTower(string path)
    {
        var metadata = ReadMetadataPrefix(path);
        return metadata.GetValueOrDefault("general.architecture") as string == "whisper" && metadata.ContainsKey("audio_pool_step");
    }

    // The gen projector type of each text architecture whose speech stages llama.cpp writes into an mmproj.
    private static readonly Dictionary<string, string> s_genProjectors = new(StringComparer.Ordinal)
    {
        ["pockettts"] = PocketTtsGenGgufMapping.ProjectorType,
        ["qwen3tts"] = Qwen3TtsGenGgufMapping.ProjectorType,
    };

    // The metadata values within the first 64 KiB of a GGUF file (the general, architecture and clip keys come before the tokenizer's).
    internal static IReadOnlyDictionary<string, object> ReadMetadataPrefix(string path)
    {
        var prefix = new byte[64 * 1024];
        int read;
        using (var file = File.OpenRead(path))
        {
            read = file.ReadAtLeast(prefix, prefix.Length, throwOnEndOfStream: false);
        }

        return GgufHeaderProbe.ReadMetadata(prefix.AsSpan(0, read));
    }

    ModelSource IModelImporter.OpenHeader(string path) => OpenHeader(path);

    /// <summary>Opens a GGUF model (single file or first shard of a split model).</summary>
    /// <param name="path">The <c>.gguf</c> file, or the <c>-00001-of-N.gguf</c> shard of a split model.</param>
    /// <returns>
    /// A model source whose weights are views over the memory-mapped file(s). The source owns the mapping; dispose it
    /// to unmap the file.
    /// </returns>
    /// <exception cref="InvalidDataException">The file is malformed or two tensors map to the same canonical name.</exception>
    /// <exception cref="NotSupportedException">
    /// Some tensors have no canonical mapping, or the mapping rejects the file's hyper-parameters or features (the same checks as
    /// <see cref="GgufSupport.Validate"/>).
    /// </exception>
    /// <exception cref="UnsupportedArchitectureException">The architecture has no mapping.</exception>
    /// <exception cref="UnsupportedWeightFormatException">A tensor's ggml type id is unknown.</exception>
    public static ModelSource Open(string path) => Import(path, GgufModelFiles.Open(path));

    /// <summary>
    /// Opens a GGUF model of which only the start may be on disk (a partial download), to size it (<c>ModelLoader.OpenHeader</c>): the metadata and
    /// tensor table of every shard must be there, weights whose data is missing have names, types and shapes and fail when read. A complete file opens as with
    /// <see cref="Open"/>.
    /// </summary>
    /// <param name="path">The start of a <c>.gguf</c> file, or of the first shard of a split model with the starts of the others next to it.</param>
    /// <returns>The model source, as <see cref="Open"/> returns it.</returns>
    /// <exception cref="InvalidDataException">A file ends within its header, or as for <see cref="Open"/>.</exception>
    /// <exception cref="NotSupportedException">As for <see cref="Open"/>.</exception>
    public static ModelSource OpenHeader(string path) => Import(path, GgufModelFiles.OpenHeader(path));

    /// <summary>
    /// The same as <see cref="OpenHeader(string)"/> for the first bytes of the file, e.g. fetched with HTTP range requests (the bytes are
    /// copied). <see cref="GgufHeaderProbe.ReadTensorTable"/> tells whether a prefix is long enough.
    /// </summary>
    /// <param name="prefixes">The first bytes of every shard, in order (one entry for an unsplit model).</param>
    /// <param name="name">What errors call the model.</param>
    /// <returns>The model source.</returns>
    /// <exception cref="InvalidDataException">Bytes end within a header, a shard is missing, or as for <see cref="Open"/>.</exception>
    /// <exception cref="NotSupportedException">As for <see cref="Open"/>.</exception>
    public static ModelSource OpenHeader(IReadOnlyList<ReadOnlyMemory<byte>> prefixes, string name = "model.gguf")
        => Import(name, GgufModelFiles.OpenHeader(prefixes, name));

    private static ModelSource Import(string path, GgufModelFiles files)
    {
        try
        {
            string ggufArchitecture = files.Architecture ?? throw MissingArchitecture(path, files.Tensors);
            var mapping = GgufArchitectureMappings.Find(ggufArchitecture) ?? throw new UnsupportedArchitectureException(ggufArchitecture,
                $"{path}: GGUF architecture '{ggufArchitecture}' has no canonical mapping. Supported: {string.Join(", ", GgufArchitectureMappings.All.SelectMany(m => m.GgufArchitectures))}");
            var view = new GgufMetadataView(files.Metadata, ggufArchitecture, files.FindTensor);
            mapping = mapping.ForLayout(view);
            if (mapping.Validate(view).ToList() is { Count: > 0 } problems)
            {
                throw new NotSupportedException($"{path}: {string.Join(" ", problems)}");
            }

            var (architecture, metadata, weights, attachments) = Map(path, files.Metadata, files.Tensors, mapping, view);
            return new ModelSource
            {
                Format = ModelFormats.Gguf,
                Architecture = architecture,
                Metadata = metadata,
                Weights = weights,
                Attachments = attachments,
                OwnedResources = [files],
                Path = files.First.IsMapped ? path : null,
            };
        }
        catch
        {
            files.Dispose();
            throw;
        }
    }

    /// <summary>The error for a file without <c>general.architecture</c>, naming the layouts known to omit it.</summary>
    private static Exception MissingArchitecture(string path, IReadOnlyList<GgufTensorInfo> tensors)
    {
        if (tensors.Any(tensor => tensor.Name is "model.encoder.conv1.weight" or "encoder.conv1.weight"))
        {
            return new NotSupportedException($"{path}: {WhisperGgufMapping.CandleLayout}");
        }

        return new InvalidDataException($"{path}: missing general.architecture");
    }

    /// <summary>
    /// The mapping steps of an import after <see cref="IGgufArchitectureMapping.Validate"/>: canonical weights (renamed, split, transformed)
    /// canonical metadata and the tensors stored as attachments. They read tensor data only lazily, so <see cref="GgufSupport.Validate"/> runs them on a header alone.
    /// </summary>
    /// <param name="path">The file, for errors.</param>
    /// <param name="gguf">The GGUF metadata.</param>
    /// <param name="tensors">Every tensor of every shard.</param>
    /// <param name="mapping">The architecture's mapping.</param>
    /// <param name="view">The metadata view over <paramref name="gguf"/> and <paramref name="tensors"/>.</param>
    internal static (string Architecture, Dictionary<string, object> Metadata, Dictionary<string, WeightInfo> Weights, Dictionary<string, IWeightSource> Attachments) Map(
        string path, IReadOnlyDictionary<string, object> gguf, IReadOnlyList<GgufTensorInfo> tensors, IGgufArchitectureMapping mapping, GgufMetadataView view)
    {
        var attachments = new Dictionary<string, IWeightSource>(StringComparer.Ordinal);
        var fused = new SortedSet<string>(StringComparer.Ordinal);
        var weights = MapWeights(path, tensors, mapping, view, attachments, fused);
        foreach (var (attachmentName, source) in mapping.SyntheticAttachments(view))
        {
            attachments.TryAdd(attachmentName, source);
        }

        if (GgufTensorNames.HoldsOnlyNextnBlocks(tensors.Select(t => t.Name), view)
            && !weights.Keys.Any(k => k.StartsWith("mtp.layers.", StringComparison.Ordinal) || k.StartsWith("layers.", StringComparison.Ordinal)))
        {
            // An MTP draft file of an architecture whose NextN head is not imported (it maps to no layer at all): neither a model nor a
            // usable draft. Drafter architectures of their own (gemma4-assistant) map their blocks to layers and are not affected.
            throw new NotSupportedException($"{path}: the file holds only multi-token-prediction layers (an MTP draft file), and the "
                + $"multi-token-prediction head of '{view.GgufArchitecture}' is not imported, so it cannot be loaded as a draft either.");
        }

        if (PrismHadamard.Applies(gguf))
        {
            PrismHadamard.Apply(weights, gguf, name => mapping.MapWeightName(name, view));
        }

        if (mapping is IGgufWeightTransformer transformer)
        {
            transformer.Transform(weights, view);
        }

        string architecture = mapping.ResolveArchitecture(view);
        var metadata = MapMetadata(gguf, mapping, view);
        metadata[CanonicalKeys.Architecture] = architecture;
        metadata[CanonicalKeys.SourceArchitecture] = view.GgufArchitecture;
        if (fused.Count > 0)
        {
            metadata[CanonicalKeys.SourceFusedTensors] = fused.ToArray();
        }

        if (GgufRecognitionTasks.ForMetadata(path, gguf) is { Count: > 0 } tasks)
        {
            metadata[CanonicalKeys.RecognitionTasks] = tasks.ToArray();
        }

        mapping.RefineHyperParameters(metadata, view, weights);
        return (architecture, metadata, weights, attachments);
    }

    /// <summary>Renames every tensor (splitting fused ones, adding synthetic ones) to its canonical weight, or adds it to <paramref name="attachments"/>; <paramref name="fused"/> receives the splits (<see cref="CanonicalKeys.SourceFusedTensors"/>).</summary>
    private static Dictionary<string, WeightInfo> MapWeights(string path, IReadOnlyList<GgufTensorInfo> tensors, IGgufArchitectureMapping mapping, GgufMetadataView view,
        Dictionary<string, IWeightSource> attachments, SortedSet<string> fused)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var unmapped = new List<string>();
        var (scaled, consumed) = GgufNvfp4Scales.Find(tensors);
        foreach (var tensor in tensors)
        {
            if (consumed.Contains(tensor.Name))
            {
                continue;
            }

            if (mapping.IgnoresTensor(tensor.Name, view))
            {
                continue;
            }

            var info = scaled.TryGetValue(tensor.Name, out var converted) ? converted : tensor.ToWeightInfo();
            if (mapping.MapAttachmentName(tensor.Name, view) is { } attachment)
            {
                attachments[attachment] = info.Source;
                continue;
            }

            if (mapping is IGgufSplitMapping splitter && splitter.Split(tensor.Name, info, view) is { } parts)
            {
                if (GgufFusedTensor.Of(tensor.Name, info, parts) is { } split)
                {
                    fused.Add(split.Format());
                }

                foreach (var part in parts)
                {
                    AddWeight(weights, path, part.Name, mapping.MapWeight(part, view));
                }

                continue;
            }

            if (mapping.MapWeightName(tensor.Name, view) is not { } name)
            {
                unmapped.Add(tensor.Name);
                continue;
            }

            AddWeight(weights, path, name, mapping.MapWeight(info.As(name), view));
        }

        foreach (var synthetic in mapping.SyntheticWeights(view, weights).ToList())
        {
            if (!weights.TryAdd(synthetic.Name, synthetic))
            {
                throw new InvalidDataException($"{path}: synthetic weight '{synthetic.Name}' collides with a tensor.");
            }
        }

        if (unmapped.Count > 0)
        {
            string shown = string.Join(", ", unmapped.Take(MaxUnmappedNamesReported));
            string more = unmapped.Count > MaxUnmappedNamesReported ? ", ..." : "";
            throw new NotSupportedException($"{path}: {unmapped.Count} tensor(s) of '{view.GgufArchitecture}' have no canonical mapping: {shown}{more}");
        }

        return weights;
    }

    private static void AddWeight(Dictionary<string, WeightInfo> weights, string path, string name, WeightInfo weight)
    {
        if (!weights.TryAdd(name, weight))
        {
            throw new InvalidDataException($"{path}: two tensors map to '{name}'.");
        }
    }

    /// <summary>Canonical metadata: translated tokenizer keys plus the mapping's hyper-parameters instead of llama.cpp's per-architecture keys.</summary>
    private static Dictionary<string, object> MapMetadata(IReadOnlyDictionary<string, object> gguf, IGgufArchitectureMapping mapping, GgufMetadataView view)
    {
        var metadata = new Dictionary<string, object>(ToCanonical(gguf), StringComparer.Ordinal);
        string architecturePrefix = view.GgufArchitecture + ".";
        foreach (var key in metadata.Keys.Where(k => k.StartsWith(architecturePrefix, StringComparison.Ordinal)).ToList())
        {
            metadata.Remove(key);
        }

        foreach (var (key, value) in mapping.MapHyperParameters(view))
        {
            metadata[key] = value;
        }

        return metadata;
    }

    /// <summary>Translates GGUF metadata keys to <see cref="CanonicalKeys"/>; other keys pass through.</summary>
    private static Dictionary<string, object> ToCanonical(IReadOnlyDictionary<string, object> gguf)
    {
        var md = new Dictionary<string, object>(gguf.Count, StringComparer.Ordinal);
        foreach (var (key, value) in gguf)
        {
            string canonicalKey = key.StartsWith(GgmlTokenizerPrefix, StringComparison.Ordinal) ? "tokenizer." + key[GgmlTokenizerPrefix.Length..] : key;
            md[canonicalKey] = value;
        }

        // llama.cpp's spelling and names of the pair / classifier tokens.
        if (md.Remove("tokenizer.seperator_token_id", out var separator))
        {
            md[CanonicalKeys.TokenizerSeparatorId] = separator;
        }

        if (md.Remove("tokenizer.cls_token_id", out var classifier))
        {
            md[CanonicalKeys.TokenizerClassifierId] = classifier;
        }

        md.TryGetValue(CanonicalKeys.TokenizerModel, out var tokenizerModel);
        switch (tokenizerModel)
        {
            // llama.cpp calls SentencePiece-style tokenizers "llama"; the canonical name is "spm".
            case "llama":
                md[CanonicalKeys.TokenizerModel] = "spm";
                break;
            // llama.cpp's "gemma4" tokenizer is a character-level, merge-ranked BPE with ▁ spaces and byte fallback: canonical "bpe".
            case "gemma4":
                md[CanonicalKeys.TokenizerModel] = "bpe";
                break;
            // SentencePiece unigram models (T5, XLM-RoBERTa) are "t5" in llama.cpp.
            case "t5":
                md[CanonicalKeys.TokenizerModel] = "unigram";
                break;
            case "bert":
                md[CanonicalKeys.TokenizerModel] = "wordpiece";
                if (md.TryGetValue(CanonicalKeys.TokenizerTokens, out var tokens) && tokens is string[] pieces)
                {
                    md[CanonicalKeys.TokenizerTokens] = FromPhantomSpace(pieces);
                }

                md.TryAdd(CanonicalKeys.TokenizerLowercase, true);
                break;
        }

        GgufTokenAttributes.AddStripIds(md);
        return md;
    }

    /// <summary>
    /// llama.cpp stores WordPiece vocabularies in "phantom space" form: word-initial pieces get a ▁ prefix, continuation pieces lose
    /// their ## and bracketed specials stay as they are. This restores the canonical (Hugging Face) form.
    /// </summary>
    private static string[] FromPhantomSpace(string[] tokens)
    {
        var restored = new string[tokens.Length];
        for (int i = 0; i < tokens.Length; i++)
        {
            string token = tokens[i];
            bool isBracketedSpecial = token.Length > 1 && token[0] == '[' && token[^1] == ']';
            restored[i] = token.StartsWith('▁') ? token[1..] : isBracketedSpecial ? token : "##" + token;
        }

        return restored;
    }
}
