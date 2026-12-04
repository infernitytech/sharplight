using Sharplight.Import.PyTorch;
using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Importer for GLiNER zero-shot entity extraction models as released by the <c>gliner</c> package (urchade/gliner_small-v2.1, -medium, -large,
/// -multi-v2.1 and their fine-tunes: a folder with <c>gliner_config.json</c> and <c>pytorch_model.bin</c> or <c>model.safetensors</c>, no
/// <c>config.json</c>) → canonical <c>encoder</c> with a GLiNER head (<see cref="CanonicalKeys.GlinerSpanMode"/>, weights below <c>gliner.</c>;
/// documented on <c>GlinerSpanHead</c>). The backbone (<c>token_rep_layer.bert_layer.model.*</c>) goes through <see cref="DebertaV2HfMapping"/>
/// (DeBERTa-v2 / v3, canonical <c>encoder</c>) or <see cref="ModernBertHfMapping"/> (ModernBERT and Ettin encoders of knowledgator's
/// gliner-bi-*-v2.0 and modern-gliner-bi-*-v1.0, canonical bidirectional <c>decoder</c>) with the configuration of <c>encoder_config</c> in
/// <c>gliner_config.json</c> or else the backbone's own <c>config.json</c>.
/// </summary>
/// <remarks>
/// The tokenizer is the backbone's (<c>model_name</c>, e.g. microsoft/deberta-v3-small) unless the model folder has tokenizer files itself;
/// the backbone folder is found as <c>model_name</c> when that is a local folder, as a sibling folder named like the repository
/// (<c>deberta-v3-small</c> or <c>microsoft--deberta-v3-small</c>), or in the Hugging Face hub cache. GLiNER's added tokens
/// (<c>[FLERT]</c>, <c>&lt;&lt;ENT&gt;&gt;</c>, <c>&lt;&lt;SEP&gt;&gt;</c>) follow the backbone's vocabulary; their ids are the tokenizer's when it has
/// them, else <c>class_token_index</c> and the next id, else the last two rows of the embedding table. Supported: span mode <c>markerV0</c>
/// and <c>token_level</c> (knowledgator's gliner-multitask models: the <c>Scorer</c> of start / end / inside logits per word and type, without span
/// representations) with "first" subtoken pooling, the whitespace word splitter, up to one bidirectional LSTM layer; not (yet) token-level
/// bi-encoders, fused layers or post-fusion schemas.
/// <para>Bi-encoders (<c>labels_encoder</c>, e.g. knowledgator/gliner-bi-small-v1.0 with sentence-transformers/all-MiniLM-L6-v2): the label
/// encoder's weights are part of the checkpoint (<c>token_rep_layer.labels_encoder.model.*</c>, a BERT-family encoder mapped by
/// <see cref="EncoderHfMapping"/> with <c>labels_encoder_config</c>); they become <c>gliner.labels.*</c>, its hyper-parameters and tokenizer
/// the metadata below <see cref="CanonicalKeys.GlinerLabelsPrefix"/>, <c>labels_projection</c> <c>gliner.label_projection.*</c>. A
/// bi-encoder's <c>rnn.*</c> weights are dropped: gliner builds the LSTM but never runs it for bi-encoders. Its tokenizer
/// is the model folder's <c>labels_tokenizer</c> subfolder (gliner ≥ 0.2.2x saves it there), else found like the backbone's
/// (<c>labels_encoder</c> as a local folder, a sibling folder <c>all-MiniLM-L6-v2</c> / <c>sentence-transformers--all-MiniLM-L6-v2</c>, the
/// Hugging Face hub cache).</para>
/// <para>The weights are one file of the folder (<see cref="CheckpointFile"/>): <c>model.safetensors</c>, else <c>pytorch_model.bin</c>, else a
/// precision variant <c>model.&lt;dtype&gt;.safetensors</c>; Hub snapshots of knowledgator's models hold several of them, each the whole model.</para>
/// </remarks>
/// <param name="options">Import options, or <see langword="null"/> for the defaults.</param>
/// <param name="torch">The configured pickle limits (<see cref="TorchCheckpointOptions"/> from the container), or <see langword="null"/> for the defaults.</param>
public sealed class GlinerImporter(HuggingFaceImportOptions? options = null, TorchCheckpointOptions? torch = null) : IModelImporter
{
    /// <summary>The format id.</summary>
    public const string FormatName = "gliner";

    private const string ConfigName = "gliner_config.json";
    private const string BackbonePrefix = "token_rep_layer.bert_layer.model.";
    private const string LabelsPrefix = "token_rep_layer.labels_encoder.model.";

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 20;

    /// <inheritdoc/>
    /// <remarks>Recognizes what <see cref="CanOpen"/> accepts and reports its kind from the folder layout; nothing else is checked before the import.</remarks>
    public ModelInspection? Inspect(ModelInspectionSource source)
        => source.Path is { } path && CanOpen(path) ? new ModelInspection { Format = Format, Kind = ModelKinds.EntityExtraction, Support = SupportLevel.Supported } : null;

    /// <inheritdoc/>
    public bool CanOpen(string path) => Folder(path) is not null;

    /// <summary>Opens a GLiNER model folder (or its weights file).</summary>
    /// <param name="path">The folder holding <c>gliner_config.json</c>, or a weights file inside it.</param>
    /// <returns>The canonical source; it owns the memory-mapped weights.</returns>
    /// <exception cref="NotSupportedException">The model's span mode, backbone or options are not supported, or its backbone (config or tokenizer) is not found.</exception>
    public ModelSource Open(string path)
    {
        options ??= HuggingFaceImportOptions.Default;
        string dir = Folder(path) ?? throw new NotSupportedException($"'{path}' is not a GLiNER model ({ConfigName} with model.safetensors, pytorch_model.bin or model.<dtype>.safetensors).");
        using var gliner = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, ConfigName)), new JsonDocumentOptions { AllowTrailingCommas = true });
        var g = gliner.RootElement;
        string name = new DirectoryInfo(dir).Name;
        Check(g, name);
        string configText = BackboneConfig(g, dir, name, out string tokenizerDir);
        using var config = HfConfig.Parse(configText, tokenizerDir);
        IHfArchitectureMapping mapping = config.ModelType switch
        {
            "deberta-v2" => new DebertaV2HfMapping(),
            "modernbert" => new ModernBertHfMapping(),
            _ => throw new NotSupportedException($"{name}: GLiNER backbone '{config.ModelType}' is not supported (deberta-v2, modernbert)."),
        };
        if (mapping.Validate(config).ToList() is { Count: > 0 } problems)
        {
            throw new NotSupportedException($"{name}: {string.Join(" ", problems)}");
        }

        string? labelsEncoder = Text(g, "labels_encoder");
        using var labelsConfig = labelsEncoder is null ? null : LabelsConfig(g, dir, name, labelsEncoder);
        var checkpoint = SafetensorsCheckpoint.OpenFiles(dir, [CheckpointFile(dir)!], torch);
        try
        {
            var md = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Architecture] = mapping.Architecture,
                [CanonicalKeys.Name] = name,
                [CanonicalKeys.SourceArchitecture] = "gliner",
            };
            foreach (var (k, v) in mapping.MapHyperParameters(config, options))
            {
                md[k] = v;
            }

            HfTokenizerTranslator.AddTo(md, tokenizerDir, config);
            var backboneTensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
            var labelTensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
            var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
            foreach (var (tensorName, tensor) in checkpoint.Tensors)
            {
                if (tensorName.StartsWith(BackbonePrefix, StringComparison.Ordinal))
                {
                    backboneTensors[tensorName[BackbonePrefix.Length..]] = tensor;
                }
                else if (labelsConfig is not null && tensorName.StartsWith(LabelsPrefix, StringComparison.Ordinal))
                {
                    labelTensors[tensorName[LabelsPrefix.Length..]] = tensor;
                }
                else if (labelsConfig is not null && tensorName.StartsWith("rnn.", StringComparison.Ordinal))
                {
                    // gliner builds the LSTM of a bi-encoder but never runs it (BaseBiEncoderModel, 0.2.16 to 0.2.30).
                    continue;
                }
                else
                {
                    string canonical = HeadName(tensorName) ?? throw new NotSupportedException($"{name}: GLiNER tensor '{tensorName}' has no canonical mapping.");
                    weights[canonical] = tensor.ToWeightInfo().As(canonical);
                }
            }

            foreach (var (k, w) in mapping.MapWeights(config, backboneTensors, options))
            {
                weights[k] = w;
            }

            if (labelsConfig is not null)
            {
                AddLabelEncoder(md, weights, labelsConfig, labelTensors, name, options);
            }

            string mode = Text(g, "span_mode") ?? "markerV0";
            if (mode == "token_level")
            {
                SplitScorerInput(weights, name);
            }

            string[] head = mode == "token_level"
                ? ["gliner.scorer.token.weight", "gliner.scorer.label.weight", "gliner.scorer.in.pair.weight", "gliner.scorer.out.weight"]
                : ["gliner.span.start.in.weight", "gliner.span.end.in.weight", "gliner.span.out.in.weight", "gliner.prompt.in.weight"];
            foreach (string required in head)
            {
                if (!weights.ContainsKey(required))
                {
                    throw new NotSupportedException($"{name}: the GLiNER head has no '{required}'.");
                }
            }

            int rows = (int)weights["token_embedding.weight"].Shape[0].Fixed;
            var (entity, separator) = SpecialIds(g, md, rows);
            md[CanonicalKeys.GlinerSpanMode] = mode;
            md[CanonicalKeys.GlinerMaxWidth] = Int(g, "max_width") ?? 12;
            md[CanonicalKeys.GlinerMaxWords] = Int(g, "max_len") ?? 384;
            md[CanonicalKeys.GlinerEntityTokenId] = entity;
            md[CanonicalKeys.GlinerSeparatorTokenId] = separator;
            md[CanonicalKeys.GlinerEmbedEntityToken] = !g.TryGetProperty("embed_ent_token", out var embed) || embed.ValueKind != JsonValueKind.False;
            md[CanonicalKeys.GlinerWordSplitter] = Text(g, "words_splitter_type") ?? "whitespace";
            if (ByteLevelPrefixSpace(tokenizerDir))
            {
                md[CanonicalKeys.GlinerWordPrefixSpace] = true;
            }

            md[CanonicalKeys.EmbeddingPooling] = "cls";
            return new ModelSource
            {
                Format = FormatName,
                Architecture = mapping.Architecture,
                Metadata = md,
                Weights = weights,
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

    // gliner_config.json keys the head supports; the package's defaults where a key is missing (GLiNERConfig).
    private static void Check(JsonElement g, string name)
    {
        string mode = Text(g, "span_mode") ?? "markerV0";
        if (mode is not ("markerV0" or "token_level"))
        {
            throw new NotSupportedException($"{name}: GLiNER span mode '{mode}' is not supported yet (markerV0, token_level).");
        }

        if (g.TryGetProperty("represent_spans", out var rs) && rs.ValueKind == JsonValueKind.True)
        {
            throw new NotSupportedException($"{name}: token-level GLiNER models with span representations (represent_spans) are not supported yet.");
        }

        if (mode == "token_level" && Text(g, "labels_encoder") is not null)
        {
            throw new NotSupportedException($"{name}: token-level GLiNER bi-encoders (labels_encoder with span mode token_level) are not supported yet.");
        }

        if (g.TryGetProperty("labels_decoder", out var ld) && ld.ValueKind == JsonValueKind.String)
        {
            throw new NotSupportedException($"{name}: GLiNER models with a label decoder ({ld.GetString()}) are not supported.");
        }

        if (g.TryGetProperty("fuse_layers", out var fuse) && fuse.ValueKind == JsonValueKind.True)
        {
            throw new NotSupportedException($"{name}: GLiNER models with fused encoder layers (fuse_layers) are not supported yet.");
        }

        if (Text(g, "post_fusion_schema") is { Length: > 0 } schema)
        {
            throw new NotSupportedException($"{name}: GLiNER post-fusion layers ('{schema}') are not supported yet.");
        }

        if ((Text(g, "subtoken_pooling") ?? "first") != "first")
        {
            throw new NotSupportedException($"{name}: GLiNER subtoken pooling '{Text(g, "subtoken_pooling")}' is not supported (first).");
        }

        if ((Text(g, "words_splitter_type") ?? "whitespace") != "whitespace")
        {
            throw new NotSupportedException($"{name}: GLiNER word splitter '{Text(g, "words_splitter_type")}' is not supported (whitespace).");
        }

        if (Int(g, "num_rnn_layers") is > 1 and var layers)
        {
            throw new NotSupportedException($"{name}: {layers} LSTM layers are not supported (one).");
        }
    }

    // The token-level scorer's first output layer [4D, 3D] (inputs token ‖ label ‖ pair) as three [4D, D] column blocks (GlinerSpanHead).
    private static void SplitScorerInput(Dictionary<string, WeightInfo> weights, string name)
    {
        if (!weights.Remove("gliner.scorer.in.weight", out var w))
        {
            throw new NotSupportedException($"{name}: the GLiNER scorer has no 'scorer.out_mlp.0.weight'.");
        }

        long rows = w.Shape[0].Fixed;
        long columns = w.Shape[1].Fixed;
        if (w.Shape.Rank != 2 || columns % 3 != 0 || w.Type.IsQuantized || w.InputOrder is not null)
        {
            throw new NotSupportedException($"{name}: unexpected GLiNER scorer layer {w.Type}{w.Shape}.");
        }

        long d = columns / 3;
        int eb = w.Type.ElementSize;
        foreach (var (part, index) in new[] { ("token", 0), ("label", 1), ("pair", 2) })
        {
            string canonical = $"gliner.scorer.in.{part}.weight";
            weights[canonical] = WeightInfo.Derived(canonical, w.Type, new Sharplight.Tensors.Shape(rows, d), () =>
            {
                using var pooled = w.ReadPooled();
                ReadOnlySpan<byte> all = pooled.Span;
                var block = new byte[rows * d * eb];
                for (long r = 0; r < rows; r++)
                {
                    all.Slice((int)((r * columns + index * d) * eb), (int)(d * eb)).CopyTo(block.AsSpan((int)(r * d * eb), (int)(d * eb)));
                }

                return block;
            });
        }
    }

    // The ids of <<ENT>> and <<SEP>>: the tokenizer's, else class_token_index and the next id (the order GLiNER adds them in), else the last two embedding rows.
    private static (int Entity, int Separator) SpecialIds(JsonElement g, IReadOnlyDictionary<string, object> md, int rows)
    {
        string entityToken = Text(g, "ent_token") ?? "<<ENT>>";
        string separatorToken = Text(g, "sep_token") ?? "<<SEP>>";
        if (md.TryGetValue(CanonicalKeys.TokenizerTokens, out var tokens) && tokens is IEnumerable<string> list)
        {
            var index = list.Select((t, i) => (t, i)).Where(p => p.t == entityToken || p.t == separatorToken).ToDictionary(p => p.t, p => p.i, StringComparer.Ordinal);
            if (index.TryGetValue(entityToken, out int e) && index.TryGetValue(separatorToken, out int s))
            {
                return (e, s);
            }
        }

        if (Int(g, "class_token_index") is >= 0 and var classToken)
        {
            return (classToken, classToken + 1);
        }

        return (rows - 2, rows - 1);
    }

    // GLiNER head tensors → canonical names; null for an unknown tensor.
    private static string? HeadName(string name)
    {
        static string? Mlp(string rest, string prefix) => rest switch
        {
            "0.weight" => prefix + ".in.weight",
            "0.bias" => prefix + ".in.bias",
            "3.weight" => prefix + ".out.weight",
            "3.bias" => prefix + ".out.bias",
            _ => null,
        };

        const string span = "span_rep_layer.span_rep_layer.";
        if (name.StartsWith(span, StringComparison.Ordinal))
        {
            string rest = name[span.Length..];
            foreach (var (module, canonical) in new[] { ("project_start.", "gliner.span.start"), ("project_end.", "gliner.span.end"), ("out_project.", "gliner.span.out") })
            {
                if (rest.StartsWith(module, StringComparison.Ordinal))
                {
                    return Mlp(rest[module.Length..], canonical);
                }
            }

            return null;
        }

        const string scorer = "scorer.";
        if (name.StartsWith(scorer, StringComparison.Ordinal))
        {
            string rest = name[scorer.Length..];
            return rest switch
            {
                "proj_token.weight" or "proj_token.bias" => "gliner.scorer.token." + rest[(rest.IndexOf('.') + 1)..],
                "proj_label.weight" or "proj_label.bias" => "gliner.scorer.label." + rest[(rest.IndexOf('.') + 1)..],
                "out_mlp.0.weight" => "gliner.scorer.in.weight",
                "out_mlp.0.bias" => "gliner.scorer.in.bias",
                "out_mlp.3.weight" => "gliner.scorer.out.weight",
                "out_mlp.3.bias" => "gliner.scorer.out.bias",
                _ => null,
            };
        }

        if (name.StartsWith("prompt_rep_layer.", StringComparison.Ordinal))
        {
            return Mlp(name["prompt_rep_layer.".Length..], "gliner.prompt");
        }

        if (name is "token_rep_layer.projection.weight" or "token_rep_layer.projection.bias")
        {
            return "gliner.projection." + name[(name.LastIndexOf('.') + 1)..];
        }

        if (name is "token_rep_layer.labels_projection.weight" or "token_rep_layer.labels_projection.bias")
        {
            return "gliner.label_projection." + name[(name.LastIndexOf('.') + 1)..];
        }

        const string rnn = "rnn.lstm.";
        if (name.StartsWith(rnn, StringComparison.Ordinal))
        {
            string rest = name[rnn.Length..];
            bool reverse = rest.EndsWith("_l0_reverse", StringComparison.Ordinal);
            string stem = reverse ? rest[..^"_l0_reverse".Length] : rest.EndsWith("_l0", StringComparison.Ordinal) ? rest[..^"_l0".Length] : "";
            return stem is "weight_ih" or "weight_hh" or "bias_ih" or "bias_hh" ? "gliner.rnn." + stem + (reverse ? "_reverse" : "") : null;
        }

        return null;
    }

    // The folder of a GLiNER model a path names, or null.
    /// <summary>
    /// The one checkpoint file of a GLiNER folder: <c>model.safetensors</c>, else <c>pytorch_model.bin</c>, else a precision variant
    /// <c>model.&lt;dtype&gt;.safetensors</c> (fp32 / f32 first, then bf16, fp16, then by name). Hub snapshots of knowledgator's gliner-multitask
    /// models hold <c>pytorch_model.bin</c> beside <c>model.bf16.safetensors</c> and <c>model.fp16.safetensors</c>, each the whole model.
    /// </summary>
    internal static string? CheckpointFile(string dir)
    {
        foreach (string name in (string[])["model.safetensors", "pytorch_model.bin"])
        {
            if (File.Exists(Path.Combine(dir, name)))
            {
                return Path.Combine(dir, name);
            }
        }

        static int Rank(string dtype) => dtype switch { "fp32" or "f32" or "float32" => 0, "bf16" or "bfloat16" => 1, "fp16" or "f16" or "float16" => 2, _ => 3 };
        return Directory.EnumerateFiles(dir, "model.*.safetensors")
            .Select(p => (Path: p, DType: Path.GetFileName(p)["model.".Length..^".safetensors".Length]))
            .Where(v => v.DType.Length > 0 && !v.DType.Contains('.') && !v.DType.Contains('-'))
            .OrderBy(v => Rank(v.DType)).ThenBy(v => v.DType, StringComparer.Ordinal)
            .Select(v => v.Path).FirstOrDefault();
    }

    private static string? Folder(string path)
    {
        try
        {
            string? dir = Directory.Exists(path) ? Path.GetFullPath(path)
                : File.Exists(path) && (path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || path.EndsWith(".bin", StringComparison.OrdinalIgnoreCase))
                    ? Path.GetDirectoryName(Path.GetFullPath(path)) : null;
            return dir is not null && File.Exists(Path.Combine(dir, ConfigName)) && !File.Exists(Path.Combine(dir, "config.json"))
                && CheckpointFile(dir) is not null ? dir : null;
        }
        catch (IOException)
        {
            return null;
        }
        catch (UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>
    /// What <see cref="Open"/> would not find for the GLiNER model at <paramref name="path"/>: the backbone's or the label encoder's
    /// configuration or tokenizer (not in the model folder, a sibling folder named after the repository or the Hugging Face cache).
    /// </summary>
    /// <param name="path">The model folder or a weights file inside it.</param>
    /// <returns>The reason <see cref="Open"/> would throw, or <see langword="null"/> when they all resolve or the path is no GLiNER model.</returns>
    /// <remarks>Tests use it to skip a model whose weights are present but whose backbone files are not (issue #1475).</remarks>
    internal static string? MissingDependency(string path)
    {
        if (Folder(path) is not { } dir)
        {
            return null;
        }

        using var gliner = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, ConfigName)), new JsonDocumentOptions { AllowTrailingCommas = true });
        var g = gliner.RootElement;
        string name = new DirectoryInfo(dir).Name;
        try
        {
            BackboneConfig(g, dir, name, out _);
            if (Text(g, "labels_encoder") is { } labelsEncoder)
            {
                LabelsConfigText(g, dir, name, labelsEncoder, out _);
            }

            return null;
        }
        catch (NotSupportedException e)
        {
            return e.Message;
        }
    }

    // The backbone's configuration (encoder_config, else the backbone folder's config.json) and its tokenizer folder (the model folder's, else the
    // backbone folder's).
    private static string BackboneConfig(JsonElement g, string dir, string name, out string tokenizerDir)
    {
        string? modelName = Text(g, "model_name");
        string? backbone = modelName is null ? null : FindBackbone(dir, modelName);
        // encoder_config is the backbone's whole configuration as GLiNER loaded it; its head (architectures, id2label) is not part of the model.
        string configText = g.TryGetProperty("encoder_config", out var ec) && ec.ValueKind == JsonValueKind.Object ? BackboneOnly(ec)
            : backbone is not null && File.Exists(Path.Combine(backbone, "config.json")) ? File.ReadAllText(Path.Combine(backbone, "config.json"))
            : throw new NotSupportedException($"{name}: the backbone configuration ({modelName}) is not found: put the backbone's config.json and tokenizer files "
                + "into the model folder or a sibling folder named after the repository, or download it into the Hugging Face cache.");
        tokenizerDir = HasTokenizer(dir) ? dir
            : backbone is not null && HasTokenizer(backbone) ? backbone
            : throw new NotSupportedException($"{name}: the backbone tokenizer ({modelName}) is not found (tokenizer.json or spm.model in the model folder, a sibling folder or the Hugging Face cache).");
        return configText;
    }

    // The label encoder's configuration (labels_encoder_config, else its folder's config.json) with its tokenizer folder.
    private static HfConfig LabelsConfig(JsonElement g, string dir, string name, string labelsEncoder)
    {
        string configText = LabelsConfigText(g, dir, name, labelsEncoder, out string tokenizerDir);
        return HfConfig.Parse(configText, tokenizerDir);
    }

    private static string LabelsConfigText(JsonElement g, string dir, string name, string labelsEncoder, out string tokenizerDir)
    {
        string? folder = FindBackbone(dir, labelsEncoder);
        string labelsTokenizer = Path.Combine(dir, "labels_tokenizer");
        tokenizerDir = HasTokenizer(labelsTokenizer) ? labelsTokenizer
            : folder is not null && HasTokenizer(folder) ? folder
            : throw new NotSupportedException($"{name}: the tokenizer of the label encoder ({labelsEncoder}) is not found (a labels_tokenizer subfolder, a sibling "
                + "folder named after the repository or the Hugging Face cache).");
        string configText = g.TryGetProperty("labels_encoder_config", out var lc) && lc.ValueKind == JsonValueKind.Object ? BackboneOnly(lc)
            : folder is not null && File.Exists(Path.Combine(folder, "config.json")) ? File.ReadAllText(Path.Combine(folder, "config.json"))
            : throw new NotSupportedException($"{name}: the label encoder's configuration ({labelsEncoder}) is not found.");
        return configText;
    }

    // The label encoder of a bi-encoder: hyper-parameters and tokenizer below gliner.labels., its weights renamed to gliner.labels.*.
    private static void AddLabelEncoder(Dictionary<string, object> md, Dictionary<string, WeightInfo> weights, HfConfig config,
        Dictionary<string, SafetensorsTensor> tensors, string name, HuggingFaceImportOptions options)
    {
        IHfArchitectureMapping mapping = new EncoderHfMapping();
        if (!mapping.ModelTypes.Contains(config.ModelType))
        {
            throw new NotSupportedException($"{name}: GLiNER label encoder '{config.ModelType}' is not supported ({string.Join(", ", mapping.ModelTypes)}).");
        }

        if (mapping.Validate(config).ToList() is { Count: > 0 } problems)
        {
            throw new NotSupportedException($"{name} (label encoder): {string.Join(" ", problems)}");
        }

        if (tensors.Count == 0)
        {
            throw new NotSupportedException($"{name}: the checkpoint has no label encoder weights ({LabelsPrefix}*).");
        }

        var labels = new Dictionary<string, object>(StringComparer.Ordinal);
        foreach (var (k, v) in mapping.MapHyperParameters(config, options))
        {
            labels[k] = v;
        }

        HfTokenizerTranslator.AddTo(labels, config.Directory, config);
        foreach (var (k, v) in labels)
        {
            md[CanonicalKeys.GlinerLabelsPrefix + k] = v;
        }

        foreach (var (k, w) in mapping.MapWeights(config, tensors, options))
        {
            weights[CanonicalKeys.GlinerLabelsPrefix + k] = w.As(CanonicalKeys.GlinerLabelsPrefix + k);
        }
    }

    private static string BackboneOnly(JsonElement config)
    {
        var node = System.Text.Json.Nodes.JsonNode.Parse(config.GetRawText())!.AsObject();
        foreach (string key in new[] { "architectures", "id2label", "label2id", "problem_type" })
        {
            node.Remove(key);
        }

        return node.ToJsonString();
    }

    // Whether tokenizer.json has a ByteLevel pre-tokenizer with add_prefix_space: gliner's pre-split words then each get a leading space (Ettin).
    private static bool ByteLevelPrefixSpace(string tokenizerDir)
    {
        string path = Path.Combine(tokenizerDir, "tokenizer.json");
        if (!File.Exists(path))
        {
            return false;
        }

        using var tokenizer = JsonDocument.Parse(File.ReadAllText(path));
        return tokenizer.RootElement.TryGetProperty("pre_tokenizer", out var preTokenizer) && PrefixSpace(preTokenizer);

        static bool PrefixSpace(JsonElement p)
        {
            if (p.ValueKind != JsonValueKind.Object || Text(p, "type") is not { } type)
            {
                return false;
            }

            if (type == "Sequence" && p.TryGetProperty("pretokenizers", out var children) && children.ValueKind == JsonValueKind.Array)
            {
                return children.EnumerateArray().Any(PrefixSpace);
            }

            return type == "ByteLevel" && p.TryGetProperty("add_prefix_space", out var add) && add.ValueKind == JsonValueKind.True;
        }
    }

    private static bool HasTokenizer(string dir) => File.Exists(Path.Combine(dir, "tokenizer.json")) || File.Exists(Path.Combine(dir, "spm.model"));

    // The backbone folder of model_name: a local folder, a sibling named like the repository, or a hub cache snapshot.
    private static string? FindBackbone(string dir, string modelName)
    {
        static bool IsBackbone(string d) => File.Exists(Path.Combine(d, "config.json")) || HasTokenizer(d);
        if (Path.IsPathRooted(modelName) && Directory.Exists(modelName) && IsBackbone(modelName))
        {
            return modelName;
        }

        string? parent = Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(dir));
        string repository = modelName.Replace('\\', '/');
        string last = repository[(repository.LastIndexOf('/') + 1)..];
        foreach (string candidate in new[] { Path.Combine(dir, last), parent is null ? "" : Path.Combine(parent, last), parent is null ? "" : Path.Combine(parent, repository.Replace("/", "--", StringComparison.Ordinal)) })
        {
            if (candidate.Length > 0 && Directory.Exists(candidate) && IsBackbone(candidate))
            {
                return candidate;
            }
        }

        foreach (string cache in OmniVoiceHfMapping.HubCacheDirectories())
        {
            string snapshots = Path.Combine(cache, "models--" + repository.Replace("/", "--", StringComparison.Ordinal), "snapshots");
            if (Directory.Exists(snapshots) && Directory.GetDirectories(snapshots).Order(StringComparer.Ordinal).FirstOrDefault(IsBackbone) is { } snapshot)
            {
                return snapshot;
            }
        }

        return null;
    }

    private static string? Text(JsonElement g, string key) => g.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static int? Int(JsonElement g, string key) => g.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;
}
