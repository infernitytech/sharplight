using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Translates sentence-transformers metadata stored next to a checkpoint (<c>modules.json</c>, the Pooling module's config,
/// <c>config_sentence_transformers.json</c>, <c>sentence_bert_config.json</c>) and cross-encoder hints in <c>config.json</c> into the
/// canonical <c>embedding.*</c> / <c>classifier.*</c> keys.
/// </summary>
internal static class HfSentenceTransformers
{
    /// <summary>Adds the canonical embedding / classifier keys found in the sentence-transformers files of the model directory to <paramref name="md"/>.</summary>
    /// <param name="md">The canonical metadata being built.</param>
    /// <param name="dir">The model directory.</param>
    /// <param name="config">The checkpoint's <c>config.json</c>.</param>
    public static void AddTo(IDictionary<string, object> md, string dir, HfConfig config)
    {
        AddModules(md, dir);
        AddPrompts(md, dir);
        AddMaxSequenceLength(md, dir);
        AddCrossEncoder(md, config);
        HfLateInteraction.AddTo(md, dir, config);
    }

    /// <summary>Whether <paramref name="dir"/> is a sentence-transformers sparse encoder with a SPLADE pooling module (masked-LM logits, max-pooled).</summary>
    public static bool IsSplade(string dir) => SpladeConfig(dir) is not null;

    /// <summary>Whether <paramref name="dir"/> is a sentence-transformers model with a Dense module (<see cref="DenseWeights"/>).</summary>
    public static bool HasDense(string dir) => Modules(dir).Any(m => m.Type.EndsWith(".Dense", StringComparison.Ordinal));

    /// <summary>The config file of the SpladePooling module listed in <c>modules.json</c> (or on a Router's document route), or null.</summary>
    private static string? SpladeConfig(string dir)
        => Modules(dir).Where(m => m.Type.EndsWith(".SpladePooling", StringComparison.Ordinal)).Select(m => Path.Combine(dir, m.Path, "config.json")).FirstOrDefault();

    /// <summary>
    /// The modules a text passes through: <c>modules.json</c> in order, or, when that is a single sentence-transformers Router
    /// (<c>router_config.json</c>), the modules of its document route (the default route of the asymmetric sparse encoders).
    /// </summary>
    private static List<(string Type, string Path)> Modules(string dir)
    {
        var list = new List<(string Type, string Path)>();
        string modules = Path.Combine(dir, "modules.json");
        if (!File.Exists(modules))
        {
            return list;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(modules));
        foreach (var module in doc.RootElement.EnumerateArray())
        {
            string type = module.TryGetProperty("type", out var typeElement) ? typeElement.GetString() ?? "" : "";
            string path = module.TryGetProperty("path", out var pathElement) ? pathElement.GetString() ?? "" : "";
            if (type.EndsWith(".Router", StringComparison.Ordinal))
            {
                list.AddRange(Route(Path.Combine(dir, path), "document").Select(m => (m.Type, Path.Combine(path, m.Path))));
            }
            else
            {
                list.Add((type, path));
            }
        }

        return list;
    }

    /// <summary>The modules of a Router's route <paramref name="route"/> (<c>router_config.json</c>: types by path, structure by route).</summary>
    private static List<(string Type, string Path)> Route(string routerDir, string route)
    {
        var list = new List<(string Type, string Path)>();
        string config = Path.Combine(routerDir, "router_config.json");
        if (!File.Exists(config))
        {
            throw new NotSupportedException($"{routerDir}: sentence-transformers Router without router_config.json.");
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(config));
        var root = doc.RootElement;
        if (!root.TryGetProperty("structure", out var structure) || !structure.TryGetProperty(route, out var paths))
        {
            return list;
        }

        var types = root.TryGetProperty("types", out var t) ? t : default;
        foreach (var p in paths.EnumerateArray())
        {
            string path = p.GetString() ?? "";
            string type = types.ValueKind == JsonValueKind.Object && types.TryGetProperty(path, out var typeElement) ? typeElement.GetString() ?? "" : "";
            list.Add((type, path));
        }

        return list;
    }

    /// <summary>
    /// The inference-free query side of a sparse Router (OpenSearch's doc-only models): when the query route is a single
    /// SparseStaticEmbedding, its weights [V] as <see cref="WellKnown.SparseQueryWeight"/>; the opened file is added to <paramref name="owned"/>.
    /// </summary>
    /// <exception cref="NotSupportedException">The query route is something else.</exception>
    public static IReadOnlyDictionary<string, WeightInfo> SparseQueryWeights(string dir, List<IDisposable> owned)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        string modules = Path.Combine(dir, "modules.json");
        if (!File.Exists(modules) || !IsSplade(dir))
        {
            return weights;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(modules));
        foreach (var module in doc.RootElement.EnumerateArray())
        {
            string type = module.TryGetProperty("type", out var typeElement) ? typeElement.GetString() ?? "" : "";
            if (!type.EndsWith(".Router", StringComparison.Ordinal))
            {
                continue;
            }

            string routerDir = Path.Combine(dir, module.TryGetProperty("path", out var pathElement) ? pathElement.GetString() ?? "" : "");
            var query = Route(routerDir, "query");
            if (query.Count == 0)
            {
                continue;
            }

            if (query.Count != 1 || !query[0].Type.EndsWith(".SparseStaticEmbedding", StringComparison.Ordinal))
            {
                throw new NotSupportedException($"{routerDir}: sparse Router query route [{string.Join(", ", query.Select(m => m.Type))}] is not supported (only one SparseStaticEmbedding).");
            }

            string file = Path.Combine(routerDir, query[0].Path, "model.safetensors");
            if (!File.Exists(file))
            {
                throw new NotSupportedException($"{Path.GetDirectoryName(file)}: SparseStaticEmbedding weights are only read from model.safetensors.");
            }

            var st = SafetensorsFile.Open(file);
            owned.Add(st);
            var weight = st.Tensors.TryGetValue("weight", out var w) ? w : throw new InvalidDataException($"{file}: no 'weight' tensor.");
            weights[WellKnown.SparseQueryWeight] = WeightTransforms.Plain(weight.ToWeightInfo(), WellKnown.SparseQueryWeight);
        }

        return weights;
    }

    /// <summary>
    /// SPLADE pooling: sentence-transformers' activation "relu" is log(1 + relu(x)), "log1p_relu" adds another log(1 + x); the pooling must
    /// be "max" (the SPLADE models' default).
    /// </summary>
    private static void AddSplade(IDictionary<string, object> md, string config)
    {
        string activation = "relu";
        if (File.Exists(config))
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(config));
            var root = doc.RootElement;
            if (root.TryGetProperty("pooling_strategy", out var strategy) && strategy.GetString() is { } s && s != "max")
            {
                throw new NotSupportedException($"{config}: SPLADE pooling_strategy '{s}' is not supported (only max).");
            }

            if (root.TryGetProperty("activation_function", out var a) && a.GetString() is { } act)
            {
                activation = act;
            }
        }

        md[CanonicalKeys.SparseActivation] = activation switch
        {
            "relu" => "log1p_relu",
            "log1p_relu" => "log1p_log1p_relu",
            _ => throw new NotSupportedException($"{config}: SPLADE activation_function '{activation}' is not supported (relu, log1p_relu)."),
        };
    }

    /// <summary>Pooling / normalization from <c>modules.json</c>.</summary>
    private static void AddModules(IDictionary<string, object> md, string dir)
    {
        string modules = Path.Combine(dir, "modules.json");
        if (!File.Exists(modules))
        {
            return;
        }

        foreach (var (type, path) in Modules(dir))
        {
            if (type.EndsWith(".Pooling", StringComparison.Ordinal) && Pooling(Path.Combine(dir, path, "config.json")) is { } pooling)
            {
                md[CanonicalKeys.EmbeddingPooling] = pooling;
            }
            else if (type.EndsWith(".Normalize", StringComparison.Ordinal))
            {
                md[CanonicalKeys.EmbeddingNormalize] = true;
            }
            else if (type.EndsWith(".Dense", StringComparison.Ordinal))
            {
                CheckDense(dir, path);
            }
            else if (type.EndsWith(".SpladePooling", StringComparison.Ordinal))
            {
                AddSplade(md, Path.Combine(dir, path, "config.json"));
            }
        }

        if (!md.ContainsKey(CanonicalKeys.EmbeddingNormalize))
        {
            md[CanonicalKeys.EmbeddingNormalize] = false;
        }
    }

    /// <summary>
    /// The sentence-transformers Dense modules (in <c>modules.json</c> order) as canonical <c>embedding_projection.{i}.weight</c> / <c>.bias</c>
    /// weights, read from each module's <c>model.safetensors</c>; the opened files are added to <paramref name="owned"/>.
    /// </summary>
    /// <exception cref="NotSupportedException">A Dense module has a non-identity activation or no safetensors weights.</exception>
    public static IReadOnlyDictionary<string, WeightInfo> DenseWeights(string dir, List<IDisposable> owned)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        string modules = Path.Combine(dir, "modules.json");
        if (!File.Exists(modules))
        {
            return weights;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(modules));
        int index = 0;
        foreach (var module in doc.RootElement.EnumerateArray())
        {
            string type = module.TryGetProperty("type", out var typeElement) ? typeElement.GetString() ?? "" : "";
            if (!type.EndsWith(".Dense", StringComparison.Ordinal))
            {
                continue;
            }

            string path = Path.Combine(dir, module.GetProperty("path").GetString() ?? "");
            CheckDense(dir, path);
            var file = SafetensorsFile.Open(Path.Combine(path, "model.safetensors"));
            owned.Add(file);
            foreach (var (name, tensor) in file.Tensors)
            {
                string parameter = name.EndsWith("weight", StringComparison.Ordinal) ? "weight" : name.EndsWith("bias", StringComparison.Ordinal) ? "bias"
                    : throw new NotSupportedException($"{path}: unexpected Dense tensor '{name}'.");
                weights[$"embedding_projection.{index}.{parameter}"] = WeightTransforms.Plain(tensor.ToWeightInfo(), $"embedding_projection.{index}.{parameter}");
            }

            index++;
        }

        return weights;
    }

    /// <summary>A Dense module must be linear (identity activation) and stored as safetensors.</summary>
    private static void CheckDense(string dir, string modulePath)
    {
        string module = Path.Combine(dir, modulePath);
        if (!File.Exists(Path.Combine(module, "model.safetensors")))
        {
            throw new NotSupportedException($"{module}: sentence-transformers Dense modules are only read from model.safetensors.");
        }

        string config = Path.Combine(module, "config.json");
        if (!File.Exists(config))
        {
            return;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(config));
        string activation = doc.RootElement.TryGetProperty("activation_function", out var a) ? a.GetString() ?? "" : "";
        if (activation.Length > 0 && !activation.EndsWith("Identity", StringComparison.Ordinal))
        {
            throw new NotSupportedException($"{module}: Dense activation '{activation}' is not supported (only Identity).");
        }
    }

    /// <summary>Named prompts from <c>config_sentence_transformers.json</c>.</summary>
    private static void AddPrompts(IDictionary<string, object> md, string dir)
    {
        string path = Path.Combine(dir, "config_sentence_transformers.json");
        if (!File.Exists(path))
        {
            return;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var root = doc.RootElement;
        if (root.TryGetProperty("prompts", out var prompts) && prompts.ValueKind == JsonValueKind.Object)
        {
            var list = prompts.EnumerateObject()
                .Where(p => p.Value.ValueKind == JsonValueKind.String)
                .Select(p => $"{p.Name}={p.Value.GetString()}")
                .ToArray();
            if (list.Length > 0)
            {
                md[CanonicalKeys.EmbeddingPrompts] = list;
            }
        }

        if (root.TryGetProperty("default_prompt_name", out var defaultPrompt) && defaultPrompt.ValueKind == JsonValueKind.String)
        {
            md[CanonicalKeys.EmbeddingDefaultPrompt] = defaultPrompt.GetString()!;
        }
    }

    /// <summary>The tokenizer's maximum length from <c>sentence_bert_config.json</c>.</summary>
    private static void AddMaxSequenceLength(IDictionary<string, object> md, string dir)
    {
        string path = Path.Combine(dir, "sentence_bert_config.json");
        if (!File.Exists(path))
        {
            return;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        if (doc.RootElement.TryGetProperty("max_seq_length", out var maxLength) && maxLength.ValueKind == JsonValueKind.Number)
        {
            md[CanonicalKeys.TokenizerMaxLength] = maxLength.GetInt32();
        }
    }

    /// <summary>
    /// Cross-encoders and other sequence classifiers: sentence-transformers applies a sigmoid to single-label outputs unless the model says
    /// otherwise; multi-label heads (<c>problem_type</c> "multi_label_classification") get a sigmoid as in the transformers pipeline.
    /// </summary>
    private static void AddCrossEncoder(IDictionary<string, object> md, HfConfig config)
    {
        if (!config.Architectures.Any(a => a.EndsWith("ForSequenceClassification", StringComparison.Ordinal)))
        {
            return;
        }

        string? activationFunction = config.GetString("sbert_ce_default_activation_function");
        var id2label = config.Get("id2label") is { ValueKind: JsonValueKind.Object } labelMap ? labelMap : (JsonElement?)null;
        int labelCount = id2label is { } map ? map.EnumerateObject().Count() : config.GetInt("num_labels") ?? 1;
        md[CanonicalKeys.ClassifierActivation] = activationFunction switch
        {
            // transformers' text-classification pipeline: sigmoid for one label and for multi-label heads.
            null => labelCount == 1 || config.GetString("problem_type") == "multi_label_classification" ? "sigmoid" : "softmax",
            _ when activationFunction.EndsWith("Sigmoid", StringComparison.Ordinal) => "sigmoid",
            _ when activationFunction.EndsWith("Softmax", StringComparison.Ordinal) => "softmax",
            _ => "none",
        };
        if (id2label is { } labels)
        {
            md[CanonicalKeys.ClassifierLabels] = labels.EnumerateObject()
                .OrderBy(p => int.Parse(p.Name))
                .Select(p => p.Value.GetString() ?? "")
                .ToArray();
        }
    }

    private static string? Pooling(string path)
    {
        if (!File.Exists(path))
        {
            return null;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var root = doc.RootElement;
        bool IsEnabled(string key) => root.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.True;
        if (IsEnabled("pooling_mode_cls_token"))
        {
            return "cls";
        }

        if (IsEnabled("pooling_mode_lasttoken"))
        {
            return "last";
        }

        if (IsEnabled("pooling_mode_mean_tokens"))
        {
            return "mean";
        }

        if (root.TryGetProperty("pooling_mode", out var mode) && mode.ValueKind == JsonValueKind.String)
        {
            return mode.GetString();
        }

        throw new NotSupportedException($"{path}: only cls, mean and last-token pooling are supported.");
    }
}
