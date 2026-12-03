using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// <see cref="HuggingFaceImporter.Inspect"/>: judges a checkpoint from its <c>config.json</c> (and ModelOpt's <c>hf_quant_config.json</c>) with the
/// importer's architecture mappings (<see cref="HfSupport"/>), before any weight is read.
/// </summary>
internal static class HfInspector
{
    private const string ConfigFile = "config.json";
    private const string QuantizationConfigFile = "hf_quant_config.json";

    /// <summary>Configuration objects that hold the language model's settings in multimodal checkpoints.</summary>
    private static readonly string[] s_nested = ["text_config", "llm_config", "language_config"];

    /// <summary>Inspects a checkpoint folder, its configuration read before a download, or a model type; null when the source holds no <c>config.json</c>.</summary>
    /// <param name="source">What to inspect.</param>
    public static ModelInspection? Inspect(ModelInspectionSource source)
    {
        if (source.Architecture is { } modelType)
        {
            if (!string.Equals(source.Format, ModelFormats.Safetensors, StringComparison.OrdinalIgnoreCase))
            {
                return null;
            }

            // A search result names the model type and the quantization method only: judge those, not the hyper-parameters.
            var config = new JsonObject { ["model_type"] = modelType };
            if (source.Quantization is { } method)
            {
                config["quantization_config"] = method == "mlx" ? new JsonObject { ["bits"] = 4 } : new JsonObject { ["quant_method"] = method };
            }

            return FromConfig(config.ToJsonString(), null, validate: false);
        }

        if (source.Path is { } path)
        {
            return FromPath(path);
        }

        string? configJson = Text(source.Files, ConfigFile);
        return configJson is null ? null : FromConfig(configJson, Text(source.Files, QuantizationConfigFile), validate: true);
    }

    private static ModelInspection? FromPath(string path)
    {
        try
        {
            string folder = Directory.Exists(path) ? path : Path.GetDirectoryName(Path.GetFullPath(path)) ?? path;
            string config = Path.Combine(folder, ConfigFile);
            if (!File.Exists(config))
            {
                return null;
            }

            string quantization = Path.Combine(folder, QuantizationConfigFile);
            var inspection = FromConfig(File.ReadAllText(config), File.Exists(quantization) ? File.ReadAllText(quantization) : null, validate: true);
            return inspection with { Tasks = HfRecognitionTasks.ForFolder(folder) };
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>The inspection of a checkpoint's configuration.</summary>
    /// <param name="configJson">The text of <c>config.json</c>.</param>
    /// <param name="quantizationConfigJson">The text of <c>hf_quant_config.json</c>, or null.</param>
    /// <param name="validate">Run the mapping's checks of the hyper-parameters and features (false for a configuration that holds only the model type).</param>
    private static ModelInspection FromConfig(string configJson, string? quantizationConfigJson, bool validate)
    {
        var inspection = new ModelInspection { Format = ModelFormats.Safetensors, Dimensions = DimensionsOf(configJson) };
        if (HfSupport.GetModelType(configJson) is not { } modelType)
        {
            return inspection;
        }

        var level = HfSupport.GetArchitectureSupport(modelType);
        var quantization = HfSupport.GetQuantizationSupport(configJson, quantizationConfigJson);
        inspection = inspection with
        {
            Architecture = modelType,
            Support = level,
            SupportNote = level == SupportLevel.Partial ? HfSupport.GetPartialSupportNote(modelType) : null,
            IsDraftModel = HfSupport.IsDraftModel(modelType),
            Quantization = quantization.Method,
            QuantizationSupport = quantization.Method is null ? null : quantization.Level,
            IsComplete = validate,
        };
        if (level == SupportLevel.Unsupported)
        {
            return inspection with { Problems = [$"No importer mapping exists for the Hugging Face model type '{modelType}'."], IsComplete = true };
        }

        return validate && !inspection.IsDraftModel ? inspection with { Problems = HfSupport.Validate(configJson) } : inspection;
    }

    /// <summary>The dimensions a <c>config.json</c> states (null when it is not one or has no layer count).</summary>
    internal static ModelDimensions? DimensionsOf(string json)
    {
        try
        {
            using var document = JsonDocument.Parse(json);
            var root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                return null;
            }

            foreach (var name in s_nested)
            {
                if (root.TryGetProperty(name, out var nested) && nested.ValueKind == JsonValueKind.Object && Int(nested, "num_hidden_layers") is not null)
                {
                    root = nested;
                    break;
                }
            }

            int? layers = Int(root, "num_hidden_layers", "n_layer", "num_layers");
            if (layers is null)
            {
                return null;
            }

            int? heads = Int(root, "num_attention_heads", "n_head");
            int? latent = Int(root, "kv_lora_rank");
            return new ModelDimensions(layers, heads, Int(root, "num_key_value_heads", "num_kv_heads") ?? heads, Int(root, "hidden_size", "n_embd", "d_model"),
                Int(root, "head_dim"), null, Int(root, "max_position_embeddings", "n_positions"), Int(root, "vocab_size"), latent,
                latent is > 0 ? Int(root, "qk_rope_head_dim") : null);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static int? Int(JsonElement element, params string[] names)
    {
        foreach (var name in names)
        {
            if (element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out int number) && number > 0)
            {
                return number;
            }
        }

        return null;
    }

    /// <summary>The text of the file named <paramref name="name"/> (or ending in <c>/</c><paramref name="name"/>, the shortest such path), or null.</summary>
    private static string? Text(IReadOnlyDictionary<string, ReadOnlyMemory<byte>> files, string name)
    {
        var match = files.Where(file => file.Key == name || file.Key.EndsWith("/" + name, StringComparison.Ordinal)).OrderBy(file => file.Key.Length).FirstOrDefault();
        return match.Key is null ? null : Encoding.UTF8.GetString(match.Value.Span);
    }
}
