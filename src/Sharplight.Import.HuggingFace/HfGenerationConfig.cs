using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The release's recommended sampling from <c>generation_config.json</c> (<c>temperature</c>, <c>top_k</c>, <c>top_p</c>, <c>min_p</c>,
/// <c>repetition_penalty</c>) as the canonical <c>general.sampling.*</c> keys, as llama.cpp's converter writes them into GGUF files (#1407).
/// A file with <c>do_sample: false</c> recommends greedy decoding through transformers' defaults; its values are not sampling advice and are skipped.
/// </summary>
internal static class HfGenerationConfig
{
    private static readonly (string Json, string Key)[] Fields =
    [
        ("temperature", CanonicalKeys.SamplingTemperature), ("top_k", CanonicalKeys.SamplingTopK), ("top_p", CanonicalKeys.SamplingTopP),
        ("min_p", CanonicalKeys.SamplingMinP), ("repetition_penalty", CanonicalKeys.SamplingRepetitionPenalty),
    ];

    /// <summary>Adds the sampling keys of <c>{dir}/generation_config.json</c> to <paramref name="md"/> (keys already present are kept).</summary>
    /// <param name="md">The canonical metadata being built.</param>
    /// <param name="dir">The checkpoint directory.</param>
    public static void AddSampling(IDictionary<string, object> md, string dir)
    {
        string path = Path.Combine(dir, "generation_config.json");
        if (!File.Exists(path))
        {
            return;
        }

        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { AllowTrailingCommas = true, CommentHandling = JsonCommentHandling.Skip });
        }
        catch (JsonException)
        {
            return;   // a broken generation_config.json does not stop the import; transformers falls back to its defaults too
        }

        using (doc)
        {
            AddSampling(md, doc.RootElement);
        }
    }

    /// <summary>Adds the sampling keys of a parsed <c>generation_config.json</c> to <paramref name="md"/> (keys already present are kept).</summary>
    /// <param name="md">The canonical metadata being built.</param>
    /// <param name="root">The root of <c>generation_config.json</c>.</param>
    public static void AddSampling(IDictionary<string, object> md, JsonElement root)
    {
        if (root.ValueKind != JsonValueKind.Object || (root.TryGetProperty("do_sample", out var sample) && sample.ValueKind == JsonValueKind.False))
        {
            return;
        }

        foreach (var (json, key) in Fields)
        {
            if (root.TryGetProperty(json, out var value) && value.ValueKind == JsonValueKind.Number && value.TryGetDouble(out double v) && double.IsFinite(v))
            {
                object boxed = key == CanonicalKeys.SamplingTopK ? (object)(int)Math.Clamp(v, 0, int.MaxValue) : (float)v;
                md.TryAdd(key, boxed);
            }
        }
    }
}
