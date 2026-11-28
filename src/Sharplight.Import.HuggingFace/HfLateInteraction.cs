using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Late-interaction (ColBERT) retrieval models → the canonical <c>late_interaction.*</c> keys, per-token output (pooling "none") and
/// L2-normalized vectors. Two layouts:
/// <list type="bullet">
/// <item>Stanford ColBERT checkpoints (<c>colbert-ir/colbertv2.0</c>, <c>answerdotai/answerai-colbert-small-v1</c>): <c>architectures</c>
/// <c>HF_ColBERT</c>, settings in <c>artifact.metadata</c> (<c>query_maxlen</c>, <c>doc_maxlen</c>, <c>attend_to_mask_tokens</c>,
/// <c>mask_punctuation</c>, <c>query_token_id</c> / <c>doc_token_id</c>), projection <c>linear.weight</c> (mapped by the encoder mapping);
/// queries are padded with [MASK] to <c>query_maxlen</c>.</item>
/// <item>PyLate models (<c>lightonai/GTE-ModernColBERT-v1</c>): <c>config_sentence_transformers.json</c> with <c>similarity_fn_name</c>
/// "MaxSim" (<c>query_prefix</c>, <c>document_prefix</c>, <c>query_length</c>, <c>document_length</c>, <c>do_query_expansion</c>,
/// <c>attend_to_expansion_tokens</c>, <c>skiplist_words</c>); the projection is the PyLate Dense module.</item>
/// </list>
/// </summary>
internal static class HfLateInteraction
{
    /// <summary>Python's <c>string.punctuation</c>: Stanford ColBERT's skiplist when <c>mask_punctuation</c> is set.</summary>
    private const string Punctuation = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

    /// <summary>Adds the late-interaction keys when <paramref name="dir"/> holds a ColBERT model.</summary>
    public static void AddTo(IDictionary<string, object> md, string dir, HfConfig config)
    {
        if (config.Architectures.Contains("HF_ColBERT") || File.Exists(Path.Combine(dir, "artifact.metadata")) && File.Exists(Path.Combine(dir, "config.json"))
            && config.Architectures.Any(a => a.Contains("ColBERT", StringComparison.OrdinalIgnoreCase)))
        {
            AddStanford(md, Path.Combine(dir, "artifact.metadata"));
        }
        else if (PyLateConfig(dir) is { } pylate)
        {
            using (pylate)
            {
                AddPyLate(md, pylate.RootElement);
            }
        }
        else
        {
            return;
        }

        md[CanonicalKeys.EmbeddingPooling] = "none";
        md[CanonicalKeys.EmbeddingNormalize] = true;
    }

    private static void AddStanford(IDictionary<string, object> md, string metadata)
    {
        JsonDocument? doc = File.Exists(metadata) ? JsonDocument.Parse(File.ReadAllBytes(metadata)) : null;
        using (doc)
        {
            var root = doc?.RootElement;
            md[CanonicalKeys.LateInteractionQueryMarker] = String(root, "query_token_id") ?? "[unused0]";
            md[CanonicalKeys.LateInteractionDocumentMarker] = String(root, "doc_token_id") ?? "[unused1]";
            md[CanonicalKeys.LateInteractionQueryLength] = Int(root, "query_maxlen") ?? 32;
            md[CanonicalKeys.LateInteractionDocumentLength] = Int(root, "doc_maxlen") ?? 180;
            md[CanonicalKeys.LateInteractionQueryExpansion] = true;
            md[CanonicalKeys.LateInteractionAttendExpansion] = Bool(root, "attend_to_mask_tokens") ?? false;
            if (Bool(root, "mask_punctuation") ?? true)
            {
                md[CanonicalKeys.LateInteractionSkiplist] = Punctuation.Select(c => c.ToString()).ToArray();
            }
        }
    }

    private static void AddPyLate(IDictionary<string, object> md, JsonElement root)
    {
        md[CanonicalKeys.LateInteractionQueryMarker] = String(root, "query_prefix") ?? "[Q] ";
        md[CanonicalKeys.LateInteractionDocumentMarker] = String(root, "document_prefix") ?? "[D] ";
        md[CanonicalKeys.LateInteractionQueryLength] = Int(root, "query_length") ?? 32;
        md[CanonicalKeys.LateInteractionDocumentLength] = Int(root, "document_length") ?? 180;
        md[CanonicalKeys.LateInteractionQueryExpansion] = Bool(root, "do_query_expansion") ?? true;
        md[CanonicalKeys.LateInteractionAttendExpansion] = Bool(root, "attend_to_expansion_tokens") ?? false;
        if (root.TryGetProperty("skiplist_words", out var words) && words.ValueKind == JsonValueKind.Array)
        {
            md[CanonicalKeys.LateInteractionSkiplist] = words.EnumerateArray().Select(w => w.GetString() ?? "").Where(w => w.Length > 0).ToArray();
        }
    }

    /// <summary>The PyLate settings (<c>config_sentence_transformers.json</c> with MaxSim similarity), or null.</summary>
    private static JsonDocument? PyLateConfig(string dir)
    {
        string path = Path.Combine(dir, "config_sentence_transformers.json");
        if (!File.Exists(path))
        {
            return null;
        }

        var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        if (String(doc.RootElement, "similarity_fn_name") == "MaxSim" && doc.RootElement.TryGetProperty("query_prefix", out _))
        {
            return doc;
        }

        doc.Dispose();
        return null;
    }

    private static string? String(JsonElement? e, string key)
        => e is { ValueKind: JsonValueKind.Object } o && o.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static int? Int(JsonElement? e, string key)
        => e is { ValueKind: JsonValueKind.Object } o && o.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;

    private static bool? Bool(JsonElement? e, string key)
        => e is { ValueKind: JsonValueKind.Object } o && o.TryGetProperty(key, out var v) && v.ValueKind is JsonValueKind.True or JsonValueKind.False ? v.GetBoolean() : null;
}
