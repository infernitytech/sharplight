using System.Globalization;
using System.Text.Json;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The <c>config.json</c> of a release for the <c>moshi</c> package (Kyutai's delayed-streams models): <c>LMModel</c>'s keyword arguments (<c>lm_kwargs</c>) plus the
/// entries <c>loaders.CheckpointInfo.from_hf_repo</c> pops (<c>moshi_name</c>, <c>mimi_name</c>, <c>tokenizer_name</c>, <c>model_type</c>, <c>lm_gen_config</c>,
/// <c>stt_config</c>, <c>tts_config</c>, ...). A transformers <c>config.json</c> (with <c>architectures</c>, or without <c>n_q</c> / <c>dep_q</c> / <c>card</c>) is not one.
/// </summary>
internal sealed class MoshiConfig
{
    private readonly JsonElement _root;

    private MoshiConfig(JsonElement root)
    {
        _root = root;
    }

    /// <summary>Reads <paramref name="path"/>, or returns <see langword="null"/> when it is not a moshi-package configuration.</summary>
    /// <param name="path">The <c>config.json</c>.</param>
    public static MoshiConfig? TryRead(string path)
    {
        JsonElement root;
        try
        {
            using var document = JsonDocument.Parse(File.ReadAllText(path));
            root = document.RootElement.Clone();
        }
        catch (JsonException)
        {
            return null;
        }

        if (root.ValueKind != JsonValueKind.Object || root.TryGetProperty("architectures", out _))
        {
            return null;
        }

        foreach (var key in new[] { "n_q", "dep_q", "card", "dim", "text_card" })
        {
            if (!root.TryGetProperty(key, out var v) || v.ValueKind != JsonValueKind.Number)
            {
                return null;
            }
        }

        return new MoshiConfig(root);
    }

    /// <summary>The entry, or <see langword="null"/> when it is missing or JSON null.</summary>
    public JsonElement? Value(string key)
        => _root.TryGetProperty(key, out var v) && v.ValueKind != JsonValueKind.Null ? v : null;

    /// <summary>An integer entry (a whole-valued number).</summary>
    public int? Int(string key)
        => Value(key) is { ValueKind: JsonValueKind.Number } v ? (int)v.GetDouble() : null;

    /// <summary>A number entry.</summary>
    public float? Float(string key)
        => Value(key) switch
        {
            { ValueKind: JsonValueKind.Number } v => (float)v.GetDouble(),
            { ValueKind: JsonValueKind.String } v when float.TryParse(v.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out float f) => f,
            _ => null,
        };

    /// <summary>A boolean entry.</summary>
    public bool? Bool(string key)
        => Value(key) switch
        {
            { ValueKind: JsonValueKind.True } => true,
            { ValueKind: JsonValueKind.False } => false,
            _ => null,
        };

    /// <summary>A string entry.</summary>
    public string? String(string key) => Value(key) is { ValueKind: JsonValueKind.String } v ? v.GetString() : null;

    /// <summary>An array of integers.</summary>
    public int[]? IntArray(string key)
        => Value(key) is { ValueKind: JsonValueKind.Array } v ? [.. v.EnumerateArray().Select(e => (int)e.GetDouble())] : null;

    /// <summary>An array of strings (non-string entries as their JSON text).</summary>
    public string[]? StringArray(string key)
        => Value(key) is { ValueKind: JsonValueKind.Array } v
            ? [.. v.EnumerateArray().Select(e => e.ValueKind == JsonValueKind.String ? e.GetString()! : e.GetRawText())]
            : null;

    /// <summary>The names of an object entry's members (<c>conditioners</c>).</summary>
    public string[] Keys(string key)
        => Value(key) is { ValueKind: JsonValueKind.Object } v ? [.. v.EnumerateObject().Select(p => p.Name)] : [];

    /// <summary>Whether the entry is a non-empty object or array.</summary>
    public bool HasEntries(string key)
        => Value(key) switch
        {
            { ValueKind: JsonValueKind.Object } v => v.EnumerateObject().Any(),
            { ValueKind: JsonValueKind.Array } v => v.GetArrayLength() > 0,
            _ => false,
        };

    /// <summary>A nested object entry (<c>lm_gen_config</c>, <c>stt_config</c>), or <see langword="null"/>.</summary>
    public MoshiConfig? Object(string key) => Value(key) is { ValueKind: JsonValueKind.Object } v ? new MoshiConfig(v) : null;
}
