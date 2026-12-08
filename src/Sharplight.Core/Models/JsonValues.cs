using System.Text.Json;

namespace Sharplight.Models;

/// <summary>
/// Reflection-free conversion of JSON configuration values (<see cref="ModelComponent.Config"/>) to CLR scalars, and the lenient typed
/// property reads every importer uses on configuration files (one copy instead of a private <c>Int</c> / <c>Float</c> / <c>String</c> per file).
/// </summary>
internal static class JsonValues
{
    /// <summary>Converts a JSON value to <typeparamref name="T"/> (string, bool, int, long, float, double, or <see cref="JsonElement"/>).</summary>
    /// <exception cref="FormatException">The value cannot be converted.</exception>
    public static T Convert<T>(JsonElement value)
    {
        object converted = typeof(T) switch
        {
            var t when t == typeof(JsonElement) => value,
            var t when t == typeof(string) => value.ValueKind == JsonValueKind.String ? value.GetString()! : value.GetRawText(),
            var t when t == typeof(bool) => value.ValueKind switch
            {
                JsonValueKind.True => true,
                JsonValueKind.False => false,
                _ => throw Mismatch(value, typeof(T)),
            },
            var t when t == typeof(int) => value.ValueKind == JsonValueKind.Number ? value.GetInt32() : throw Mismatch(value, typeof(T)),
            var t when t == typeof(long) => value.ValueKind == JsonValueKind.Number ? value.GetInt64() : throw Mismatch(value, typeof(T)),
            var t when t == typeof(float) => value.ValueKind == JsonValueKind.Number ? value.GetSingle() : throw Mismatch(value, typeof(T)),
            var t when t == typeof(double) => value.ValueKind == JsonValueKind.Number ? value.GetDouble() : throw Mismatch(value, typeof(T)),
            _ => throw new FormatException($"Configuration values cannot be read as {typeof(T).Name}."),
        };
        return (T)converted;
    }

    /// <summary>Parses the JSON file at <paramref name="path"/> (a UTF-8 byte order mark is skipped) and returns a detached copy of its root element.</summary>
    /// <param name="path">The file.</param>
    public static JsonElement ReadFile(string path)
    {
        using var stream = File.OpenRead(path);
        using var document = JsonDocument.Parse(stream);
        return document.RootElement.Clone();
    }

    /// <summary>
    /// Lenient typed reads of configuration objects (<c>config.json</c>, <c>preprocessor_config.json</c>, ...): a property that is absent,
    /// JSON null or of another kind, and an element that is not an object (including <c>default</c>), all give the fallback (or null).
    /// </summary>
    extension(JsonElement element)
    {
        /// <summary>The property <paramref name="key"/> when the element is an object that has it (JSON null included), else null.</summary>
        public JsonElement? Property(string key)
            => element.ValueKind == JsonValueKind.Object && element.TryGetProperty(key, out var value) ? value : null;

        /// <summary>An integer property (<see cref="JsonElement.GetInt32"/>), or <paramref name="fallback"/>.</summary>
        public int Int(string key, int fallback) => element.IntOrNull(key) ?? fallback;

        /// <summary>An integer property (<see cref="JsonElement.GetInt32"/>), or null when absent or not a number.</summary>
        public int? IntOrNull(string key) => element.Property(key) is { ValueKind: JsonValueKind.Number } v ? v.GetInt32() : null;

        /// <summary>A number property read as single precision (<see cref="JsonElement.GetSingle"/>), or <paramref name="fallback"/>.</summary>
        public float Float(string key, float fallback) => element.Property(key) is { ValueKind: JsonValueKind.Number } v ? v.GetSingle() : fallback;

        /// <summary>A number property (<see cref="JsonElement.GetDouble"/>), or <paramref name="fallback"/>.</summary>
        public double Double(string key, double fallback) => element.DoubleOrNull(key) ?? fallback;

        /// <summary>A number property (<see cref="JsonElement.GetDouble"/>), or null when absent or not a number.</summary>
        public double? DoubleOrNull(string key) => element.Property(key) is { ValueKind: JsonValueKind.Number } v ? v.GetDouble() : null;

        /// <summary>A boolean property, or <paramref name="fallback"/>.</summary>
        public bool Bool(string key, bool fallback) => element.BoolOrNull(key) ?? fallback;

        /// <summary>A boolean property, or null when absent or not a boolean.</summary>
        public bool? BoolOrNull(string key) => element.Property(key)?.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            _ => null,
        };

        /// <summary>Whether <paramref name="key"/> exists and is the JSON literal <c>true</c>.</summary>
        public bool IsTrue(string key) => element.Property(key)?.ValueKind == JsonValueKind.True;

        /// <summary>A string property, or <paramref name="fallback"/>.</summary>
        public string String(string key, string fallback) => element.StringOrNull(key) ?? fallback;

        /// <summary>A string property, or null when absent or not a string.</summary>
        public string? StringOrNull(string key) => element.Property(key) is { ValueKind: JsonValueKind.String } v ? v.GetString() : null;

        /// <summary>The element's <c>type</c> property as a string; empty when absent.</summary>
        public string TypeName() => element.TryGetProperty("type", out var type) ? type.GetString() ?? "" : "";

        /// <summary>The elements of an array property, or an empty array when absent or not an array.</summary>
        public JsonElement[] ArrayOrEmpty(string key)
            => element.Property(key) is { ValueKind: JsonValueKind.Array } v ? [.. v.EnumerateArray()] : [];

        /// <summary>A number array property read as single precision (<see cref="JsonElement.GetSingle"/>), or null when absent or not an array.</summary>
        public float[]? FloatsOrNull(string key)
            => element.Property(key) is { ValueKind: JsonValueKind.Array } v ? [.. v.EnumerateArray().Select(x => x.GetSingle())] : null;

        /// <summary>An integer array property.</summary>
        /// <exception cref="InvalidDataException">The property is missing or not an array.</exception>
        public int[] Ints(string key)
            => element.Property(key) is { ValueKind: JsonValueKind.Array } v
                ? [.. v.EnumerateArray().Select(e => e.GetInt32())]
                : throw new InvalidDataException($"The configuration has no '{key}' list.");

        /// <summary>An integer array property, or null when it is missing or not an array.</summary>
        public int[]? IntsOrNull(string key)
            => element.Property(key) is { ValueKind: JsonValueKind.Array } v ? [.. v.EnumerateArray().Select(e => e.GetInt32())] : null;

        /// <summary>A string array property.</summary>
        /// <exception cref="InvalidDataException">The property is missing or not an array.</exception>
        public string[] Strings(string key)
            => element.Property(key) is { ValueKind: JsonValueKind.Array } v
                ? [.. v.EnumerateArray().Select(e => e.GetString()!)]
                : throw new InvalidDataException($"The configuration has no '{key}' list.");

        /// <summary>A property that is either one integer for all <paramref name="count"/> levels or a list of them.</summary>
        public int[] IntOrList(string key, int fallback, int count)
            => element.Property(key) is { ValueKind: JsonValueKind.Array } v
                ? [.. v.EnumerateArray().Select(e => e.GetInt32())]
                : [.. Enumerable.Repeat(element.Int(key, fallback), count)];
    }

    private static FormatException Mismatch(JsonElement value, Type type)
        => new($"The configuration value {value.GetRawText()} is not a {type.Name}.");
}
