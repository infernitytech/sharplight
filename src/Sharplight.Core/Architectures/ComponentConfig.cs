using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Sharplight.Architectures;

/// <summary>Builds the JSON configuration values of <see cref="Sharplight.Models.ModelComponent.Config"/> from plain values.</summary>
internal static class ComponentConfig
{
    /// <summary>The configuration for the given entries (numbers, booleans and strings).</summary>
    /// <param name="entries">Key and value pairs.</param>
    public static IReadOnlyDictionary<string, JsonElement> Of(params (string Key, object Value)[] entries)
    {
        var config = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        foreach (var (key, value) in entries)
        {
            using var stream = new MemoryStream();
            using (var writer = new Utf8JsonWriter(stream))
            {
                switch (value)
                {
                    case string text:
                        writer.WriteStringValue(text);
                        break;
                    case bool flag:
                        writer.WriteBooleanValue(flag);
                        break;
                    case float number:
                        writer.WriteNumberValue(number);
                        break;
                    case double number:
                        writer.WriteNumberValue(number);
                        break;
                    case IConvertible number:
                        writer.WriteNumberValue(number.ToInt64(CultureInfo.InvariantCulture));
                        break;
                    default:
                        throw new ArgumentException($"Unsupported configuration value type {value.GetType()} for '{key}'.");
                }
            }

            using var document = JsonDocument.Parse(stream.ToArray());
            config[key] = document.RootElement.Clone();
        }

        return config;
    }

    /// <summary>A JSON tree (e.g. a parsed image processor configuration) as a configuration value.</summary>
    /// <param name="value">The tree.</param>
    public static JsonElement Element(JsonNode? value) => JsonSerializer.SerializeToElement(value, ComponentConfigJsonContext.Default.JsonNode);

    /// <summary>A string array (e.g. class labels) as a configuration value.</summary>
    /// <param name="value">The strings.</param>
    public static JsonElement Element(string[] value) => JsonSerializer.SerializeToElement(value, ComponentConfigJsonContext.Default.StringArray);

    /// <summary>A string as a configuration value.</summary>
    /// <param name="value">The string.</param>
    public static JsonElement Element(string value) => JsonSerializer.SerializeToElement(value, ComponentConfigJsonContext.Default.String);

    /// <summary>An integer as a configuration value.</summary>
    /// <param name="value">The integer.</param>
    public static JsonElement Element(int value) => JsonSerializer.SerializeToElement(value, ComponentConfigJsonContext.Default.Int32);
}
