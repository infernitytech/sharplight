using System.Globalization;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization.Metadata;
using Microsoft.Extensions.Configuration;

namespace Sharplight.Hosting;

/// <summary>
/// Turns a configuration section into the JSON form of the hosting options, typed by their JSON metadata (configuration values are strings):
/// numbers and booleans become JSON numbers and booleans where the property has that type, sizes (<c>"2G"</c>), spans (<c>"10m"</c>) and enums
/// stay strings for their converters, <c>0</c>, <c>1</c>, ... children become arrays. Unknown keys are errors, as in the JSON file.
/// </summary>
internal static class HostingConfigurationJson
{
    /// <summary>The JSON of <paramref name="section"/> as a value of the type <paramref name="info"/> describes, or null when it holds nothing.</summary>
    /// <param name="section">The section.</param>
    /// <param name="info">The type's JSON metadata.</param>
    /// <param name="path">The section's path, for messages.</param>
    /// <exception cref="FormatException">A key is not a property of the type.</exception>
    public static JsonNode? ToJson(IConfiguration section, JsonTypeInfo info, string path)
    {
        var children = section.GetChildren().ToList();
        switch (info.Kind)
        {
            case JsonTypeInfoKind.Object:
            {
                var json = new JsonObject();
                foreach (var child in children)
                {
                    var property = info.Properties.FirstOrDefault(p => string.Equals(p.Name, child.Key, StringComparison.OrdinalIgnoreCase))
                        ?? throw new FormatException($"Hosting configuration key '{Join(path, child.Key)}' is unknown (see docs/hosting.md and docs/migration.md).");
                    if (Value(child, Info(property.PropertyType), Join(path, child.Key), property.CustomConverter is not null) is { } value)
                    {
                        json[property.Name] = value;
                    }
                }

                return json;
            }

            case JsonTypeInfoKind.Enumerable:
            {
                var element = Info(info.ElementType!);
                var array = new JsonArray();
                foreach (var child in children.OrderBy(c => int.TryParse(c.Key, NumberStyles.None, CultureInfo.InvariantCulture, out var i) ? i : int.MaxValue))
                {
                    array.Add(Value(child, element, Join(path, child.Key), converted: false));
                }

                return array;
            }

            case JsonTypeInfoKind.Dictionary:
            {
                var element = Info(info.ElementType!);
                var json = new JsonObject();
                foreach (var child in children)
                {
                    json[child.Key] = Value(child, element, Join(path, child.Key), converted: false);
                }

                return json;
            }

            default:
                return null;
        }
    }

    private static JsonNode? Value(IConfigurationSection section, JsonTypeInfo info, string path, bool converted)
    {
        if (info.Kind != JsonTypeInfoKind.None)
        {
            return section.GetChildren().Any() ? ToJson(section, info, path) : string.IsNullOrEmpty(section.Value) ? null : throw new FormatException(
                $"Hosting configuration key '{path}' needs nested keys, not the value '{section.Value}'.");
        }

        if (section.Value is not { } text)
        {
            return null;
        }

        var type = Nullable.GetUnderlyingType(info.Type) ?? info.Type;
        if (text.Length == 0)
        {
            return type == typeof(string) ? JsonValue.Create(text) : null;
        }

        if (type == typeof(bool) && bool.TryParse(text, out var flag))
        {
            return JsonValue.Create(flag);
        }

        // Numbers as numbers, also for a property with its own converter (sizes, spans); "2G", "10m" stay strings for the converter.
        if ((IsNumber(type) || (converted && type != typeof(string))) && !type.IsEnum)
        {
            if (long.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var integer))
            {
                return JsonValue.Create(integer);
            }

            if (double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var number))
            {
                return JsonValue.Create(number);
            }
        }

        return JsonValue.Create(text);
    }

    private static bool IsNumber(Type type)
        => type == typeof(int) || type == typeof(long) || type == typeof(double) || type == typeof(float) || type == typeof(decimal) || type == typeof(short)
            || type == typeof(uint) || type == typeof(ulong);

    private static JsonTypeInfo Info(Type type) => ModelHostingJsonContext.Default.GetTypeInfo(type)
        ?? throw new InvalidOperationException($"The hosting JSON metadata has no {type.Name}.");

    private static string Join(string path, string key) => path.Length == 0 ? key : path + ":" + key;
}
