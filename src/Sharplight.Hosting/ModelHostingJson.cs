using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization.Metadata;
using Microsoft.Extensions.Configuration;

namespace Sharplight.Hosting;

/// <summary>
/// Reads and writes <see cref="SharplightHostingOptions"/> as JSON (camelCase names, comments and trailing commas allowed; sizes as bytes or
/// <c>"2G"</c>, time spans as seconds or <c>"10m"</c>; unknown keys are errors). See docs/hosting.md for the format. Applications bind the same
/// form from their configuration with <c>services.AddSharplightHosting(IConfiguration)</c>; this class is for tools that read or write a file.
/// </summary>
public static class ModelHostingJson
{
    /// <summary>Parses the JSON form of the options.</summary>
    /// <param name="json">The JSON text.</param>
    /// <returns>The options.</returns>
    /// <exception cref="FormatException">The text is not valid hosting options.</exception>
    public static SharplightHostingOptions Parse(string json)
    {
        ArgumentNullException.ThrowIfNull(json);
        try
        {
            return JsonSerializer.Deserialize(json, ModelHostingJsonContext.Default.SharplightHostingOptions)
                ?? throw new FormatException("The hosting options are empty (null).");
        }
        catch (JsonException error)
        {
            throw new FormatException($"The hosting options are not valid: {error.Message}", error);
        }
    }

    /// <summary>Reads the options from a JSON file.</summary>
    /// <param name="path">The file.</param>
    /// <returns>The options.</returns>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    /// <exception cref="FormatException">The file is not valid hosting options.</exception>
    public static SharplightHostingOptions Load(string path)
    {
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Hosting configuration '{path}' does not exist.", path);
        }

        try
        {
            return Parse(File.ReadAllText(path));
        }
        catch (FormatException error)
        {
            throw new FormatException($"Hosting configuration '{path}': {error.Message}", error);
        }
    }

    /// <summary>Writes the options as indented JSON (the delegates are not part of the JSON form).</summary>
    /// <param name="options">The options.</param>
    /// <returns>The JSON text.</returns>
    public static string Serialize(SharplightHostingOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return JsonSerializer.Serialize(options, ModelHostingJsonContext.Default.SharplightHostingOptions);
    }

    /// <summary>
    /// Copies every JSON-backed setting of <paramref name="source"/> onto <paramref name="target"/>; the delegates of <paramref name="target"/> are
    /// kept. Driven by the JSON metadata, so a new option is copied without a change here.
    /// </summary>
    /// <param name="source">The options read from JSON.</param>
    /// <param name="target">The options to change.</param>
    internal static void CopyTo(SharplightHostingOptions source, SharplightHostingOptions target)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(target);
        var copy = Parse(Serialize(source));
        foreach (var property in ModelHostingJsonContext.Default.SharplightHostingOptions.Properties)
        {
            property.Set?.Invoke(target, property.Get?.Invoke(copy));
        }
    }

    /// <summary>
    /// Applies the keys present in <paramref name="configuration"/> (the JSON form of docs/hosting.md as configuration keys, e.g.
    /// <c>reserve</c>, <c>defaults:contextLength</c>, <c>models:0:name</c>) to <paramref name="target"/>; keys that are not there keep their values,
    /// and a present <c>defaults</c> section changes only the keys it names. Sizes, spans and enums take the same text as in JSON.
    /// </summary>
    /// <param name="configuration">The hosting section.</param>
    /// <param name="target">The options to change.</param>
    /// <exception cref="FormatException">A key is unknown or a value is not valid.</exception>
    internal static void Bind(IConfiguration configuration, SharplightHostingOptions target)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(target);
        var info = ModelHostingJsonContext.Default.SharplightHostingOptions;
        var node = HostingConfigurationJson.ToJson(configuration, info, "");
        if (node is not JsonObject json || json.Count == 0)
        {
            return;
        }

        SharplightHostingOptions source;
        try
        {
            source = json.Deserialize(info) ?? throw new FormatException("The hosting configuration is empty (null).");
        }
        catch (JsonException error)
        {
            throw new FormatException($"The hosting configuration is not valid: {error.Message}", error);
        }

        Populate(json, source, target, info);
    }

    /// <summary>Sets the properties of <paramref name="target"/> named in <paramref name="json"/> from <paramref name="source"/>; nested objects key by key.</summary>
    private static void Populate(JsonObject json, object source, object target, JsonTypeInfo info)
    {
        foreach (var property in info.Properties)
        {
            if (property.Get is null || property.Set is null || !json.TryGetPropertyValue(property.Name, out var value))
            {
                continue;
            }

            var nested = ModelHostingJsonContext.Default.GetTypeInfo(property.PropertyType);
            if (value is JsonObject inner && nested is { Kind: JsonTypeInfoKind.Object } && property.Get(target) is { } existing
                && property.Get(source) is { } read)
            {
                Populate(inner, read, existing, nested);
                continue;
            }

            property.Set(target, property.Get(source));
        }
    }
}
