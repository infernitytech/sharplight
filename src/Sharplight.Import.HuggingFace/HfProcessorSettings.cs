using System.Text.Json;

namespace Sharplight.Import.HuggingFace;

/// <summary>Arguments of the Hugging Face processors of visual retrievers, as the checkpoint's files override them.</summary>
internal static class HfProcessorSettings
{
    /// <summary>A processor argument: <c>processor_config.json</c>'s, else the sentence-transformers module's <c>processor_kwargs</c> (<c>sentence_bert_config.json</c>); null = the class default.</summary>
    /// <param name="directory">The model directory.</param>
    /// <param name="key">The argument's name.</param>
    public static string? Text(string directory, string key)
    {
        return Read(Path.Combine(directory, "processor_config.json"), root => root)
            ?? Read(Path.Combine(directory, "sentence_bert_config.json"), root => root.TryGetProperty("processor_kwargs", out var kwargs) ? kwargs : default);

        string? Read(string path, Func<JsonElement, JsonElement> select)
        {
            if (!File.Exists(path))
            {
                return null;
            }

            using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
            var settings = doc.RootElement.ValueKind == JsonValueKind.Object ? select(doc.RootElement) : default;
            return settings.ValueKind == JsonValueKind.Object && settings.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
        }
    }
}
