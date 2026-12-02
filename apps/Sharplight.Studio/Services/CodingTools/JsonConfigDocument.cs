using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Sharplight.Studio.Services.CodingTools;

/// <summary>
/// A JSON settings file; keys are property paths separated by <c>/</c> (<c>env/ANTHROPIC_BASE_URL</c>), values compact JSON. Files with
/// comments are refused rather than rewritten without them.
/// </summary>
internal sealed class JsonConfigDocument : IConfigDocument
{
    private readonly JsonObject _root;

    private JsonConfigDocument(JsonObject root) => _root = root;

    /// <summary>Parses <paramref name="text"/> (empty text is an empty object).</summary>
    /// <param name="text">The file's contents, or null when it does not exist.</param>
    /// <param name="path">The file, for the error message.</param>
    /// <exception cref="CodingToolException">Not a JSON object (or JSON with comments).</exception>
    public static JsonConfigDocument Parse(string? text, string path)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return new JsonConfigDocument([]);
        }

        JsonNode? node;
        try
        {
            node = JsonNode.Parse(text, documentOptions: new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Disallow });
        }
        catch (JsonException error)
        {
            throw new CodingToolException($"{path} is not plain JSON ({error.Message}); comments are not supported. Edit the file by hand or fix it first.", error);
        }

        return node is JsonObject root
            ? new JsonConfigDocument(root)
            : throw new CodingToolException($"{path} does not hold a JSON object.");
    }

    /// <summary>A JSON string literal of <paramref name="value"/>.</summary>
    public static string String(string value) => Raw(JsonValue.Create(value));

    /// <summary>Compact JSON of <paramref name="node"/> (<c>null</c> for a JSON null).</summary>
    public static string Raw(JsonNode? node)
    {
        if (node is null)
        {
            return "null";
        }

        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream, new JsonWriterOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }))
        {
            node.WriteTo(writer);
        }

        return Encoding.UTF8.GetString(stream.ToArray());
    }

    /// <inheritdoc/>
    public string? Get(string key)
    {
        var (parent, name) = Walk(key, create: false);
        return parent is not null && parent.TryGetPropertyValue(name, out var value) ? Raw(value) : null;
    }

    /// <inheritdoc/>
    public void Set(string key, string? raw)
    {
        if (raw is null)
        {
            var (parent, name) = Walk(key, create: false);
            if (parent is null)
            {
                return;
            }

            parent.Remove(name);
            Prune(key);
            return;
        }

        var (target, last) = Walk(key, create: true);
        target![last] = JsonNode.Parse(raw);
    }

    /// <inheritdoc/>
    public bool IsEmpty => _root.Count == 0;

    /// <inheritdoc/>
    public string Text
    {
        get
        {
            using var stream = new MemoryStream();
            using (var writer = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }))
            {
                _root.WriteTo(writer);
            }

            return Encoding.UTF8.GetString(stream.ToArray()) + "\n";
        }
    }

    private (JsonObject? Parent, string Name) Walk(string key, bool create)
    {
        var parts = key.Split('/');
        var current = _root;
        for (var i = 0; i < parts.Length - 1; i++)
        {
            if (current.TryGetPropertyValue(parts[i], out var child) && child is JsonObject next)
            {
                current = next;
            }
            else if (create)
            {
                // A non-object value in the way is replaced; the service recorded the parent's original value when it is a key itself.
                next = [];
                current[parts[i]] = next;
                current = next;
            }
            else
            {
                return (null, parts[^1]);
            }
        }

        return (current, parts[^1]);
    }

    /// <summary>Removes the objects on <paramref name="key"/>'s path that the removal left empty.</summary>
    private void Prune(string key)
    {
        var parts = key.Split('/');
        for (var depth = parts.Length - 1; depth > 0; depth--)
        {
            var (parent, name) = Walk(string.Join('/', parts.Take(depth)), create: false);
            if (parent is null || !parent.TryGetPropertyValue(name, out var node) || node is not JsonObject { Count: 0 })
            {
                return;
            }

            parent.Remove(name);
        }
    }
}
