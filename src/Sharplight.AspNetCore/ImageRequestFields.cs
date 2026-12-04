using System.Globalization;
using System.Text.Json;
using Microsoft.AspNetCore.Http;

namespace Sharplight.AspNetCore;

/// <summary>
/// The fields of an image request, read the same way from a JSON body (images as base64 or data URLs) and from a multipart form (images as
/// file parts or base64 / data URL text fields, numbers and booleans as text, <c>controls</c> as a JSON text field).
/// </summary>
internal sealed class ImageRequestFields : IDisposable
{
    private readonly JsonElement _json;
    private readonly IFormCollection? _form;
    private readonly JsonDocument? _controls;

    private ImageRequestFields(JsonElement json, IFormCollection? form, JsonDocument? controls)
    {
        _json = json;
        _form = form;
        _controls = controls;
    }

    /// <summary>Reads the fields of a JSON body.</summary>
    public static ImageRequestFields FromJson(JsonElement body) => new(body, null, null);

    /// <summary>Reads the fields of a multipart (or URL-encoded) form.</summary>
    /// <exception cref="ApiException">The <c>controls</c> field is not JSON (HTTP 400).</exception>
    public static ImageRequestFields FromForm(IFormCollection form)
    {
        JsonDocument? controls = null;
        if (form["controls"].FirstOrDefault() is { Length: > 0 } text)
        {
            try
            {
                controls = JsonDocument.Parse(text);
            }
            catch (JsonException)
            {
                throw ApiException.BadRequest("'controls' must be a JSON array.", "controls");
            }
        }

        return new ImageRequestFields(default, form, controls);
    }

    /// <summary>Whether the request came as a form.</summary>
    public bool IsForm => _form is not null;

    /// <summary>A text field, or <see langword="null"/> when absent (or empty in a form).</summary>
    public string? Str(string name)
        => _form is null ? _json.Str(name) : _form[name].FirstOrDefault() is { Length: > 0 } s ? s : null;

    /// <summary>An integer field.</summary>
    public int? Int(string name)
        => _form is null ? _json.Int(name)
            : Str(name) is not { } s ? null
            : int.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v
            : throw ApiException.BadRequest($"'{name}' must be an integer.", name);

    /// <summary>A 64-bit integer field.</summary>
    public long? Long(string name)
        => _form is null ? _json.Long(name)
            : Str(name) is not { } s ? null
            : long.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out long v) ? v
            : throw ApiException.BadRequest($"'{name}' must be an integer.", name);

    /// <summary>A numeric field.</summary>
    public float? Float(string name)
        => _form is null ? _json.Float(name)
            : Str(name) is not { } s ? null
            : float.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out float v) ? v
            : throw ApiException.BadRequest($"'{name}' must be a number.", name);

    /// <summary>A boolean field.</summary>
    public bool? Bool(string name)
        => _form is null ? _json.Bool(name)
            : Str(name) is not { } s ? null
            : bool.TryParse(s, out bool v) ? v
            : throw ApiException.BadRequest($"'{name}' must be true or false.", name);

    /// <summary>The <c>controls</c> array (JSON in both forms), or <see langword="null"/> when absent.</summary>
    public JsonElement? Controls
    {
        get
        {
            var controls = _form is null ? _json.Get("controls") : _controls?.RootElement;
            return controls is null or { ValueKind: JsonValueKind.Array } ? controls
                : throw ApiException.BadRequest("'controls' must be an array.", "controls");
        }
    }

    /// <summary>
    /// The encoded images of the fields <paramref name="names"/> (JSON: a base64 / data URL string or an array of them; form: file parts and
    /// base64 / data URL text fields), in order.
    /// </summary>
    public async Task<List<byte[]>> ImagesAsync(CancellationToken cancellationToken, params string[] names)
    {
        var images = new List<byte[]>();
        foreach (string name in names)
        {
            if (_form is null)
            {
                switch (_json.Get(name))
                {
                    case { ValueKind: JsonValueKind.String } one:
                        images.Add(Encoded(one.GetString(), name));
                        break;
                    case { ValueKind: JsonValueKind.Array } many:
                        foreach (var item in many.EnumerateArray())
                        {
                            images.Add(item.ValueKind == JsonValueKind.String ? Encoded(item.GetString(), name)
                                : throw ApiException.BadRequest($"'{name}' must hold base64 or data-URL strings.", name));
                        }

                        break;
                    case null:
                        break;
                    default:
                        throw ApiException.BadRequest($"'{name}' must be a base64 or data-URL string or an array of them.", name);
                }

                continue;
            }

            foreach (var file in _form.Files.GetFiles(name))
            {
                // One exact array per upload (the image decoders take arrays), no growing MemoryStream and copy (#1517).
                await using var stream = file.OpenReadStream();
                var bytes = new byte[file.Length];
                await stream.ReadExactlyAsync(bytes, cancellationToken);
                images.Add(bytes);
            }

            foreach (string? text in _form[name])
            {
                if (text is { Length: > 0 })
                {
                    images.Add(Encoded(text, name));
                }
            }
        }

        return images;
    }

    /// <summary>The bytes of a base64 string or a data URL; remote URLs are not fetched.</summary>
    internal static byte[] Encoded(string? text, string param)
    {
        if (text is null)
        {
            throw ApiException.BadRequest($"'{param}' must be a base64 or data-URL string.", param);
        }

        if (text.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || text.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
        {
            throw ApiException.BadRequest($"'{param}': remote image URLs are not fetched; send the image inline (base64 or a data URL).", param);
        }

        try
        {
            return OpenAiApi.ParseImageUrl(text.StartsWith("data:", StringComparison.OrdinalIgnoreCase) ? text : "data:," + text)!.Bytes.ToArray();
        }
        catch (ApiException ex)
        {
            throw ApiException.BadRequest($"'{param}': {ex.Message}", param);
        }
    }

    public void Dispose() => _controls?.Dispose();
}
