using System.Text.Json;
using Sharplight.Embeddings;
using Sharplight.Runtime;
using Sharplight.Vision;

namespace Sharplight.AspNetCore;

/// <summary>
/// The <c>input</c> of a multi-vector request in request order: texts (strings or Jina's <c>{"text": ...}</c>) and, for
/// <see cref="IVisualDocumentEmbedder"/> models, page images (<c>{"image": "data URL or base64"}</c>).
/// </summary>
internal sealed class MultiVectorInputs
{
    private const string Shape = "'input' must be a string, an object with a \"text\" or an \"image\" string, or an array of these.";
    private readonly List<Item> _items = [];
    private IImageDecoder? _decoder;

    private MultiVectorInputs()
    {
    }

    private bool HasImages => _items.Any(item => item.Image is not null);

    /// <summary>Reads <c>input</c> for <paramref name="model"/>; the images stay encoded.</summary>
    /// <param name="body">The request body.</param>
    /// <param name="model">The model.</param>
    /// <param name="models">The endpoint's limits.</param>
    /// <param name="query">Whether the inputs are queries.</param>
    /// <param name="decoder">The image decoder (<c>services.AddImageCodecs()</c>), or <see langword="null"/>: image inputs are refused.</param>
    /// <exception cref="ApiException">
    /// The input is malformed, has too many items or has images the model, the request or the host (no image decoder) cannot take (HTTP 400).
    /// </exception>
    public static MultiVectorInputs Parse(JsonElement body, IMultiVectorEmbedder model, RetrievalApiOptions models, bool query, IImageDecoder? decoder)
    {
        var input = body.Get("input") ?? throw ApiException.BadRequest("'input' is required.", "input");
        var inputs = new MultiVectorInputs { _decoder = decoder };
        if (input.ValueKind == JsonValueKind.Array)
        {
            int count = input.GetArrayLength();
            if (count == 0)
            {
                throw ApiException.BadRequest("'input' must not be empty.", "input");
            }

            if (input[0].ValueKind is JsonValueKind.Number or JsonValueKind.Array)
            {
                throw ApiException.BadRequest("Token-id inputs are not supported by multi-vector embedding models; send text.", "input");
            }

            if (count > models.MaxInputs)
            {
                throw ApiException.BadRequest($"'input' has {count} items; at most {models.MaxInputs} are accepted.", "input");
            }

            inputs._items.AddRange(input.EnumerateArray().Select(ParseItem));
        }
        else
        {
            inputs._items.Add(ParseItem(input));
        }

        if (inputs.HasImages)
        {
            if (model is not IVisualDocumentEmbedder)
            {
                throw ApiException.BadRequest("The model takes no image inputs (only visual document models such as ColPali do); send text.", "input");
            }

            if (query)
            {
                throw ApiException.BadRequest("Images are embedded as documents; leave 'input_type' out or send \"document\".", "input_type");
            }

            if (decoder is null)
            {
                throw ApiException.BadRequest(ImageDecoderExtensions.MissingDecoderMessage, "input");
            }

            int images = inputs._items.Count(item => item.Image is not null);
            if (images > models.MaxImageInputs)
            {
                throw ApiException.BadRequest($"'input' has {images} images; at most {models.MaxImageInputs} are accepted.", "input");
            }
        }

        return inputs;
    }

    /// <summary>
    /// Embeds the texts in one call and the images in groups of bounded decoded size; the results are in request order. The decoded images own
    /// pooled pixels (from the decoder, or copies rented from <c>pool</c>, the request's <see cref="ServerBuffers.Pool"/>): each group's go back
    /// once it is embedded, and those decoded but not embedded yet when anything fails (#2714).
    /// </summary>
    /// <exception cref="ApiException">An image cannot be decoded (HTTP 400).</exception>
    public async Task<MultiVectorEmbeddingResult> EmbedAsync(IMultiVectorEmbedder model, RetrievalApiOptions models, MultiVectorEmbeddingOptions options,
        BufferPool pool, CancellationToken cancellationToken)
    {
        var embeddings = new MultiVectorEmbedding[_items.Count];
        var counts = new int[_items.Count];
        var images = new List<RgbImage>();
        // The embeddings own pooled buffers: the combined result disposes them, and a failure part-way returns those embedded so far.
        try
        {
            var texts = Enumerable.Range(0, _items.Count).Where(i => _items[i].Text is not null).ToList();
            if (texts.Count > 0)
            {
                List<string> values = [.. texts.Select(i => _items[i].Text!)];
                Store(texts, await model.EmbedAsync(values, options, cancellationToken).ConfigureAwait(false));
            }

            if (model is IVisualDocumentEmbedder visual)
            {
                // Small files can decode to huge images, so a group holds at most one image limit's worth of pixels.
                var group = new List<int>();
                long pixels = 0;
                for (int i = 0; i < _items.Count; i++)
                {
                    if (_items[i].Image is not { } encoded)
                    {
                        continue;
                    }

                    cancellationToken.ThrowIfCancellationRequested();
                    var image = Decode(_decoder!, encoded, models.MaxImagePixels, pool, i);
                    long size = (long)image.Width * image.Height;
                    if (images.Count > 0 && pixels + size > models.MaxImagePixels)
                    {
                        try
                        {
                            await FlushAsync().ConfigureAwait(false);
                        }
                        catch
                        {
                            image.Dispose();
                            throw;
                        }
                    }

                    group.Add(i);
                    images.Add(image);
                    pixels += size;
                }

                if (images.Count > 0)
                {
                    await FlushAsync().ConfigureAwait(false);
                }

                async Task FlushAsync()
                {
                    try
                    {
                        Store(group, await visual.EmbedImagesAsync(images, cancellationToken).ConfigureAwait(false));
                    }
                    finally
                    {
                        // The embedder is done with the pixels whether it succeeded, failed or was cancelled.
                        DisposeImages();
                    }

                    group.Clear();
                    pixels = 0;
                }
            }
        }
        catch
        {
            DisposeImages();
            foreach (var embedding in embeddings)
            {
                embedding?.Dispose();
            }

            throw;
        }

        return new MultiVectorEmbeddingResult(embeddings, counts);

        void DisposeImages()
        {
            foreach (var image in images)
            {
                image.Dispose();
            }

            images.Clear();
        }

        void Store(List<int> positions, MultiVectorEmbeddingResult result)
        {
            for (int i = 0; i < positions.Count; i++)
            {
                embeddings[positions[i]] = result.Embeddings[i];
                counts[positions[i]] = result.TokenCounts[i];
            }
        }
    }

    private static Item ParseItem(JsonElement item)
    {
        if (item.ValueKind == JsonValueKind.String)
        {
            return new Item(item.GetString(), null);
        }

        if (item.ValueKind == JsonValueKind.Object)
        {
            string? text = item.Str("text"), image = item.Str("image");
            if (text is not null != image is not null)
            {
                return image is null ? new Item(text, null) : new Item(null, ImageBytes(image));
            }
        }

        throw ApiException.BadRequest(Shape, "input");
    }

    private static byte[] ImageBytes(string image)
    {
        if (image.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || image.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
        {
            throw ApiException.BadRequest("Image URLs are not fetched; send the image as a data URL or base64.", "input");
        }

        return OpenAiApi.ParseImageUrl(image.StartsWith("data:", StringComparison.OrdinalIgnoreCase) ? image : "data:," + image)!.Bytes.ToArray();
    }

    private static RgbImage Decode(IImageDecoder decoder, byte[] encoded, long maxPixels, BufferPool pool, int index)
    {
        try
        {
            return decoder.DecodeRgb(encoded, maxPixels, pool);
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            throw ApiException.BadRequest($"The image of input[{index}] could not be decoded: {error.Message}", "input");
        }
    }

    private sealed record Item(string? Text, byte[]? Image);
}
