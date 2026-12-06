using System.Buffers.Binary;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.ImageGeneration;
using Sharplight.Imaging;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Vision;

namespace Sharplight.AspNetCore;

/// <summary>
/// OpenAI-compatible image generation: <c>POST /v1/images/generations</c> with <c>prompt</c>, <c>n</c>, <c>size</c> ("512x512") and
/// <c>response_format</c> <c>b64_json</c> (PNG; <c>url</c> is not supported), plus the extensions <c>negative_prompt</c>,
/// <c>steps</c>, <c>guidance_scale</c>, <c>seed</c>, <c>sampler</c>, <c>image_guidance_scale</c>, <c>aesthetic_score</c>,
/// <c>negative_aesthetic_score</c>, <c>refiner_start</c> and <c>tiny_autoencoder</c>; and <c>POST /v1/images/edits</c>, OpenAI's multipart
/// form with <c>image</c> (or <c>image[]</c>) and <c>mask</c>. Both routes take JSON (images as base64 or data URLs) and multipart forms (images
/// as files) and the image inputs <c>image</c> + <c>mask</c> + <c>strength</c> (image-to-image, inpainting; with an inpainting ControlNet
/// they are its condition), <c>reference_images</c> (editing models) and the control conditions <c>controls</c>
/// (<c>[{"image", "scale", "mode", "start", "end", "encoding"}]</c>) or the shorthand <c>control_image</c> + <c>control_scale</c> /
/// <c>control_mode</c> / <c>control_start</c> / <c>control_end</c> / <c>control_encoding</c> (<c>"signed"</c> or <c>"half-byte-range"</c>,
/// <see cref="ControlImageEncoding"/>). A mask with transparency is read as OpenAI's (transparent: regenerate), otherwise bright pixels
/// are regenerated; on <c>/edits</c> an image with transparency and no mask is its own mask, and without a mask the images of an editing
/// model (FLUX.1 Kontext, FLUX.2) are its reference images. Generators are registered with
/// <c>services.AddSharplightImageGenerator(...)</c>; <c>MapSharplightServer</c> maps the endpoints when one is registered. Requests to one generator
/// run one at a time. <see cref="Describe"/> is the model-info entry of an image generator (<c>/v1/models</c>, <c>/admin/models</c>).
/// </summary>
/// <example>
/// <code>
/// builder.Services.AddImageGenerator(o => { o.ModelPath = "sd15.slm"; o.Devices = [slot]; });
/// builder.Services.AddSharplightImageGenerator(name: "sd15");   // the container's IImageGenerator
/// var app = builder.Build();
/// app.UseSharplightServer();
/// app.MapSharplightServer();   // POST /v1/images/generations with {"model": "sd15", "prompt": "a lighthouse"}
/// </code>
/// </example>
internal static class ImageApi
{
    extension(IEndpointRouteBuilder routes)
    {
        /// <summary>Maps <c>/v1/images/generations</c> and <c>/v1/images/edits</c> for the registered generators (nothing when none are registered).</summary>
        internal IEndpointRouteBuilder MapSharplightImages()
        {
            ArgumentNullException.ThrowIfNull(routes);
            bool host = HostTaskModels.Enabled(routes.ServiceProvider);
            var models = routes.ServiceProvider.GetService<ImageApiOptions>();
            if (models is null && !host)
            {
                return routes;
            }

            models ??= new ImageApiOptions();

            foreach (var pending in routes.ServiceProvider.GetServices<PendingImageGenerator>())
            {
                models.Generators[pending.Name] = routes.ServiceProvider.GetRequiredService<IImageGenerator>();
            }

            if (models.Generators.Count > 0 || host)
            {
                routes.MapPost("/v1/images/generations", http => Handle(http, () => Generate(http, models, edit: false)));
                routes.MapPost("/v1/images/edits", http => Handle(http, () => Generate(http, models, edit: true)));
            }

            return routes;
        }
    }

    /// <summary>
    /// The defaults and capabilities of an image generator as model info (<c>image_generation</c> of <c>/v1/models</c> and
    /// <c>/admin/models</c>): what a client needs to offer only what the model supports.
    /// </summary>
    internal static JsonObject Describe(IImageGenerator generator)
    {
        var d = generator.Defaults;
        var c = generator.Capabilities;
        return new JsonObject
        {
            ["width"] = d.Width,
            ["height"] = d.Height,
            ["steps"] = d.Steps,
            ["guidance_scale"] = d.GuidanceScale,
            ["sampler"] = d.Sampler,
            ["classifier_free_guidance"] = c.SupportsClassifierFreeGuidance,
            ["image_guidance_scale"] = c.SupportsImageGuidance ? d.ImageGuidanceScale : null,
            ["aesthetic_score"] = c.SupportsAestheticScore ? d.AestheticScore : null,
            ["reference_images"] = c.MaxReferenceImages,
            ["controlnet"] = c.SupportsControl,
            ["controlnets"] = c.ControlNets,
            ["control_modes"] = new JsonArray([.. c.ControlModes.Select(m => (JsonNode)m)]),
            ["inpainting_controlnet"] = c.SupportsInpaintingControl,
            ["control_encoding"] = c.SupportsControlImageEncoding,
            ["tiny_autoencoder"] = c.SupportsTinyAutoencoder,
        };
    }

    /// <summary>
    /// <see cref="Describe"/> of the host model <paramref name="name"/> when it is loaded and generates images, otherwise <see langword="null"/>
    /// (models load on first use; an unloaded model's defaults are not known yet).
    /// </summary>
    internal static JsonObject? DescribeHosted(ModelHost? host, string name)
    {
        if (host is null || host.Get(name) is not { Kind: HostedModelKind.TaskModel, State: ModelState.Loaded })
        {
            return null;
        }

        foreach (var (loaded, instance) in host.LoadedInstances())
        {
            if (loaded == name && instance is ITaskClientModel task && task.FindClient<IImageGenerator>() is { } generator)
            {
                return Describe(generator);
            }
        }

        return null;
    }

    private static async Task Handle(HttpContext http, Func<Task> body)
    {
        try
        {
            await body();
        }
        catch (ApiException ex)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException)
        {
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message);
        }
    }

    private static async Task Generate(HttpContext http, ImageApiOptions models, bool edit)
    {
        if (http.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
        {
            limit.MaxRequestBodySize = models.MaxRequestBodyBytes;
        }

        JsonDocument? document = null;
        ImageRequestFields fields;
        if (http.Request.HasFormContentType)
        {
            var form = await http.Request.ReadFormAsync(new FormOptions
            {
                MultipartBodyLengthLimit = models.MaxRequestBodyBytes,
                ValueLengthLimit = (int)Math.Min(models.MaxRequestBodyBytes, int.MaxValue),
            }, http.RequestAborted);
            fields = ImageRequestFields.FromForm(form);
        }
        else
        {
            document = await HttpJson.ReadBodyAsync(http, models.MaxRequestBodyBytes);
            fields = ImageRequestFields.FromJson(document.RootElement);
        }

        try
        {
            await Generate(http, models, fields, edit);
        }
        finally
        {
            fields.Dispose();
            document?.Dispose();
        }
    }

    private static async Task Generate(HttpContext http, ImageApiOptions models, ImageRequestFields body, bool edit)
    {
        string prompt = body.Str("prompt") is { Length: > 0 } p ? p : throw ApiException.BadRequest("'prompt' is required.", "prompt");
        using var leased = await Pick(http, models, body.Str("model"));
        var generator = leased.Client;
        if (body.Str("response_format") is { } format && format != "b64_json")
        {
            throw ApiException.BadRequest("Only response_format \"b64_json\" is supported.", "response_format");
        }

        int count = body.Int("n") ?? 1;
        if (count < 1 || count > models.MaxImages)
        {
            throw ApiException.BadRequest($"'n' must be between 1 and {models.MaxImages}.", "n");
        }

        var (width, height) = ParseSize(body.Str("size"));
        var request = await ParseInputs(http, models, body, generator.Capabilities, prompt, edit);
        var options = new ImageGenerationOptions
        {
            Width = width,
            Height = height,
            Count = count,
            Steps = body.Int("steps"),
            GuidanceScale = body.Float("guidance_scale"),
            ImageGuidanceScale = body.Float("image_guidance_scale"),
            Seed = body.Long("seed"),
            Sampler = body.Str("sampler"),
            AestheticScore = body.Float("aesthetic_score"),
            NegativeAestheticScore = body.Float("negative_aesthetic_score"),
            RefinerStart = body.Float("refiner_start"),
            TinyAutoencoder = body.Bool("tiny_autoencoder") ?? false,
        };
        var gate = models.GateOf(generator);
        await gate.WaitAsync(http.RequestAborted);
        ImageGenerationResult result;
        try
        {
            result = await generator.GenerateAsync(request, options, http.RequestAborted);
        }
        finally
        {
            gate.Release();
        }

        // The images own pooled pixels and the PNG goes into a pooled buffer: both go back once the base64 text exists (#1514).
        using var owned = result;
        var data = new JsonArray();
        foreach (var image in result.Images)
        {
            using var png = PngCodec.Encode(image);
            data.Add((JsonNode)new JsonObject { ["b64_json"] = Convert.ToBase64String(png.Span) });
        }

        await HttpJson.WriteAsync(http, new JsonObject
        {
            ["created"] = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
            ["data"] = data,
            ["seed"] = result.Seed,
        });
    }

    /// <summary>
    /// The request's prompt and image inputs: <c>image</c> + <c>mask</c> (+ <c>strength</c>), <c>reference_images</c>, and the control
    /// conditions (<c>controls</c>, or the shorthand <c>control_image</c> with <c>control_scale</c> / <c>control_mode</c> / <c>control_start</c> /
    /// <c>control_end</c> / <c>control_encoding</c>). On <c>/v1/images/edits</c> (<paramref name="edit"/>) an image is required, and the images of <c>image</c> (or
    /// <c>image[]</c>) are the reference images of an editing model when no mask is given.
    /// </summary>
    private static async Task<ImageGenerationRequest> ParseInputs(HttpContext http, ImageApiOptions models, ImageRequestFields body,
        ImageGenerationCapabilities capabilities, string prompt, bool edit)
    {
        var ct = http.RequestAborted;
        var images = await body.ImagesAsync(ct, "image", "image[]");
        var masks = await body.ImagesAsync(ct, "mask");
        var references = await body.ImagesAsync(ct, "reference_images", "reference_images[]");
        if (edit && images.Count == 0)
        {
            throw ApiException.BadRequest("'image' is required.", "image");
        }

        if (masks.Count > 1)
        {
            throw ApiException.BadRequest("Send at most one 'mask'.", "mask");
        }

        RgbImage? image = null;
        RgbImage? mask = null;
        bool asReferences = edit && masks.Count == 0 && references.Count == 0 && capabilities.MaxReferenceImages > 0;
        if (asReferences)
        {
            references = images;
        }
        else if (images.Count > 1)
        {
            throw ApiException.BadRequest(capabilities.MaxReferenceImages > 0
                ? "Several images are reference images: send them without a mask (or as 'reference_images')."
                : "The model edits one image; send one 'image'.", "image");
        }
        else if (images.Count == 1)
        {
            image = Decode(http, models, images[0], "image", out var transparency);
            if (masks.Count == 0 && edit && transparency is not null)
            {
                // OpenAI: without a mask, the transparent areas of the image are the ones to edit.
                mask = MaskOf(image.Width, image.Height, transparency);
            }
        }

        if (masks.Count == 1)
        {
            if (image is null)
            {
                throw ApiException.BadRequest("A 'mask' needs an 'image'.", "mask");
            }

            var decoded = Decode(http, models, masks[0], "mask", out var transparency);
            mask = transparency is null ? decoded : MaskOf(decoded.Width, decoded.Height, transparency);
        }

        if (references.Count > 0 && references.Count > capabilities.MaxReferenceImages)
        {
            throw ApiException.BadRequest(capabilities.MaxReferenceImages == 0
                ? "The model takes no reference images (it is not an editing model)."
                : $"The model edits at most {capabilities.MaxReferenceImages} reference image(s), got {references.Count}.", "reference_images");
        }

        if (body.Float("strength") is { } strength && (strength < 0 || strength > 1))
        {
            throw ApiException.BadRequest("'strength' must be between 0 and 1.", "strength");
        }

        return new ImageGenerationRequest
        {
            Prompt = prompt,
            NegativePrompt = body.Str("negative_prompt"),
            Image = image,
            Mask = mask,
            Strength = body.Float("strength"),
            ReferenceImages = references.Count == 0 ? null
                : [.. references.Select(r => Decode(http, models, r, asReferences ? "image" : "reference_images", out _))],
            Controls = await ParseControls(http, models, body, capabilities, image),
        };
    }

    private static async Task<IReadOnlyList<ControlCondition>?> ParseControls(HttpContext http, ImageApiOptions models, ImageRequestFields body,
        ImageGenerationCapabilities capabilities, RgbImage? image)
    {
        var controls = new List<ControlCondition>();
        if (body.Controls is { } array)
        {
            int index = 0;
            foreach (var item in array.EnumerateArray())
            {
                string param = $"controls[{index}]";
                if (item.ValueKind != JsonValueKind.Object)
                {
                    throw ApiException.BadRequest($"'{param}' must be an object with an 'image'.", "controls");
                }

                RgbImage controlImage;
                if (item.Str("image") is { } encoded)
                {
                    controlImage = Decode(http, models, ImageRequestFields.Encoded(encoded, "controls"), param, out _);
                }
                else if (capabilities.SupportsInpaintingControl && image is not null)
                {
                    controlImage = image;   // the inpainting ControlNet's condition is the request's image and mask
                }
                else
                {
                    throw ApiException.BadRequest($"'{param}.image' is required.", "controls");
                }

                controls.Add(Condition(controlImage, item.Float("scale"), item.Int("mode", "controls"), item.Float("start"), item.Float("end"),
                    Encoding(item.Get("encoding") is { ValueKind: not (JsonValueKind.String or JsonValueKind.Null) } ? "" : item.Str("encoding"), $"{param}.encoding")));
                index++;
            }
        }

        var shorthand = await body.ImagesAsync(http.RequestAborted, "control_image");
        float? scale = body.Float("control_scale");
        int? mode = body.Int("control_mode");
        float? start = body.Float("control_start");
        float? end = body.Float("control_end");
        var encoding = Encoding(body.Str("control_encoding"), "control_encoding");
        if (shorthand.Count > 0 || scale is not null || mode is not null || start is not null || end is not null || encoding is not null)
        {
            if (controls.Count > 0)
            {
                throw ApiException.BadRequest("Send either 'controls' or 'control_image' (with control_scale / _mode / _start / _end / _encoding), not both.", "controls");
            }

            if (shorthand.Count > 1)
            {
                throw ApiException.BadRequest("Send one 'control_image'; several go into 'controls'.", "control_image");
            }

            if (shorthand.Count == 1)
            {
                controls.Add(Condition(Decode(http, models, shorthand[0], "control_image", out _), scale, mode, start, end, encoding));
            }
            else if (capabilities.SupportsInpaintingControl && image is not null)
            {
                controls.Add(Condition(image, scale, mode, start, end, encoding));
            }
            else
            {
                throw ApiException.BadRequest("'control_image' is required with control_scale / control_mode / control_start / control_end / control_encoding.", "control_image");
            }
        }

        if (controls.Count == 0)
        {
            return null;
        }

        if (!capabilities.SupportsControl)
        {
            throw ApiException.BadRequest("The model has no ControlNet; it takes no control images.", body.Controls is null ? "control_image" : "controls");
        }

        if (capabilities.SupportsInpaintingControl && controls.Any(c => !ReferenceEquals(c.Image, image)))
        {
            throw ApiException.BadRequest("The model's ControlNet is an inpainting ControlNet: it takes 'image' and 'mask', not a control image.", "control_image");
        }

        return controls;
    }

    private static ControlCondition Condition(RgbImage image, float? scale, int? mode, float? start, float? end, ControlImageEncoding? encoding)
        => new(image) { Scale = scale, Mode = mode, Start = start, End = end, Encoding = encoding };

    /// <summary>A control condition's <c>encoding</c>: <c>"signed"</c> (2x − 1) or <c>"half-byte-range"</c> (x · 255 · 0.5 + 0.5).</summary>
    private static ControlImageEncoding? Encoding(string? value, string param) => value switch
    {
        null => null,
        "signed" => ControlImageEncoding.Signed,
        "half-byte-range" => ControlImageEncoding.HalfByteRange,
        _ => throw ApiException.BadRequest($"'{param}' must be \"signed\" or \"half-byte-range\".", param),
    };

    /// <summary>A mask from a PNG's transparency, as OpenAI's <c>/v1/images/edits</c> reads it: transparent pixels (alpha below half) are regenerated.</summary>
    private static RgbImage MaskOf(int width, int height, byte[] alpha)
    {
        var rgb = new byte[width * height * 3];
        for (int i = 0; i < alpha.Length; i++)
        {
            byte value = alpha[i] < 128 ? (byte)255 : (byte)0;
            rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = value;
        }

        return new RgbImage(width, height, rgb);
    }

    /// <summary>
    /// Decodes an input image: PNGs with the engine's own decoder (which keeps the transparency, for masks), every other format with the host's
    /// <see cref="IImageDecoder"/>.
    /// </summary>
    private static RgbImage Decode(HttpContext http, ImageApiOptions models, byte[] encoded, string param, out byte[]? alpha)
    {
        alpha = null;
        try
        {
            if (PngCodec.IsPng(encoded))
            {
                // IHDR (signature, length, type, then width and height big-endian): bound the size before the pixels are allocated.
                if (encoded.Length >= 24 && (long)BinaryPrimitives.ReadInt32BigEndian(encoded.AsSpan(16)) * BinaryPrimitives.ReadInt32BigEndian(encoded.AsSpan(20))
                    is var pixels && pixels > models.MaxInputPixels)
                {
                    throw new InvalidDataException($"{pixels} pixels exceed the limit of {models.MaxInputPixels}.");
                }

                return PngCodec.Decode(encoded, out alpha);
            }

            var decoder = http.RequestServices.GetService<IImageDecoder>()
                          ?? throw ApiException.BadRequest(ImageDecoderExtensions.MissingDecoderMessage + " (PNG needs none.)", param);
            return decoder.DecodeRgb(encoded, models.MaxInputPixels);
        }
        catch (Exception error) when (error is not (OutOfMemoryException or ApiException))
        {
            throw ApiException.BadRequest($"The image of '{param}' could not be decoded: {error.Message}", param);
        }
    }

    private static async Task<Leased> Pick(HttpContext http, ImageApiOptions models, string? requested)
    {
        if (requested is not null && models.Generators.TryGetValue(requested, out var named))
        {
            return new Leased(named, null);
        }

        if (await HostTaskModels.TryAcquireAsync<IImageGenerator>(http, requested, "image generation") is { } hosted)
        {
            return new Leased(hosted.Client, hosted.Lease);
        }

        // A single model answers to any name (clients often hard-code e.g. "dall-e-2").
        if (models.Generators.Count > 0 && (requested is null || models.Generators.Count == 1))
        {
            return new Leased(models.Generators[models.DefaultGenerator ?? models.Generators.Keys.First()], null);
        }

        throw new ApiException(404, "invalid_request_error", $"The image model '{requested}' does not exist (available: {string.Join(", ", models.Generators.Keys)}).",
            "model_not_found", "model");
    }

    private readonly record struct Leased(IImageGenerator Client, IDisposable? Lease) : IDisposable
    {
        public void Dispose() => Lease?.Dispose();
    }

    /// <summary>OpenAI's <c>size</c> ("WIDTHxHEIGHT", or "auto" / absent for the model's native size).</summary>
    private static (int? Width, int? Height) ParseSize(string? size)
    {
        if (size is null or "auto")
        {
            return (null, null);
        }

        var parts = size.Split('x');
        return parts.Length == 2 && int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out int width)
               && int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out int height) && width > 0 && height > 0
            ? (width, height)
            : throw ApiException.BadRequest($"'size' must be WIDTHxHEIGHT, got '{size}'.", "size");
    }
}
