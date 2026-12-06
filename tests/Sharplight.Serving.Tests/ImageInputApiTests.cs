using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.ImageGeneration;
using Sharplight.Imaging;
using Sharplight.Vision;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The image inputs of <c>/v1/images/generations</c> and <c>/v1/images/edits</c> (image, mask, reference images, control conditions) over fake
/// generators with different capabilities.
/// </summary>
public sealed class ImageInputApiTests
{
    private static async Task<(WebApplication App, HttpClient Client)> Serve(FakeImageGenerator generator)
    {
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSingleton<IImageGenerator>(generator);
        builder.Services.AddSharplightImageGenerator(name: "model");
        var app = builder.Build();
        app.MapSharplightImages();
        await app.StartAsync(TestContext.Current.CancellationToken);
        return (app, app.GetTestClient());
    }

    private static RgbImage Solid(int width, int height, byte value)
    {
        var rgb = new byte[width * height * 3];
        Array.Fill(rgb, value);
        return new RgbImage(width, height, rgb);
    }

    private static string Base64Png(RgbImage image) => Convert.ToBase64String(PngCodec.Encode(image).ToArray());

    private static async Task<(HttpStatusCode Status, JsonElement Body)> Send(HttpClient client, string path, HttpContent content)
    {
        using var response = await client.PostAsync(path, content, TestContext.Current.CancellationToken);
        string text = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        return (response.StatusCode, JsonDocument.Parse(text).RootElement.Clone());
    }

    private static StringContent Json(string json) => new(json, Encoding.UTF8, "application/json");

    [Fact]
    public async Task EditsTakeImageAndAnOpenAiMaskWhoseTransparentPixelsAreRegenerated()
    {
        var generator = new FakeImageGenerator();
        var (app, client) = await Serve(generator);
        await using var _ = app;

        // A 2x1 mask: the left pixel transparent (edit), the right one opaque (keep).
        byte[] mask = PngCodec.EncodeRgba(Solid(2, 1, 0), [0, 255]).ToArray();
        using var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(PngCodec.Encode(Solid(2, 1, 100)).ToArray()), "image", "image.png" },
            { new ByteArrayContent(mask), "mask", "mask.png" },
            { new StringContent("a red door"), "prompt" },
            { new StringContent("0.6"), "strength" },
            { new StringContent("2"), "steps" },
            { new StringContent("true"), "tiny_autoencoder" },
        };
        var (status, body) = await Send(client, "/v1/images/edits", form);
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal(1, body.GetProperty("data").GetArrayLength());

        var (request, options) = Assert.Single(generator.Calls);
        Assert.Equal("a red door", request.Prompt);
        Assert.Equal(100, request.Image!.Rgb.Span[0]);
        Assert.Equal([255, 255, 255, 0, 0, 0], request.Mask!.Rgb.ToArray());
        Assert.Equal(0.6f, request.Strength);
        Assert.Null(request.ReferenceImages);
        Assert.Equal(2, options.Steps);
        Assert.True(options.TinyAutoencoder);
    }

    [Fact]
    public async Task AnImageWithTransparencyAndNoMaskIsItsOwnMask()
    {
        var generator = new FakeImageGenerator();
        var (app, client) = await Serve(generator);
        await using var _ = app;

        using var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(PngCodec.EncodeRgba(Solid(2, 1, 50), [255, 0]).ToArray()), "image", "image.png" },
            { new StringContent("sky"), "prompt" },
        };
        var (status, _) = await Send(client, "/v1/images/edits", form);
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal([0, 0, 0, 255, 255, 255], Assert.Single(generator.Calls).Request.Mask!.Rgb.ToArray());
    }

    [Fact]
    public async Task AnOpaqueMaskRegeneratesItsBrightPixelsOnTheJsonRoute()
    {
        var generator = new FakeImageGenerator();
        var (app, client) = await Serve(generator);
        await using var _ = app;

        var (status, _) = await Send(client, "/v1/images/generations", Json($$"""
            {"prompt":"x","image":"{{Base64Png(Solid(2, 2, 10))}}","mask":"data:image/png;base64,{{Base64Png(Solid(2, 2, 255))}}"}
            """));
        Assert.Equal(HttpStatusCode.OK, status);
        var request = Assert.Single(generator.Calls).Request;
        Assert.Equal(10, request.Image!.Rgb.Span[0]);
        Assert.Equal(255, request.Mask!.Rgb.Span[0]);
    }

    [Fact]
    public async Task EditsOfAnEditingModelPassTheImagesAsReferenceImages()
    {
        var generator = new FakeImageGenerator { Capabilities = new ImageGenerationCapabilities { MaxReferenceImages = 2 } };
        var (app, client) = await Serve(generator);
        await using var _ = app;

        using var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(PngCodec.Encode(Solid(4, 4, 1)).ToArray()), "image[]", "a.png" },
            { new ByteArrayContent(PngCodec.Encode(Solid(4, 4, 2)).ToArray()), "image[]", "b.png" },
            { new StringContent("put the cat on the sofa"), "prompt" },
        };
        var (status, _) = await Send(client, "/v1/images/edits", form);
        Assert.Equal(HttpStatusCode.OK, status);
        var request = Assert.Single(generator.Calls).Request;
        Assert.Null(request.Image);
        Assert.Equal([1, 2], request.ReferenceImages!.Select(r => r.Rgb.Span[0]));

        using var three = new MultipartFormDataContent
        {
            { new ByteArrayContent(PngCodec.Encode(Solid(4, 4, 1)).ToArray()), "image[]", "a.png" },
            { new ByteArrayContent(PngCodec.Encode(Solid(4, 4, 2)).ToArray()), "image[]", "b.png" },
            { new ByteArrayContent(PngCodec.Encode(Solid(4, 4, 3)).ToArray()), "image[]", "c.png" },
            { new StringContent("x"), "prompt" },
        };
        var (refused, body) = await Send(client, "/v1/images/edits", three);
        Assert.Equal(HttpStatusCode.BadRequest, refused);
        Assert.Equal("reference_images", body.GetProperty("error").GetProperty("param").GetString());
    }

    [Fact]
    public async Task ControlsAndTheControlImageShorthandBecomeControlConditions()
    {
        var generator = new FakeImageGenerator
        {
            Capabilities = new ImageGenerationCapabilities { SupportsControl = true, ControlNets = 2 },
        };
        var (app, client) = await Serve(generator);
        await using var _ = app;

        var (status, _) = await Send(client, "/v1/images/generations", Json($$"""
            {"prompt":"x","controls":[{"image":"{{Base64Png(Solid(2, 2, 7))}}","scale":0.5,"mode":3,"start":0.1,"end":0.9,"encoding":"half-byte-range"},
                                      {"image":"{{Base64Png(Solid(2, 2, 8))}}"}]}
            """));
        Assert.Equal(HttpStatusCode.OK, status);
        var controls = generator.Calls[0].Request.Controls!;
        Assert.Equal(2, controls.Count);
        Assert.Equal((7, 0.5f, 3, 0.1f, 0.9f), (controls[0].Image.Rgb.Span[0], controls[0].Scale!.Value, controls[0].Mode!.Value, controls[0].Start!.Value, controls[0].End!.Value));
        Assert.Equal(ControlImageEncoding.HalfByteRange, controls[0].Encoding);
        Assert.Equal(8, controls[1].Image.Rgb.Span[0]);
        Assert.Null(controls[1].Scale);
        Assert.Null(controls[1].Encoding);

        using var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(PngCodec.Encode(Solid(2, 2, 9)).ToArray()), "control_image", "edges.png" },
            { new StringContent("0.8"), "control_scale" },
            { new StringContent("signed"), "control_encoding" },
            { new StringContent("x"), "prompt" },
        };
        var (shorthand, _) = await Send(client, "/v1/images/generations", form);
        Assert.Equal(HttpStatusCode.OK, shorthand);
        var control = Assert.Single(generator.Calls[1].Request.Controls!);
        Assert.Equal((9, 0.8f), (control.Image.Rgb.Span[0], control.Scale!.Value));
        Assert.Equal(ControlImageEncoding.Signed, control.Encoding);
    }

    [Fact]
    public async Task AnInpaintingControlNetTakesImageAndMaskAndRefusesAControlImage()
    {
        var generator = new FakeImageGenerator
        {
            Capabilities = new ImageGenerationCapabilities { SupportsControl = true, ControlNets = 1, SupportsInpaintingControl = true },
        };
        var (app, client) = await Serve(generator);
        await using var _ = app;

        using var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(PngCodec.Encode(Solid(2, 2, 5)).ToArray()), "image", "image.png" },
            { new ByteArrayContent(PngCodec.Encode(Solid(2, 2, 255)).ToArray()), "mask", "mask.png" },
            { new StringContent("a vase"), "prompt" },
            { new StringContent("0.9"), "control_scale" },
            { new StringContent("0.5"), "control_end" },
        };
        var (status, _) = await Send(client, "/v1/images/edits", form);
        Assert.Equal(HttpStatusCode.OK, status);
        var request = Assert.Single(generator.Calls).Request;
        var control = Assert.Single(request.Controls!);
        Assert.Same(request.Image, control.Image);
        Assert.Equal((0.9f, 0.5f), (control.Scale!.Value, control.End!.Value));

        // Without control settings the ControlNet's condition is just the image and mask.
        using var plain = new MultipartFormDataContent
        {
            { new ByteArrayContent(PngCodec.Encode(Solid(2, 2, 5)).ToArray()), "image", "image.png" },
            { new ByteArrayContent(PngCodec.Encode(Solid(2, 2, 255)).ToArray()), "mask", "mask.png" },
            { new StringContent("a vase"), "prompt" },
        };
        Assert.Equal(HttpStatusCode.OK, (await Send(client, "/v1/images/edits", plain)).Status);
        Assert.Null(generator.Calls[1].Request.Controls);

        var (refused, body) = await Send(client, "/v1/images/generations", Json($$"""
            {"prompt":"x","image":"{{Base64Png(Solid(2, 2, 5))}}","control_image":"{{Base64Png(Solid(2, 2, 1))}}"}
            """));
        Assert.Equal(HttpStatusCode.BadRequest, refused);
        Assert.Contains("inpainting ControlNet", body.GetProperty("error").GetProperty("message").GetString());
    }

    [Theory]
    [InlineData("/v1/images/edits", """{"prompt":"x"}""", "image")]
    [InlineData("/v1/images/generations", """{"prompt":"x","control_image":"PNG"}""", "control_image")]
    [InlineData("/v1/images/generations", """{"prompt":"x","reference_images":["PNG"]}""", "reference_images")]
    [InlineData("/v1/images/generations", """{"prompt":"x","mask":"PNG"}""", "mask")]
    [InlineData("/v1/images/generations", """{"prompt":"x","image":"!!"}""", "image")]
    [InlineData("/v1/images/generations", """{"prompt":"x","image":"https://example.com/a.png"}""", "image")]
    [InlineData("/v1/images/generations", """{"prompt":"x","image":"PNG","strength":2}""", "strength")]
    [InlineData("/v1/images/generations", """{"prompt":"x","control_scale":0.5}""", "control_image")]
    [InlineData("/v1/images/generations", """{"prompt":"x","control_image":"PNG","control_encoding":"rgb"}""", "control_encoding")]
    [InlineData("/v1/images/generations", """{"prompt":"x","controls":[{"image":"PNG","encoding":1}]}""", "controls[0].encoding")]
    public async Task RejectsInputsTheModelDoesNotTake(string path, string json, string param)
    {
        var generator = new FakeImageGenerator();
        var (app, client) = await Serve(generator);
        await using var _ = app;

        var (status, body) = await Send(client, path, Json(json.Replace("PNG", Base64Png(Solid(2, 2, 1)), StringComparison.Ordinal)));
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(param, body.GetProperty("error").GetProperty("param").GetString());
        Assert.Empty(generator.Calls);
    }
}
