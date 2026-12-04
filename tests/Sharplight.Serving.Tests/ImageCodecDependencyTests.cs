using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Imaging;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Vision;

namespace Sharplight.Serving.Tests;

/// <summary>
/// #1055: Sharplight.AspNetCore and Sharplight.Hosting carry no image codecs; image inputs decode through the registered <see cref="IImageDecoder"/>
/// (<c>services.AddImageCodecs()</c>), and a server without one refuses them with an error naming that registration.
/// </summary>
public sealed class ImageCodecDependencyTests
{
    [Fact]
    public void AspNetCoreAndHostingReferenceNoImageCodecs()
    {
        foreach (var assembly in new[] { typeof(SharplightServerOptions).Assembly, typeof(ModelHost).Assembly })
        {
            var references = assembly.GetReferencedAssemblies().Select(name => name.Name).ToArray();
            Assert.DoesNotContain("StbImageSharp", references);
            Assert.DoesNotContain("Sharplight.ImageCodecs", references);
        }
    }

    [Fact]
    public async Task WithoutAnImageDecoder_ImageInputsAreRefusedWithTheRegistration()
    {
        using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        var colpali = new FakeVisualDocumentEmbedder();
        var b = WebApplication.CreateBuilder();
        b.WebHost.UseTestServer();
        b.Logging.ClearProviders();
        b.Services.AddSharplightServer(host).AddSharplightMultiVectorEmbedder(colpali);
        await using var app = b.Build();
        app.UseSharplightServer();
        app.MapSharplightServer();
        await app.StartAsync(TestContext.Current.CancellationToken);
        Assert.Null(app.Services.GetService<IImageDecoder>());
        using var client = app.GetTestClient();
        string png = Convert.ToBase64String(PngCodec.Encode(new RgbImage(1, 1, new byte[] { 1, 2, 3 })).ToArray());
        using var response = await client.PostAsync("/v1/multi-vector",
            new StringContent($$"""{"model":"fake-colpali","input":[{"image":"{{png}}"}]}""", Encoding.UTF8, "application/json"),
            TestContext.Current.CancellationToken);
        var body = JsonDocument.Parse(await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken)).RootElement;
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("AddImageCodecs()", body.GetProperty("error").GetProperty("message").GetString());
        Assert.Empty(colpali.ImageCalls);
        await app.StopAsync(TestContext.Current.CancellationToken);
    }
}
