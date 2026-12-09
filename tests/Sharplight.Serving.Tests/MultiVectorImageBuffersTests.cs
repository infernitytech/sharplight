using System.Net;
using System.Text;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Tests;

namespace Sharplight.Serving.Tests;

/// <summary>
/// #2714: <c>/v1/multi-vector</c> returns the decoded page images' pooled pixels (rented from the request's <see cref="BufferPool"/>) once a group
/// is embedded, when the embedder fails, and when a later image cannot be decoded.
/// </summary>
public sealed class MultiVectorImageBuffersTests
{
    [Fact]
    public async Task DecodedPagesGoBackToThePool()
    {
        var pool = new CountingBufferPool();
        var colpali = new FailingVisualDocumentEmbedder();
        await using var app = await Start(pool, colpali);
        var models = app.Services.GetRequiredService<RetrievalApiOptions>();
        models.MaxImagePixels = 8;
        using var client = app.GetTestClient();

        // Two groups (6 + 2 pixels, then 6), embedded.
        var (status, _) = await Post(client, Images([2, 3], [2, 1], [3, 2]));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal([2, 1], colpali.ImageCalls);
        Assert.Equal(3, pool.Rented);
        Assert.Equal(0, pool.Outstanding);

        // The embedder fails on the first group, flushed after the third image was decoded: the group's pixels and that image's go back.
        colpali.FailAtCall = 1;
        (status, _) = await Post(client, Images([2, 3], [2, 1], [3, 2]));
        Assert.Equal(HttpStatusCode.InternalServerError, status);
        Assert.Equal(6, pool.Rented);
        Assert.Equal(0, pool.Outstanding);

        // The third image cannot be decoded: the two decoded, not yet embedded ones go back.
        colpali.FailAtCall = 0;
        int calls = colpali.ImageCalls.Count;
        (status, _) = await Post(client, Images([1, 1], [1, 2], [0, 0]));
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(calls, colpali.ImageCalls.Count);
        Assert.Equal(8, pool.Rented);
        Assert.Equal(0, pool.Outstanding);
        await app.StopAsync(TestContext.Current.CancellationToken);
    }

    private static async Task<WebApplication> Start(BufferPool pool, FailingVisualDocumentEmbedder colpali)
    {
        var b = WebApplication.CreateBuilder();
        b.WebHost.UseTestServer();
        b.Logging.ClearProviders();
        b.Services.AddSingleton(pool).AddSingleton<IImageDecoder>(new SizeDecoder());
        b.Services.AddSharplightServer(new ModelHost(new ModelHostOptions { ReserveBytes = 0 })).AddSharplightMultiVectorEmbedder(colpali);
        var app = b.Build();
        app.UseSharplightServer();
        app.MapSharplightServer();
        await app.StartAsync(TestContext.Current.CancellationToken);
        return app;
    }

    private static string Images(params byte[][] sizes)
        => $$"""{"model":"fake-colpali","input":[{{string.Join(',', sizes.Select(size => $$"""{"image":"{{Convert.ToBase64String(size)}}"}"""))}}]}""";

    private static async Task<(HttpStatusCode, string)> Post(HttpClient client, string json)
    {
        using var r = await client.PostAsync("/v1/multi-vector", new StringContent(json, Encoding.UTF8, "application/json"), TestContext.Current.CancellationToken);
        return (r.StatusCode, await r.Content.ReadAsStringAsync(TestContext.Current.CancellationToken));
    }
}
