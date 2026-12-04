using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Embeddings;
using Sharplight.Hosting.Loaders;
using Sharplight.Imaging;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Vision;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Sparse (SPLADE) and multi-vector (ColBERT) embeddings on <c>/v1/embeddings</c> and <c>/v1/multi-vector</c>, and a ColBERT model on
/// <c>/v1/rerank</c>: registered directly next to a dense embedder, and as models of the server's host.
/// </summary>
public sealed class RetrievalKindsApiTests : IAsyncLifetime
{
    private readonly FakeEmbedder _dense = new();
    private readonly FakeSparseEmbedder _sparse = new();
    private readonly FakeMultiVectorEmbedder _colbert = new();
    private readonly FakeVisualDocumentEmbedder _colpali = new();
    private readonly FakeVisualDocumentEmbedder _hostColpali = new();
    private readonly FakeSparseEmbedder _hostSparse = new();
    private readonly FakeMultiVectorEmbedder _hostColbert = new();
    private ModelHost _host = null!;
    private WebApplication _app = null!;
    private HttpClient _client = null!;

    public async ValueTask InitializeAsync()
    {
        _host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        var b = WebApplication.CreateBuilder();
        b.WebHost.UseTestServer();
        b.Logging.ClearProviders();
        b.Services.AddImageCodecs().AddSharplightServer(_host, options => options.ServeHostModels = true);
        b.Services.AddSharplightTextEmbedder(_dense).AddSharplightSparseEmbedder(_sparse).AddSharplightMultiVectorEmbedder(_colbert)
            .AddSharplightMultiVectorEmbedder(_colpali).AddSharplightTextReranker(_colbert, "colbert-rerank");
        _app = b.Build();
        _app.UseSharplightServer();
        _app.MapSharplightServer();
        await _app.StartAsync();
        _client = _app.GetTestClient();
        Register("host-splade", HostedModelKind.Embedding, _hostSparse);
        Register("host-colbert", HostedModelKind.Embedding, _hostColbert);
        Register("host-colpali", HostedModelKind.Embedding, _hostColpali);
        Register("host-colbert-rerank", HostedModelKind.Reranker, _hostColbert);
    }

    public async ValueTask DisposeAsync()
    {
        _client.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        _host.Dispose();
    }

    private void Register(string name, HostedModelKind kind, Sharplight.Tasks.ITaskClient client)
        => _host.Register(new ModelRegistration { Name = name, Loader = new FakeTaskLoader(kind, () => new TaskClientInstance([client], 0, kind, ownsClients: false)) });

    private async Task<(HttpStatusCode, JsonElement)> Post(string path, string json)
    {
        using var r = await _client.PostAsync(path, new StringContent(json, Encoding.UTF8, "application/json"), TestContext.Current.CancellationToken);
        return (r.StatusCode, JsonDocument.Parse(await r.Content.ReadAsStringAsync(TestContext.Current.CancellationToken)).RootElement.Clone());
    }

    [Theory]
    [InlineData("fake-splade")]
    [InlineData("host-splade")]
    public async Task SparseEmbeddingsAreIndicesAndValues(string model)
    {
        var (s, body) = await Post("/v1/embeddings", $$"""{"model":"{{model}}","input":["abca","b"],"return_tokens":true}""");
        Assert.Equal(HttpStatusCode.OK, s);
        Assert.Equal(model, body.GetProperty("model").GetString());
        var first = body.GetProperty("data")[0];
        Assert.Equal("embedding", first.GetProperty("object").GetString());
        var embedding = first.GetProperty("embedding");
        Assert.Equal([97, 98, 99], embedding.GetProperty("indices").EnumerateArray().Select(e => e.GetInt32()));
        Assert.Equal([2f, 1f, 1f], embedding.GetProperty("values").EnumerateArray().Select(e => e.GetSingle()));
        Assert.Equal(["a", "b", "c"], first.GetProperty("tokens").EnumerateArray().Select(e => e.GetString()));
        Assert.Equal(1, body.GetProperty("data")[1].GetProperty("index").GetInt32());
        Assert.Equal(5, body.GetProperty("usage").GetProperty("total_tokens").GetInt32());

        (s, body) = await Post("/v1/embeddings", $$"""{"model":"{{model}}","input":"abca","encoding_format":"sparse","max_entries":1}""");
        Assert.Equal(HttpStatusCode.OK, s);
        var pruned = body.GetProperty("data")[0].GetProperty("embedding");
        Assert.Equal([97], pruned.GetProperty("indices").EnumerateArray().Select(e => e.GetInt32()));
        Assert.False(body.GetProperty("data")[0].TryGetProperty("tokens", out _));
    }

    [Fact]
    public async Task SparseInputTypeSelectsQueries()
    {
        var (s, _) = await Post("/v1/embeddings", """{"model":"fake-splade","input":"a","input_type":"search_query"}""");
        Assert.Equal(HttpStatusCode.OK, s);
        Assert.Equal(EmbeddingInputType.Query, _sparse.Calls[^1].InputType);
        (s, _) = await Post("/v1/embeddings", """{"model":"fake-splade","input":"a"}""");
        Assert.Equal(HttpStatusCode.OK, s);
        Assert.Null(_sparse.Calls[^1].InputType);
        (s, _) = await Post("/v1/embeddings", """{"model":"fake-splade","input":"a","input_type":"classification"}""");
        Assert.Equal(HttpStatusCode.BadRequest, s);
    }

    [Theory]
    [InlineData("""{"model":"fake-splade","input":"a","encoding_format":"float"}""", "encoding_format")]
    [InlineData("""{"model":"fake-splade","input":"a","dimensions":8}""", "dimensions")]
    [InlineData("""{"model":"fake-splade","input":"a","max_entries":0}""", "max_entries")]
    [InlineData("""{"model":"fake-splade","input":[1,2]}""", "input")]
    [InlineData("""{"model":"fake-splade","input":"this text is longer than sixteen characters"}""", null)]
    [InlineData("""{"model":"fake-embed","input":"a","encoding_format":"sparse"}""", "encoding_format")]
    [InlineData("""{"model":"fake-colbert","input":"a","input_type":"classification"}""", "input_type")]
    [InlineData("""{"model":"fake-colbert","input":"a","dimensions":2}""", "dimensions")]
    [InlineData("""{"model":"fake-colbert","input":"a","encoding_format":"sparse"}""", "encoding_format")]
    [InlineData("""{"model":"fake-colbert","input":"a much longer document","truncate":false}""", null)]
    public async Task RejectsWhatTheModelKindCannotDo(string json, string? param)
    {
        var (s, body) = await Post("/v1/embeddings", json);
        Assert.Equal(HttpStatusCode.BadRequest, s);
        Assert.Equal(param, body.GetProperty("error").TryGetProperty("param", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() : null);
    }

    [Theory]
    [InlineData("fake-colbert")]
    [InlineData("host-colbert")]
    public async Task MultiVectorEmbeddingsArePerTokenVectors(string model)
    {
        var (s, body) = await Post("/v1/embeddings", $$"""{"model":"{{model}}","input":["ab"],"input_type":"search_query"}""");
        Assert.Equal(HttpStatusCode.OK, s);
        var vectors = body.GetProperty("data")[0].GetProperty("embedding");
        Assert.Equal(3, vectors.GetArrayLength());   // marker + two characters
        Assert.Equal([0.5f, 0.5f, 0.5f, 0.5f], vectors[0].EnumerateArray().Select(e => e.GetSingle()));
        Assert.Equal([0f, 1f, 0f, 0f], vectors[1].EnumerateArray().Select(e => e.GetSingle()));   // 'a' = 97, 97 % 4 = 1
        Assert.Equal(3, body.GetProperty("usage").GetProperty("total_tokens").GetInt32());

        // Documents by default, cut to the document length unless truncate is false.
        (s, body) = await Post("/v1/embeddings", $$"""{"model":"{{model}}","input":"a much longer document","encoding_format":"base64"}""");
        Assert.Equal(HttpStatusCode.OK, s);
        vectors = body.GetProperty("data")[0].GetProperty("embedding");
        Assert.Equal(12, vectors.GetArrayLength());
        var bytes = Convert.FromBase64String(vectors[0].GetString()!);
        var floats = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, floats, 0, bytes.Length);
        Assert.Equal([0f, 1f, 0f, 0f], floats);
    }

    [Fact]
    public async Task JinaMultiVectorRoute()
    {
        var (s, body) = await Post("/v1/multi-vector", """{"model":"fake-colbert","input":["ab","c"],"input_type":"document","embedding_type":"float"}""");
        Assert.Equal(HttpStatusCode.OK, s);
        var item = body.GetProperty("data")[1];
        Assert.Equal("embeddings", item.GetProperty("object").GetString());
        Assert.Equal(1, item.GetProperty("embeddings").GetArrayLength());
        Assert.False(_colbert.Calls[^1].Query);

        // Without a model name the route takes the multi-vector model, not the default (dense) embedder.
        (s, body) = await Post("/v1/multi-vector", """{"input":"ab","input_type":"query"}""");
        Assert.Equal(HttpStatusCode.OK, s);
        Assert.Equal("fake-colbert", body.GetProperty("model").GetString());
        Assert.True(_colbert.Calls[^1].Query);

        (s, _) = await Post("/v1/multi-vector", """{"model":"fake-embed","input":"ab"}""");
        Assert.Equal(HttpStatusCode.NotFound, s);
    }

    /// <summary>A PNG (base64) whose pixels are (<paramref name="red"/>, 7, 0).</summary>
    private static string Png(int width, int height, byte red)
        => Convert.ToBase64String(PngCodec.Encode(new RgbImage(width, height, Enumerable.Repeat<byte[]>([red, 7, 0], width * height).SelectMany(pixel => pixel).ToArray())).ToArray());

    [Theory]
    [InlineData("/v1/embeddings", "fake-colpali", "embedding")]
    [InlineData("/v1/embeddings", "host-colpali", "embedding")]
    [InlineData("/v1/multi-vector", "fake-colpali", "embeddings")]
    [InlineData("/v1/multi-vector", "host-colpali", "embeddings")]
    public async Task VisualModelsEmbedPageImages(string path, string model, string field)
    {
        // Images (data URL and bare base64) and texts mixed, answered in request order.
        var (s, body) = await Post(path, $$"""
            {"model":"{{model}}","input":[{"image":"data:image/png;base64,{{Png(2, 3, 5)}}"},"ab",{"text":"c"},{"image":"{{Png(4, 1, 9)}}"}],"input_type":"document"}
            """);
        Assert.Equal(HttpStatusCode.OK, s);
        var data = body.GetProperty("data");
        Assert.Equal([3, 2, 1, 1], data.EnumerateArray().Select(item => item.GetProperty(field).GetArrayLength()));
        Assert.Equal([0, 1, 2, 3], data.EnumerateArray().Select(item => item.GetProperty("index").GetInt32()));
        Assert.Equal([2f, 3f, 5f, 7f], data[0].GetProperty(field)[2].EnumerateArray().Select(e => e.GetSingle()));
        Assert.Equal([0f, 1f, 0f, 0f], data[1].GetProperty(field)[0].EnumerateArray().Select(e => e.GetSingle()));
        Assert.Equal([4f, 1f, 9f, 7f], data[3].GetProperty(field)[0].EnumerateArray().Select(e => e.GetSingle()));
        Assert.Equal(7, body.GetProperty("usage").GetProperty("total_tokens").GetInt32());

        // A single image, base64 vectors.
        (s, body) = await Post(path, $$"""{"model":"{{model}}","input":{"image":"{{Png(1, 1, 3)}}"},"encoding_format":"base64"}""");
        Assert.Equal(HttpStatusCode.OK, s);
        Assert.Equal(16, Convert.FromBase64String(body.GetProperty("data")[0].GetProperty(field)[0].GetString()!).Length);

        // Queries are text.
        (s, body) = await Post(path, $$"""{"model":"{{model}}","input":[{"text":"ab"}],"input_type":"query"}""");
        Assert.Equal(HttpStatusCode.OK, s);
        Assert.Equal(3, body.GetProperty("data")[0].GetProperty(field).GetArrayLength());
    }

    [Theory]
    [InlineData("fake-embed")]
    [InlineData("fake-splade")]
    [InlineData("fake-colbert")]
    [InlineData("host-splade")]
    [InlineData("host-colbert")]
    public async Task OtherModelsRefuseImages(string model)
    {
        foreach (string input in new[] { $$"""{"image":"{{Png(1, 1, 1)}}"}""", $$"""["a",{"image":"{{Png(1, 1, 1)}}"}]""" })
        {
            var (s, body) = await Post("/v1/embeddings", $$"""{"model":"{{model}}","input":{{input}}}""");
            Assert.Equal(HttpStatusCode.BadRequest, s);
            Assert.Equal("input", body.GetProperty("error").GetProperty("param").GetString());
            Assert.Contains("image", body.GetProperty("error").GetProperty("message").GetString());
        }
    }

    [Theory]
    [InlineData("""[{"image":"https://example.com/page.png"}]""", "not fetched")]
    [InlineData("""[{"image":"not base64!"}]""", "base64")]
    [InlineData("""[{"image":"data:image/png;base64"}]""", "data URL")]
    [InlineData("""[{"image":"AAECAwQFBgc="}]""", "input[0] could not be decoded")]
    [InlineData("""[{"image":""}]""", "could not be decoded")]
    [InlineData("""[{"image":"AAAA","text":"both"}]""", "must be")]
    [InlineData("""[{"caption":"neither"}]""", "must be")]
    [InlineData("""[]""", "empty")]
    [InlineData("""[1,2]""", "Token-id")]
    public async Task RefusesMalformedImageInputs(string input, string message)
    {
        var (s, body) = await Post("/v1/multi-vector", $$"""{"model":"fake-colpali","input":{{input}}}""");
        Assert.Equal(HttpStatusCode.BadRequest, s);
        Assert.Contains(message, body.GetProperty("error").GetProperty("message").GetString());
    }

    [Fact]
    public async Task ImagesAreDocuments_AndLimitsApply()
    {
        var (s, body) = await Post("/v1/multi-vector", $$"""{"model":"fake-colpali","input":[{"image":"{{Png(1, 1, 1)}}"}],"input_type":"query"}""");
        Assert.Equal(HttpStatusCode.BadRequest, s);
        Assert.Equal("input_type", body.GetProperty("error").GetProperty("param").GetString());

        var models = _app.Services.GetRequiredService<RetrievalApiOptions>();
        models.MaxImagePixels = 8;
        models.MaxImageInputs = 4;

        // Groups of at most 8 decoded pixels: 6 + 2, then 6.
        string images = string.Join(',', new[] { Png(2, 3, 1), Png(2, 1, 2), Png(3, 2, 3) }.Select(png => $$"""{"image":"{{png}}"}"""));
        (s, body) = await Post("/v1/multi-vector", $$"""{"model":"fake-colpali","input":[{{images}}]}""");
        Assert.Equal(HttpStatusCode.OK, s);
        Assert.Equal([2, 1], _colpali.ImageCalls);
        Assert.Equal([1f, 2f, 3f], body.GetProperty("data").EnumerateArray().Select(item => item.GetProperty("embeddings")[0][2].GetSingle()));

        (s, body) = await Post("/v1/multi-vector", $$"""{"model":"fake-colpali","input":[{"image":"{{Png(3, 3, 1)}}"}]}""");
        Assert.Equal(HttpStatusCode.BadRequest, s);
        Assert.Contains("limit", body.GetProperty("error").GetProperty("message").GetString());
        (s, _) = await Post("/v1/multi-vector", $$"""{"model":"fake-colpali","input":[{{images}},{{images}}]}""");
        Assert.Equal(HttpStatusCode.BadRequest, s);
    }

    [Theory]
    [InlineData("colbert-rerank")]
    [InlineData("host-colbert-rerank")]
    public async Task ColbertReranksByMaxSim(string model)
    {
        var (s, body) = await Post("/v1/rerank", $$"""{"model":"{{model}}","query":"aa","documents":["bbbb","aaaa","abab"]}""");
        Assert.Equal(HttpStatusCode.OK, s);
        var results = body.GetProperty("results");
        Assert.Equal(3, results.GetArrayLength());
        Assert.Equal(2.5f, results[0].GetProperty("relevance_score").GetSingle());   // marker 0.5 + 1 + 1
        Assert.NotEqual(0, results[0].GetProperty("index").GetInt32());
    }

    [Fact]
    public async Task DenseEmbeddingsStillWork()
    {
        var (s, body) = await Post("/v1/embeddings", """{"input":"hello"}""");
        Assert.Equal(HttpStatusCode.OK, s);
        Assert.Equal("fake-embed", body.GetProperty("model").GetString());
        Assert.Equal(8, body.GetProperty("data")[0].GetProperty("embedding").GetArrayLength());
    }
}
