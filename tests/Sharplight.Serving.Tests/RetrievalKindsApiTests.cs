using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;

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
        b.Services.AddSharplightServer(_host, options => options.ServeHostModels = true);
        b.Services.AddSharplightEmbeddings(_dense).AddSharplightSparseEmbeddings(_sparse).AddSharplightMultiVectorEmbeddings(_colbert)
            .AddSharplightReranker(_colbert, "colbert-rerank");
        _app = b.Build();
        _app.UseSharplightServer();
        _app.MapSharplightServer();
        await _app.StartAsync();
        _client = _app.GetTestClient();
        Register("host-splade", ModelKind.Embedding, _hostSparse);
        Register("host-colbert", ModelKind.Embedding, _hostColbert);
        Register("host-colbert-rerank", ModelKind.Reranker, _hostColbert);
    }

    public async ValueTask DisposeAsync()
    {
        _client.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        _host.Dispose();
    }

    private void Register(string name, ModelKind kind, Sharplight.Tasks.ITaskClient client)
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
        Assert.True(_sparse.Calls[^1].Query);
        (s, _) = await Post("/v1/embeddings", """{"model":"fake-splade","input":"a"}""");
        Assert.Equal(HttpStatusCode.OK, s);
        Assert.False(_sparse.Calls[^1].Query);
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
