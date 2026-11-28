using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Hosting;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Real ColBERT and SPLADE checkpoints (<c>~/models/hf/colbertv2.0</c>, <c>~/models/hf/splade-cocondenser-ensembledistil</c>, skipped without them)
/// hosted on the CPU through Sharplight.Hosting the way <c>sharplight serve</c> does: <see cref="ModelKind.Embedding"/> models without a task
/// get the client of what they are (multi-vector, sparse), a ColBERT <see cref="ModelKind.Reranker"/> ranks by MaxSim. The HTTP results are
/// compared with the references of Sharplight.Embeddings.Tests (Fixtures/*.json from make_retrieval_reference.py: PyLate, sentence-transformers).
/// </summary>
[Collection("RealModel")]
public sealed class RetrievalKindsRealTests
{
    private static readonly string s_models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf");

    private static JsonElement Reference(string model)
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "Sharplight.slnx")))
        {
            dir = dir.Parent;
        }

        Assert.NotNull(dir);
        string path = Path.Combine(dir.FullName, "tests", "Sharplight.Embeddings.Tests", "Fixtures", model + ".json");
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement.Clone();
    }

    private static async Task<WebApplication> Serve(params HostedModelOptions[] models)
    {
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplight();
        builder.Services.AddSharplightHosting(options =>
        {
            options.Reserve = 0;
            options.Defaults.Device = DeviceSpecifications.Cpu;
            options.Models.AddRange(models);
        });
        builder.Services.AddSharplightServer(options => options.ServeHostModels = true);
        var app = builder.Build();
        app.UseSharplightServer();
        app.MapSharplightServer();
        await app.StartAsync(TestContext.Current.CancellationToken);
        return app;
    }

    private static async Task<JsonElement> Post(HttpClient client, string path, object request)
    {
        var ct = TestContext.Current.CancellationToken;
        using var response = await client.PostAsync(path, new StringContent(JsonSerializer.Serialize(request), Encoding.UTF8, "application/json"), ct);
        string text = await response.Content.ReadAsStringAsync(ct);
        Assert.True(response.StatusCode == HttpStatusCode.OK, text);
        return JsonDocument.Parse(text).RootElement.Clone();
    }

    private static float[][] Vectors(JsonElement item, string field)
        => [.. item.GetProperty(field).EnumerateArray().Select(v => v.EnumerateArray().Select(x => x.GetSingle()).ToArray())];

    private static float MaxSim(float[][] query, float[][] document)
        => query.Sum(q => document.Max(d => q.Zip(d, (a, b) => a * b).Sum()));

    [Fact]
    public async Task ColbertEmbedsQueriesAndDocumentsAndReranks()
    {
        string path = Path.Combine(s_models, "colbertv2.0");
        Assert.SkipUnless(File.Exists(Path.Combine(path, "config.json")), $"{path} not found");
        var reference = Reference("colbertv2.0");
        await using var app = await Serve(
            new HostedModelOptions { Name = "colbert", Path = path, Kind = ModelKind.Embedding },
            new HostedModelOptions { Name = "colbert-rerank", Path = path, Kind = ModelKind.Reranker });
        using var client = app.GetTestClient();
        var queries = reference.GetProperty("queries").EnumerateArray().Select(t => t.GetString()!).ToArray();
        var documents = reference.GetProperty("documents").EnumerateArray().Select(t => t.GetString()!).ToArray();
        var scores = reference.GetProperty("scores").EnumerateArray().Select(r => r.EnumerateArray().Select(x => x.GetSingle()).ToArray()).ToArray();

        var q = await Post(client, "/v1/embeddings", new { model = "colbert", input = queries, input_type = "query" });
        var d = await Post(client, "/v1/multi-vector", new { model = "colbert", input = documents, input_type = "document" });
        var queryVectors = q.GetProperty("data").EnumerateArray().Select(item => Vectors(item, "embedding")).ToArray();
        var documentVectors = d.GetProperty("data").EnumerateArray().Select(item => Vectors(item, "embeddings")).ToArray();
        Assert.All(queryVectors, v => Assert.Equal(reference.GetProperty("query_vectors")[0].GetArrayLength(), v.Length));   // expanded to the query length
        Assert.Equal(128, queryVectors[0][0].Length);
        for (int i = 0; i < queries.Length; i++)
        {
            for (int j = 0; j < documents.Length; j++)
            {
                float score = MaxSim(queryVectors[i], documentVectors[j]);
                Assert.True(Math.Abs(score - scores[i][j]) < 0.05, $"MaxSim({i}, {j}) {score} vs {scores[i][j]}");
            }
        }

        var ranked = await Post(client, "/v1/rerank", new { model = "colbert-rerank", query = queries[0], documents });
        var results = ranked.GetProperty("results");
        int best = Enumerable.Range(0, documents.Length).MaxBy(j => scores[0][j]);
        Assert.Equal(best, results[0].GetProperty("index").GetInt32());
        Assert.Equal(documents.Length, results.GetArrayLength());
        await app.StopAsync(TestContext.Current.CancellationToken);
    }

    [Fact]
    public async Task SpladeGivesSparseEmbeddings()
    {
        string path = Path.Combine(s_models, "splade-cocondenser-ensembledistil");
        Assert.SkipUnless(File.Exists(Path.Combine(path, "config.json")), $"{path} not found");
        var reference = Reference("splade-cocondenser-ensembledistil");
        await using var app = await Serve(new HostedModelOptions { Name = "splade", Path = path, Kind = ModelKind.Embedding });
        using var client = app.GetTestClient();
        var texts = reference.GetProperty("texts").EnumerateArray().Select(t => t.GetString()!).ToArray();
        var body = await Post(client, "/v1/embeddings", new { model = "splade", input = texts, return_tokens = true });
        var data = body.GetProperty("data");
        Assert.Equal(texts.Length, data.GetArrayLength());
        for (int i = 0; i < texts.Length; i++)
        {
            var actual = data[i].GetProperty("embedding");
            var expected = reference.GetProperty("vectors")[i];
            var a = actual.GetProperty("indices").EnumerateArray().Select(x => x.GetInt32()).Zip(actual.GetProperty("values").EnumerateArray().Select(x => x.GetSingle())).ToDictionary();
            var e = expected.GetProperty("indices").EnumerateArray().Select(x => x.GetInt32()).Zip(expected.GetProperty("values").EnumerateArray().Select(x => x.GetSingle())).ToDictionary();
            foreach (int index in a.Keys.Union(e.Keys))
            {
                float error = Math.Abs(a.GetValueOrDefault(index) - e.GetValueOrDefault(index));
                Assert.True(error < 0.02f, $"text {i} entry {index}: {a.GetValueOrDefault(index)} vs {e.GetValueOrDefault(index)}");
            }

            Assert.Equal(a.Count, data[i].GetProperty("tokens").GetArrayLength());
        }

        // "What is the capital of France?" expands to terms like "paris" through the masked-LM head.
        var tokens = data[0].GetProperty("tokens").EnumerateArray().Select(t => t.GetString()).ToList();
        Assert.Contains("capital", tokens);
        await app.StopAsync(TestContext.Current.CancellationToken);
    }
}
