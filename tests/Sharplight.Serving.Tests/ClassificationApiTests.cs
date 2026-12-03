using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Classification;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// <c>/v1/classify</c>, <c>/v1/classify/zero-shot</c> and <c>/v1/classify/tokens</c> over fake classifiers: registered directly and as task models of the
/// server's host; request parsing, response shapes, errors.
/// </summary>
public sealed class ClassificationApiTests : IAsyncLifetime
{
    private readonly FakeTextClassifier _text = new();
    private readonly FakeZeroShotClassifier _zeroShot = new();
    private readonly FakeTokenClassifier _tokens = new();
    private readonly FakeEntityExtractor _entities = new();
    private readonly FakeTextClassifier _hostText = new();
    private readonly FakeTokenClassifier _hostTokens = new();
    private ModelHost _host = null!;
    private WebApplication _app = null!;
    private HttpClient _client = null!;

    public async ValueTask InitializeAsync()
    {
        _host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightServer(_host, options => options.ServeHostModels = true);
        builder.Services.AddSharplightTextClassifier(_text, "sentiment", models => models.MaxInputs = 4)
            .AddSharplightZeroShotTextClassifier(_zeroShot, "nli", models => models.MaxCandidateLabels = 3)
            .AddSharplightTokenClassifier(_tokens, "ner")
            .AddSharplightEntityExtractor(_entities, "gliner")
            .AddSharplightEntityExtractor(new FakeEntityExtractor(), "gliner-2");
        _app = builder.Build();
        _app.UseSharplightServer();
        _app.MapSharplightServer();
        await _app.StartAsync();
        _client = _app.GetTestClient();
        Register("host-sentiment", _hostText);
        Register("host-ner", _hostTokens);
        Register("host-nli", new FakeZeroShotClassifier());
    }

    public async ValueTask DisposeAsync()
    {
        _client.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        _host.Dispose();
    }

    private void Register(string name, ITaskClient client)
        => _host.Register(new ModelRegistration { Name = name, Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new FakeTaskLoaded(client)) });

    private async Task<(HttpStatusCode Status, JsonElement Body)> Post(string path, string json)
    {
        using var response = await _client.PostAsync(path, new StringContent(json, Encoding.UTF8, "application/json"), TestContext.Current.CancellationToken);
        string text = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        return (response.StatusCode, JsonDocument.Parse(text).RootElement.Clone());
    }

    private static string? Param(JsonElement body)
        => body.GetProperty("error").TryGetProperty("param", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() : null;

    [Theory]
    [InlineData("sentiment")]
    [InlineData("host-sentiment")]
    public async Task ClassifiesTextsWithLabelsBestFirst(string model)
    {
        var (status, body) = await Post("/v1/classify", $$"""{"model":"{{model}}","input":["great!!","bad"]}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("list", body.GetProperty("object").GetString());
        Assert.Equal(model, body.GetProperty("model").GetString());
        var data = body.GetProperty("data");
        Assert.Equal(2, data.GetArrayLength());
        Assert.Equal(0, data[0].GetProperty("index").GetInt32());
        var labels = data[0].GetProperty("labels");
        Assert.Equal("POSITIVE", labels[0].GetProperty("label").GetString());
        Assert.Equal(1, labels[0].GetProperty("index").GetInt32());
        Assert.Equal(2f, labels[0].GetProperty("logit").GetSingle());
        Assert.True(labels[0].GetProperty("score").GetSingle() > 0.8f);
        Assert.Equal("NEGATIVE", labels[1].GetProperty("label").GetString());
        Assert.Equal("NEGATIVE", data[1].GetProperty("labels")[0].GetProperty("label").GetString());
        Assert.Equal(1, data[1].GetProperty("index").GetInt32());
        Assert.Equal(10, body.GetProperty("usage").GetProperty("prompt_tokens").GetInt32());
        Assert.Equal(10, body.GetProperty("usage").GetProperty("total_tokens").GetInt32());
    }

    [Fact]
    public async Task PassesScoringTopKAndTruncationAndReadsASingleString()
    {
        var (status, body) = await Post("/v1/classify", """{"model":"sentiment","input":"yes!","top_k":1,"function_to_apply":"None","truncate":false}""");
        Assert.Equal(HttpStatusCode.OK, status);
        var options = _text.Calls[^1];
        Assert.Equal(1, options.TopK);
        Assert.Equal(ClassifierScoring.None, options.Scoring);
        Assert.False(options.Truncate);
        var labels = body.GetProperty("data")[0].GetProperty("labels");
        Assert.Equal(1, labels.GetArrayLength());
        Assert.Equal(1f, labels[0].GetProperty("score").GetSingle());

        (status, _) = await Post("/v1/classify", """{"model":"sentiment","input":"yes!"}""");
        Assert.Equal(HttpStatusCode.OK, status);
        options = _text.Calls[^1];
        Assert.Equal(0, options.TopK);
        Assert.Equal(ClassifierScoring.Auto, options.Scoring);
        Assert.True(options.Truncate);
    }

    [Fact]
    public async Task ClassifiesTextPairs()
    {
        var (status, body) = await Post("/v1/classify", """{"model":"sentiment","input":["a!","b"],"text_pair":["x","y"]}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal(["x", "y"], Assert.Single(_text.Pairs));
        Assert.Equal(2, body.GetProperty("data").GetArrayLength());

        (status, body) = await Post("/v1/classify", """{"model":"sentiment","input":"a","text_pair":"b"}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("b", _text.Pairs[^1][0]);
    }

    [Theory]
    [InlineData("""{"model":"sentiment"}""", "input")]
    [InlineData("""{"model":"sentiment","input":[]}""", "input")]
    [InlineData("""{"model":"sentiment","input":[1]}""", "input")]
    [InlineData("""{"model":"sentiment","input":["a","b","c","d","e"]}""", "input")]
    [InlineData("""{"model":"sentiment","input":["a","b"],"text_pair":["x"]}""", "text_pair")]
    [InlineData("""{"model":"sentiment","input":"a","text_pair":5}""", "text_pair")]
    [InlineData("""{"model":"sentiment","input":"a","top_k":0}""", "top_k")]
    [InlineData("""{"model":"sentiment","input":"a","top_k":"two"}""", "top_k")]
    [InlineData("""{"model":"sentiment","input":"a","function_to_apply":"relu"}""", "function_to_apply")]
    [InlineData("""{"model":"sentiment","input":"a","truncate":"no"}""", "truncate")]
    [InlineData("""{"model":"sentiment","input":"this text is longer than sixteen characters","truncate":false}""", null)]
    public async Task RejectsInvalidRequests(string json, string? param)
    {
        var (status, body) = await Post("/v1/classify", json);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(param, Param(body));
    }

    [Fact]
    public async Task UnknownAndWrongKindModelsAreNotFound()
    {
        var (status, body) = await Post("/v1/classify", """{"model":"host-ner","input":"a"}""");
        Assert.Equal(HttpStatusCode.NotFound, status);
        Assert.Contains("not a text classification model", body.GetProperty("error").GetProperty("message").GetString());

        (status, _) = await Post("/v1/classify", """{"model":"nothing","input":"a"}""");
        Assert.Equal(HttpStatusCode.OK, status);   // a single registered classifier answers to any name

        (status, _) = await Post("/v1/classify/tokens", """{"model":"host-sentiment","input":"a"}""");
        Assert.Equal(HttpStatusCode.NotFound, status);
    }

    [Theory]
    [InlineData("nli")]
    [InlineData("host-nli")]
    public async Task ZeroShotScoresTheCandidates(string model)
    {
        var (status, body) = await Post("/v1/classify/zero-shot", $$"""{"model":"{{model}}","input":["about sports","about cooking"],"candidate_labels":["cooking","sports"]}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal(model, body.GetProperty("model").GetString());
        var data = body.GetProperty("data");
        Assert.Equal(2, data.GetArrayLength());
        var first = data[0].GetProperty("labels");
        Assert.Equal("sports", first[0].GetProperty("label").GetString());
        Assert.Equal(1, first[0].GetProperty("index").GetInt32());
        Assert.Equal(2f, first[0].GetProperty("logit").GetSingle());
        Assert.Equal("cooking", data[1].GetProperty("labels")[0].GetProperty("label").GetString());
        Assert.Equal(("about sports".Length + "about cooking".Length) * 2, body.GetProperty("usage").GetProperty("total_tokens").GetInt32());
    }

    [Fact]
    public async Task ZeroShotPassesTheTemplateAndMultiLabel()
    {
        var (status, body) = await Post("/v1/classify/zero-shot",
            """{"model":"nli","input":"sports","candidate_labels":["sports","cooking"],"hypothesis_template":"It is about {}.","multi_label":true}""");
        Assert.Equal(HttpStatusCode.OK, status);
        var (labels, options) = _zeroShot.Calls[^1];
        Assert.Equal(["sports", "cooking"], labels);
        Assert.Equal("It is about {}.", options.HypothesisTemplate);
        Assert.True(options.MultiLabel);
        Assert.True(body.GetProperty("data")[0].GetProperty("labels")[1].GetProperty("score").GetSingle() is > 0.4f and < 0.6f);

        await Post("/v1/classify/zero-shot", """{"model":"nli","input":"sports","candidate_labels":["sports"]}""");
        options = _zeroShot.Calls[^1].Options;
        Assert.Equal(ZeroShotClassificationOptions.DefaultHypothesisTemplate, options.HypothesisTemplate);
        Assert.False(options.MultiLabel);
    }

    [Theory]
    [InlineData("""{"model":"nli","input":"a"}""", "candidate_labels")]
    [InlineData("""{"model":"nli","input":"a","candidate_labels":[]}""", "candidate_labels")]
    [InlineData("""{"model":"nli","input":"a","candidate_labels":"sports"}""", "candidate_labels")]
    [InlineData("""{"model":"nli","input":"a","candidate_labels":["x",""]}""", "candidate_labels")]
    [InlineData("""{"model":"nli","input":"a","candidate_labels":["a","b","c","d"]}""", "candidate_labels")]
    [InlineData("""{"model":"nli","input":"a","candidate_labels":["a"],"hypothesis_template":"no placeholder"}""", "hypothesis_template")]
    [InlineData("""{"model":"nli","candidate_labels":["a"]}""", "input")]
    [InlineData("""{"model":"nli","input":"a","candidate_labels":["a"],"multi_label":"yes"}""", "multi_label")]
    public async Task ZeroShotRejectsInvalidRequests(string json, string param)
    {
        var (status, body) = await Post("/v1/classify/zero-shot", json);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(param, Param(body));
    }

    [Theory]
    [InlineData("ner")]
    [InlineData("host-ner")]
    public async Task TokenClassificationReturnsEntityGroups(string model)
    {
        var (status, body) = await Post("/v1/classify/tokens", $$"""{"model":"{{model}}","input":["call Bob in Berlin","nothing here"]}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal(model, body.GetProperty("model").GetString());
        var data = body.GetProperty("data");
        var entities = data[0].GetProperty("entities");
        Assert.Equal(2, entities.GetArrayLength());
        Assert.Equal("PER", entities[0].GetProperty("entity_group").GetString());
        Assert.False(entities[0].TryGetProperty("entity", out _));
        Assert.Equal("Bob", entities[0].GetProperty("word").GetString());
        Assert.Equal(5, entities[0].GetProperty("start").GetInt32());
        Assert.Equal(8, entities[0].GetProperty("end").GetInt32());
        Assert.Equal(1, entities[0].GetProperty("index").GetInt32());
        Assert.Equal(0.75f, entities[0].GetProperty("score").GetSingle());
        Assert.Equal(0, data[1].GetProperty("entities").GetArrayLength());
        Assert.Equal(1, data[1].GetProperty("index").GetInt32());
        Assert.Equal(4 + 2 + 2 + 2, body.GetProperty("usage").GetProperty("total_tokens").GetInt32());
        Assert.Equal(TokenAggregation.Simple, (model == "ner" ? _tokens : _hostTokens).Calls[^1].Aggregation);
    }

    [Fact]
    public async Task TokenClassificationNamesTheFieldEntityWithoutAggregation()
    {
        var (status, body) = await Post("/v1/classify/tokens",
            """{"model":"ner","input":"call Bob","aggregation_strategy":"none","ignore_labels":[]}""");
        Assert.Equal(HttpStatusCode.OK, status);
        var options = _tokens.Calls[^1];
        Assert.Equal(TokenAggregation.None, options.Aggregation);
        Assert.Empty(options.IgnoreLabels);
        var entities = body.GetProperty("data")[0].GetProperty("entities");
        Assert.Equal(["O", "B-PER"], entities.EnumerateArray().Select(e => e.GetProperty("entity").GetString()));
        Assert.False(entities[0].TryGetProperty("entity_group", out _));

        (status, _) = await Post("/v1/classify/tokens", """{"model":"ner","input":"call Bob","aggregation_strategy":"MAX"}""");
        Assert.Equal(HttpStatusCode.OK, status);
        options = _tokens.Calls[^1];
        Assert.Equal(TokenAggregation.Max, options.Aggregation);
        Assert.Equal(["O"], options.IgnoreLabels);
    }

    [Theory]
    [InlineData("""{"model":"ner","input":"a","aggregation_strategy":"words"}""", "aggregation_strategy")]
    [InlineData("""{"model":"ner","input":"a","ignore_labels":"O"}""", "ignore_labels")]
    [InlineData("""{"model":"ner","input":"a","ignore_labels":[1]}""", "ignore_labels")]
    [InlineData("""{"model":"ner"}""", "input")]
    public async Task TokenClassificationRejectsInvalidRequests(string json, string param)
    {
        var (status, body) = await Post("/v1/classify/tokens", json);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(param, Param(body));
    }

    [Fact]
    public async Task ExtractsEntitiesFromAStringAndPassesTheOptions()
    {
        var (status, body) = await Post("/v1/classify/entities",
            """{"model":"gliner","input":"Bob lives here","labels":["person","city"],"threshold":0.3,"flat_ner":false,"multi_label":true}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("list", body.GetProperty("object").GetString());
        Assert.Equal("gliner", body.GetProperty("model").GetString());
        var data = body.GetProperty("data");
        Assert.Equal(1, data.GetArrayLength());
        Assert.Equal(0, data[0].GetProperty("index").GetInt32());
        var entities = data[0].GetProperty("entities");
        Assert.Equal(1, entities.GetArrayLength());
        Assert.Equal("person", entities[0].GetProperty("label").GetString());
        Assert.Equal(0.9f, entities[0].GetProperty("score").GetSingle());
        Assert.Equal("Bob", entities[0].GetProperty("text").GetString());
        Assert.Equal(0, entities[0].GetProperty("start").GetInt32());
        Assert.Equal(3, entities[0].GetProperty("end").GetInt32());
        Assert.Equal("Bob lives here".Length, body.GetProperty("usage").GetProperty("prompt_tokens").GetInt32());
        Assert.Equal("Bob lives here".Length, body.GetProperty("usage").GetProperty("total_tokens").GetInt32());
        Assert.Equal(["Bob lives here"], _entities.LastTexts);
        Assert.Equal(["person", "city"], _entities.LastEntityTypes);
        Assert.Equal(0.3f, _entities.LastOptions!.Threshold);
        Assert.False(_entities.LastOptions.Flat);
        Assert.True(_entities.LastOptions.MultiLabel);
    }

    [Fact]
    public async Task ExtractsEntitiesFromAnArrayWithDefaultOptions()
    {
        var (status, body) = await Post("/v1/classify/entities", """{"model":"gliner","input":["Ann runs","go home"],"labels":["person"]}""");
        Assert.Equal(HttpStatusCode.OK, status);
        var data = body.GetProperty("data");
        Assert.Equal(2, data.GetArrayLength());
        Assert.Equal(1, data[1].GetProperty("index").GetInt32());
        Assert.Equal("go", data[1].GetProperty("entities")[0].GetProperty("text").GetString());
        Assert.Equal("Ann runs".Length + "go home".Length, body.GetProperty("usage").GetProperty("total_tokens").GetInt32());
        Assert.Equal(["Ann runs", "go home"], _entities.LastTexts);
        Assert.Equal(0.5f, _entities.LastOptions!.Threshold);
        Assert.True(_entities.LastOptions.Flat);
        Assert.False(_entities.LastOptions.MultiLabel);
    }

    [Theory]
    [InlineData("""{"model":"gliner","input":"a"}""", "labels")]
    [InlineData("""{"model":"gliner","input":"a","labels":[]}""", "labels")]
    [InlineData("""{"model":"gliner","input":"a","labels":["x",""]}""", "labels")]
    [InlineData("""{"model":"gliner","input":"a","labels":["a","b","c","d","e"]}""", "labels")]
    [InlineData("""{"model":"gliner","input":"a","labels":["a"],"threshold":1.5}""", "threshold")]
    [InlineData("""{"model":"gliner","labels":["a"]}""", "input")]
    public async Task EntityExtractionRejectsInvalidRequests(string json, string param)
    {
        var (status, body) = await Post("/v1/classify/entities", json);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(param, Param(body));
    }

    [Fact]
    public async Task EntityExtractionRejectsAnUnknownModel()
    {
        var (status, _) = await Post("/v1/classify/entities", """{"model":"nope","input":"a","labels":["a"]}""");
        Assert.Equal(HttpStatusCode.NotFound, status);
    }

    [Fact]
    public void EntityExtractionUsageIsNamedClassifyEntities()
        => Assert.Equal(SharplightApiNames.ClassifyEntities, SharplightApiNames.Of("/tenant/{id}/v1/classify/entities"));
}
