using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Scoring;

namespace Sharplight.Serving.Tests;

/// <summary>
/// <c>/v1/systemone</c> (llama.cpp's typed decision API) over fake span scorers: Clef-format (one joint prompt) and Decision 2.0-format (one prompt
/// per question) scorers registered directly and on the host; the rendered prompts, the response shape (answers in request order, probabilities,
/// confidence, score and legend, noul), usage, 400 / 501 errors, and the decision marker of <c>/v1/models</c>.
/// </summary>
public sealed class DecisionApiTests : IAsyncLifetime
{
    private const string Route = "/v1/systemone";

    // The fake scores an option by its exclamation marks: billing (2) beats shipping (0) and technical (1); level 2 of urgency (3) wins.
    private const string Questions = """
        {"route": {"type": "choice", "instructions": "Which team?", "criteria": {"technical": "apps!", "billing": "payments!!", "shipping": null}},
         "angry": {"type": "noul", "instructions": "Is the customer angry?", "criteria": {"true": "yes!"}},
         "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["can wait", "this week", "today!!!", {"when": "now"}]}}
        """;

    private const string State = "\"Customer message: I was charged twice.\"";

    private readonly FakeSpanScorer _clef = new(DecisionPromptFormat.Clef, maxTokens: 100_000, maxQuestions: 64, maxOptions: 512);
    private readonly FakeSpanScorer _clefVision = new(DecisionPromptFormat.Clef, maxTokens: 100_000, maxQuestions: 64, maxOptions: 512, images: true);
    private readonly FakeSpanScorer _decision2 = new(DecisionPromptFormat.VllmDecision2, maxTokens: 100_000, maxQuestions: 64, maxOptions: 512);
    private readonly FakeSpanScorer _plain = new();
    private readonly FakeSpanScorer _hostScorer = new(DecisionPromptFormat.Clef, maxTokens: 100_000, maxQuestions: 64, maxOptions: 512);
    private readonly FakeSpanScorer _hostVisionScorer = new(DecisionPromptFormat.Clef, maxTokens: 100_000, maxQuestions: 64, maxOptions: 512, images: true);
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
        builder.Services.AddSharplightSpanScorer(_clef, "clef");
        builder.Services.AddSharplightSpanScorer(_clefVision, "clef-vision");
        builder.Services.AddSharplightSpanScorer(_decision2, "decision2");
        builder.Services.AddSharplightSpanScorer(_plain, "plain");
        _app = builder.Build();
        _app.UseSharplightServer();
        _app.MapSharplightServer();
        await _app.StartAsync();
        _client = _app.GetTestClient();
        _host.Register(new ModelRegistration { Name = "host-decision", Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new FakeTaskLoaded(_hostScorer)) });
        _host.Register(new ModelRegistration { Name = "host-decision-vision", Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new FakeTaskLoaded(_hostVisionScorer)) });
        _host.Register(new ModelRegistration { Name = "host-sentiment", Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new FakeTaskLoaded(new FakeTextClassifier())) });
    }

    public async ValueTask DisposeAsync()
    {
        _client.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        _host.Dispose();
    }

    private async Task<(HttpStatusCode Status, JsonElement Body)> Post(string json)
    {
        using var response = await _client.PostAsync(Route, new StringContent(json, Encoding.UTF8, "application/json"), TestContext.Current.CancellationToken);
        string text = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        return (response.StatusCode, JsonDocument.Parse(text).RootElement.Clone());
    }

    private static string? Param(JsonElement body)
        => body.GetProperty("error").TryGetProperty("param", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() : null;

    private static void AssertAnswers(JsonElement answers, string[] routeOrder)
    {
        Assert.Equal(["route", "angry", "urgency"], answers.EnumerateObject().Select(p => p.Name));

        var route = answers.GetProperty("route");
        Assert.Equal("choice", route.GetProperty("type").GetString());
        Assert.Equal("billing", route.GetProperty("choice").GetString());
        var probabilities = route.GetProperty("probabilities").EnumerateObject().ToArray();
        Assert.Equal(routeOrder, probabilities.Select(p => p.Name));
        Assert.Equal(1.0, probabilities.Sum(p => p.Value.GetDouble()), 1e-6);
        double e0 = Math.Exp(0), e1 = Math.Exp(1), e2 = Math.Exp(2);
        Assert.Equal(e2 / (e0 + e1 + e2), route.GetProperty("probabilities").GetProperty("billing").GetDouble(), 1e-6);
        Assert.InRange(route.GetProperty("confidence").GetDouble(), 0.0, 1.0);

        var angry = answers.GetProperty("angry");
        Assert.Equal("noul", angry.GetProperty("type").GetString());
        Assert.Equal(e1 / (e0 + e1), angry.GetProperty("noul").GetDouble(), 1e-6);
        Assert.False(angry.TryGetProperty("probabilities", out _));

        var urgency = answers.GetProperty("urgency");
        Assert.Equal("score", urgency.GetProperty("type").GetString());
        var levels = urgency.GetProperty("probabilities").EnumerateObject().Select(p => p.Value.GetDouble()).ToArray();
        Assert.Equal(["0", "1", "2", "3"], urgency.GetProperty("probabilities").EnumerateObject().Select(p => p.Name));
        Assert.Equal(levels.Select((p, i) => i * p).Sum(), urgency.GetProperty("score").GetDouble(), 1e-6);
        Assert.Equal("today!!!", urgency.GetProperty("legend").GetProperty("2").GetString());
        Assert.InRange(urgency.GetProperty("confidence").GetDouble(), 0.0, 1.0);
    }

    [Theory]
    [InlineData("clef")]
    [InlineData("host-decision")]
    public async Task ClefAnswersEveryQuestionInOneJointPrompt(string model)
    {
        var (status, body) = await Post($$"""{"model":"{{model}}","state":{{State}},"questions":{{Questions}}}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal(model, body.GetProperty("model").GetString());
        // Clef sorts the options of a choice by key.
        AssertAnswers(body.GetProperty("answers"), ["billing", "shipping", "technical"]);
        // A legend value that is not text stays JSON for Clef.
        Assert.Equal("now", body.GetProperty("answers").GetProperty("urgency").GetProperty("legend").GetProperty("3").GetProperty("when").GetString());

        var scorer = model == "clef" ? _clef : _hostScorer;
        var segments = Assert.Single(scorer.Calls).Segments;
        Assert.Equal(body.GetProperty("usage").GetProperty("input_tokens").GetInt32(), segments.Sum(s => s.Text.Length));
        Assert.Equal(0, body.GetProperty("usage").GetProperty("output_tokens").GetInt32());
        Assert.StartsWith("<|im_start|>system\n", segments[0].Text, StringComparison.Ordinal);
        Assert.Equal("Customer message: I was charged twice.", segments[1].Text);
        Assert.Equal(3, segments.Count(s => s.Role == PromptSegmentRole.Question));
        Assert.Equal(
            ["""{"description":"payments!!","option_id":"billing"}""", """{"option_id":"shipping"}""", """{"description":"apps!","option_id":"technical"}""",
             """{"description":"yes!","option_id":"true"}""", """{"description":"The proposition is false or the answer is no.","option_id":"false"}""",
             """{"description":"can wait","option_id":"0"}""", """{"description":"this week","option_id":"1"}""",
             """{"description":"today!!!","option_id":"2"}""", """{"description":{"when":"now"},"option_id":"3"}"""],
            segments.Where(s => s.Role == PromptSegmentRole.Option).Select(s => s.Text));
    }

    [Fact]
    public async Task Decision2AnswersOneQuestionPerPrompt()
    {
        var (status, body) = await Post($$"""{"model":"decision2","state":{"ticket":"charged twice","plan":"pro"},"questions":{{Questions.Replace("\"yes!\"", "\"yes!\", \"false\": \"no\"", StringComparison.Ordinal)}}}""");
        Assert.Equal(HttpStatusCode.OK, status);
        // Decision 2.0 keeps the request order of a choice.
        AssertAnswers(body.GetProperty("answers"), ["technical", "billing", "shipping"]);
        // and returns a legend value that is not text as its JSON text.
        Assert.Equal("""{"when":"now"}""", body.GetProperty("answers").GetProperty("urgency").GetProperty("legend").GetProperty("3").GetString());

        Assert.Equal(3, _decision2.Calls.Count);
        var first = _decision2.Calls[0].Segments;
        Assert.Equal("Context:\n{\"plan\":\"pro\",\"ticket\":\"charged twice\"}\n\nTask type: choice\nQuestion:\nWhich team?\nOptions:", first[0].Text);
        Assert.Equal("\n<option>\n", first[1].Text);
        Assert.Equal("{\"description\":\"apps!\",\"key\":\"technical\"}\n</option>", first[2].Text);
        Assert.Equal(PromptSegmentRole.Option, first[2].Role);
        Assert.Equal(PromptSegmentRole.Question, first[^1].Role);
        // The criteria of the noul question describe "true" first, so the model sees [true, false].
        Assert.Equal(["{\"description\":\"yes!\",\"key\":\"true\"}\n</option>", "{\"description\":\"no\",\"key\":\"false\"}\n</option>"],
            _decision2.Calls[1].Segments.Where(s => s.Role == PromptSegmentRole.Option).Select(s => s.Text));
        Assert.Equal(body.GetProperty("usage").GetProperty("input_tokens").GetInt32(), _decision2.Calls.Sum(c => c.Segments.Sum(s => s.Text.Length)));
    }

    [Theory]
    [InlineData("""{"model":"clef","questions":{"q":{"type":"noul","instructions":"x"}}}""", "state")]
    [InlineData("""{"model":"clef","state":"s"}""", "questions")]
    [InlineData("""{"model":"clef","state":"s","questions":{}}""", "questions")]
    [InlineData("""{"model":"clef","state":"s","questions":{"q":{"type":"unknown","instructions":"x"}}}""", "questions.q")]
    [InlineData("""{"model":"clef","state":"s","questions":{"q":{"type":"noul"}}}""", "questions.q")]
    [InlineData("""{"model":"clef","state":"s","questions":{"q":{"type":"choice","instructions":"x"}}}""", "questions.q")]
    [InlineData("""{"model":"clef","state":"s","questions":{"q":{"type":"choice","instructions":"x","criteria":{}}}}""", "questions.q")]
    [InlineData("""{"model":"clef","state":"s","questions":{"q":{"type":"score","instructions":"x","criteria":["only one"]}}}""", "questions.q")]
    [InlineData("""{"model":"clef","state":"s","questions":{"q":{"type":"noul","instructions":""}}}""", "questions.q")]
    [InlineData("""{"model":"decision2","state":1,"questions":{"q":{"type":"noul","instructions":"x"}}}""", "state")]
    [InlineData("""{"model":"decision2","state":"s","questions":{"q":{"type":"choice","instructions":"x","criteria":{"a":null}}}}""", "questions.q")]
    [InlineData("""{"model":"decision2","state":"s","questions":{"q":{"type":"choice","instructions":"x","criteria":{"a":1,"b":2}}}}""", "questions.q")]
    [InlineData("""{"model":"decision2","state":"s","questions":{"q":{"type":"noul","instructions":"x","criteria":{"yes":"angry"}}}}""", "questions.q")]
    public async Task RejectsInvalidRequests(string json, string param)
    {
        var (status, body) = await Post(json);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(param, Param(body));
    }

    [Fact]
    public async Task ClefIgnoresUnknownNoulCriteria()
    {
        var (status, _) = await Post("""{"model":"clef","state":"s","questions":{"q":{"type":"noul","instructions":"x","criteria":{"yes":"angry"}}}}""");
        Assert.Equal(HttpStatusCode.OK, status);
    }

    [Theory]
    [InlineData("plain")]
    [InlineData("host-sentiment")]
    public async Task ModelsWithoutADecisionFormatAreNotImplemented(string model)
    {
        var (status, body) = await Post($$"""{"model":"{{model}}","state":{{State}},"questions":{{Questions}}}""");
        Assert.Equal(HttpStatusCode.NotImplemented, status);
        Assert.Contains("not a decision model", body.GetProperty("error").GetProperty("message").GetString());
    }

    // 1×1 and 2×1 PNGs (decoded by the engine's own PNG codec without an image decoder).
    private static readonly string Png1 = "data:image/png;base64," + Convert.ToBase64String(Sharplight.Imaging.PngCodec.Encode(new Sharplight.Vision.RgbImage(1, 1, new byte[] { 10, 20, 30 })).ToArray());
    private static readonly string Png2 = "data:image/png;base64," + Convert.ToBase64String(Sharplight.Imaging.PngCodec.Encode(new Sharplight.Vision.RgbImage(2, 1, new byte[] { 1, 2, 3, 4, 5, 6 })).ToArray());

    [Fact]
    public async Task ClefWithItsVisionTowerReadsImagesBeforeTheState()
    {
        var (status, body) = await Post($$"""{"model":"clef-vision","state":{{State}},"files":["{{Png1}}"],"images":["{{Png2}}"],"questions":{{Questions}}}""");
        Assert.Equal(HttpStatusCode.OK, status);
        AssertAnswers(body.GetProperty("answers"), ["billing", "shipping", "technical"]);
        var images = Assert.Single(_clefVision.Images);
        Assert.Equal([(1, 1), (2, 1)], images.Select(i => (i.Width, i.Height)));
        Assert.Equal(new byte[] { 10, 20, 30 }, images[0].Rgb.ToArray());
        var segments = Assert.Single(_clefVision.Calls).Segments;
        Assert.EndsWith("STATE:\n", segments[0].Text, StringComparison.Ordinal);
        Assert.Equal(new PromptSegment(DecisionPrompts.ClefImageMarker + DecisionPrompts.ClefImageMarker + "\n", PromptSegmentRole.Media), segments[1]);
        Assert.Equal("Customer message: I was charged twice.", segments[2].Text);
    }

    [Theory]
    [InlineData("clef")]          // no vision tower
    [InlineData("decision2")]     // Decision 2.0 takes no images
    public async Task ImagesToModelsWithoutImageInputAreNotImplemented(string model)
    {
        var (status, body) = await Post($$"""{"model":"{{model}}","state":{{State}},"images":["{{Png1}}"],"questions":{{Questions}}}""");
        Assert.Equal(HttpStatusCode.NotImplemented, status);
        Assert.Equal("images[0]", Param(body));
        Assert.Equal("media_not_supported", body.GetProperty("error").GetProperty("code").GetString());
    }

    [Theory]
    [InlineData("""{"videos":["data:video/mp4;base64,AA=="]}""", "videos")]
    [InlineData("""{"audio":["data:audio/wav;base64,AA=="]}""", "audio")]
    [InlineData("""{"files":["data:audio/wav;base64,AA=="]}""", "files[0]")]
    public async Task AudioAndVideoAreNotImplemented(string media, string param)
    {
        string json = $$"""{"model":"clef-vision","state":{{State}},"questions":{{Questions}},""" + media[1..];
        var (status, body) = await Post(json);
        Assert.Equal(HttpStatusCode.NotImplemented, status);
        Assert.Equal(param, Param(body));
    }

    [Theory]
    [InlineData("\"images\":\"data:image/png;base64,AA==\"", "images")]
    [InlineData("\"images\":[\"https://example.com/a.png\"]", "images[0]")]
    [InlineData("\"files\":[42]", "files[0]")]
    [InlineData("\"images\":[\"data:image/png;base64,AAAA\"]", "images[0]")]   // not an image
    public async Task InvalidImagesAreBadRequests(string media, string param)
    {
        var (status, body) = await Post($$"""{"model":"clef-vision","state":{{State}},{{media}},"questions":{{Questions}}}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(param, Param(body));
    }

    [Fact]
    public async Task AtMostEightImages()
    {
        string urls = string.Join(",", Enumerable.Repeat($"\"{Png1}\"", 5));
        var (status, body) = await Post($$"""{"model":"clef-vision","state":{{State}},"files":[{{urls}}],"images":[{{urls}}],"questions":{{Questions}}}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("images", Param(body));
        Assert.Contains("maximum is 8", body.GetProperty("error").GetProperty("message").GetString());
        Assert.Empty(_clefVision.Calls);
    }

    [Fact]
    public async Task EmptyMediaArraysAreText()
    {
        var (status, _) = await Post($$"""{"model":"clef","state":{{State}},"images":[],"files":null,"videos":[],"questions":{{Questions}}}""");
        Assert.Equal(HttpStatusCode.OK, status);
    }

    [Fact]
    public async Task LoadedDecisionModelsAreMarkedInTheModelList()
    {
        var (status, _) = await Post($$"""{"model":"host-decision","state":{{State}},"questions":{{Questions}}}""");
        Assert.Equal(HttpStatusCode.OK, status);
        (status, _) = await Post($$"""{"model":"host-decision-vision","state":{{State}},"images":["{{Png1}}"],"questions":{{Questions}}}""");
        Assert.Equal(HttpStatusCode.OK, status);
        using var response = await _client.GetAsync("/v1/models", TestContext.Current.CancellationToken);
        using var list = JsonDocument.Parse(await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken));
        var models = list.RootElement.GetProperty("data").EnumerateArray().ToDictionary(m => m.GetProperty("id").GetString()!);
        Assert.Equal(["decisions"], Modalities(models["host-decision"], "output_modalities"));
        Assert.Equal(["text"], Modalities(models["host-decision"], "input_modalities"));
        Assert.Equal(["decisions"], Modalities(models["host-decision-vision"], "output_modalities"));
        Assert.Equal(["text", "image"], Modalities(models["host-decision-vision"], "input_modalities"));
        Assert.False(models["host-sentiment"].TryGetProperty("architecture", out _));

        using var single = await _client.GetAsync("/v1/models/host-decision", TestContext.Current.CancellationToken);
        using var one = JsonDocument.Parse(await single.Content.ReadAsStringAsync(TestContext.Current.CancellationToken));
        Assert.Equal(["decisions"], Modalities(one.RootElement, "output_modalities"));
        Assert.Equal(["text"], Modalities(one.RootElement, "input_modalities"));

        using var singleVision = await _client.GetAsync("/v1/models/host-decision-vision", TestContext.Current.CancellationToken);
        using var oneVision = JsonDocument.Parse(await singleVision.Content.ReadAsStringAsync(TestContext.Current.CancellationToken));
        Assert.Equal(["text", "image"], Modalities(oneVision.RootElement, "input_modalities"));
    }

    private static string?[] Modalities(JsonElement model, string name)
        => [.. model.GetProperty("architecture").GetProperty(name).EnumerateArray().Select(e => e.GetString())];

    [Fact]
    public void UsageIsNamedSystemOne()
        => Assert.Equal(SharplightApiNames.SystemOne, SharplightApiNames.Of("/tenant/{id}" + Route));
}
