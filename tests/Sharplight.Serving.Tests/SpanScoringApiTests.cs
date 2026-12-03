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
/// <c>/v1/score/spans</c> over fake span scorers: registered directly and as a task model of the server's host; request parsing (segments,
/// prompts, roles, kinds, special-token parsing), response shape (scores, per-question probabilities, best options, usage), errors.
/// </summary>
public sealed class SpanScoringApiTests : IAsyncLifetime
{
    private const string Route = "/v1/score/spans";

    // Options before their question (Decision 2.0's layout): "a" scores 0, "b!!" 2, so b is the best of question 0.
    private const string Prompt = """["Ticket: crash.", {"text":"a","role":"option"}, {"text":"b!!","role":"option"}, {"text":"Team?","role":"question","kind":"choice"}]""";

    private readonly FakeSpanScorer _scorer = new();
    private readonly FakeSpanScorer _hostScorer = new();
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
        builder.Services.AddSharplightSpanScorer(_scorer, "decision", models => models.MaxPrompts = 3);
        _app = builder.Build();
        _app.UseSharplightServer();
        _app.MapSharplightServer();
        await _app.StartAsync();
        _client = _app.GetTestClient();
        _host.Register(new ModelRegistration { Name = "host-decision", Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new FakeTaskLoaded(_hostScorer)) });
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

    [Theory]
    [InlineData("decision")]
    [InlineData("host-decision")]
    public async Task ScoresTheOptionsWithProbabilitiesPerQuestion(string model)
    {
        var (status, body) = await Post($$"""{"model":"{{model}}","segments":{{Prompt}}}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("list", body.GetProperty("object").GetString());
        Assert.Equal(model, body.GetProperty("model").GetString());
        var data = body.GetProperty("data");
        Assert.Equal(1, data.GetArrayLength());
        Assert.Equal(0, data[0].GetProperty("index").GetInt32());
        var options = data[0].GetProperty("options");
        Assert.Equal(2, options.GetArrayLength());
        Assert.Equal(0, options[0].GetProperty("score").GetSingle());
        Assert.Equal(2, options[1].GetProperty("score").GetSingle());
        Assert.Equal(0, options[1].GetProperty("question").GetInt32());
        float p0 = options[0].GetProperty("probability").GetSingle(), p1 = options[1].GetProperty("probability").GetSingle();
        Assert.Equal(1, p0 + p1, 1e-5f);
        Assert.Equal(1 / (1 + MathF.Exp(-2)), p1, 1e-5f);
        var question = Assert.Single(data[0].GetProperty("questions").EnumerateArray());
        Assert.Equal("choice", question.GetProperty("kind").GetString());
        Assert.Equal(1, question.GetProperty("best").GetInt32());
        Assert.Equal(p1, question.GetProperty("probability").GetSingle(), 1e-6f);
        int tokens = "Ticket: crash.".Length + 1 + 3 + "Team?".Length;
        Assert.Equal(tokens, body.GetProperty("usage").GetProperty("prompt_tokens").GetInt32());
        Assert.Equal(tokens, body.GetProperty("usage").GetProperty("total_tokens").GetInt32());

        var call = Assert.Single((model == "decision" ? _scorer : _hostScorer).Calls);
        Assert.Equal(
            [new PromptSegment("Ticket: crash."), new PromptSegment("a", PromptSegmentRole.Option), new PromptSegment("b!!", PromptSegmentRole.Option), new PromptSegment("Team?", PromptSegmentRole.Question)],
            call.Segments);
        Assert.True(call.Options!.ParseSpecialTokens);
    }

    [Fact]
    public async Task ScoresSeveralPromptsWithQuestionKindsAndPassesSpecialTokenParsing()
    {
        string second = """[{"text":"Angry?","role":"question","kind":"noul"}, {"text":"yes!","role":"option"}, {"text":"no","role":"option"}, {"text":"Urgent?","role":"question","kind":"score"}, {"text":"low","role":"option"}, {"text":"high!!!","role":"option"}]""";
        var (status, body) = await Post($$"""{"model":"decision","prompts":[{{Prompt}},{{second}}],"parse_special_tokens":false}""");
        Assert.Equal(HttpStatusCode.OK, status);
        var data = body.GetProperty("data");
        Assert.Equal(2, data.GetArrayLength());
        Assert.Equal(1, data[1].GetProperty("index").GetInt32());
        var questions = data[1].GetProperty("questions");
        Assert.Equal("binary", questions[0].GetProperty("kind").GetString());
        Assert.Equal(0, questions[0].GetProperty("best").GetInt32());
        Assert.Equal("score", questions[1].GetProperty("kind").GetString());
        Assert.Equal(3, questions[1].GetProperty("best").GetInt32());
        var options = data[1].GetProperty("options");
        Assert.Equal([0, 0, 1, 1], options.EnumerateArray().Select(o => o.GetProperty("question").GetInt32()));
        Assert.Equal(1, options[2].GetProperty("probability").GetSingle() + options[3].GetProperty("probability").GetSingle(), 1e-5f);
        Assert.Equal(2, _scorer.Calls.Count);
        Assert.All(_scorer.Calls, call => Assert.False(call.Options!.ParseSpecialTokens));
        Assert.Equal(QuestionKind.Binary, _scorer.Calls[1].Segments[0].Kind);
        long tokens = _scorer.Calls.Sum(call => (long)call.Segments.Sum(s => s.Text.Length));
        Assert.Equal(tokens, body.GetProperty("usage").GetProperty("prompt_tokens").GetInt64());
    }

    [Theory]
    [InlineData("""{"model":"decision"}""", "segments")]
    [InlineData("""{"model":"decision","segments":[]}""", "segments")]
    [InlineData("""{"model":"decision","segments":"text"}""", "segments")]
    [InlineData("""{"model":"decision","segments":[5]}""", "segments")]
    [InlineData("""{"model":"decision","segments":[{"role":"option"}]}""", "segments")]
    [InlineData("""{"model":"decision","segments":[{"text":"a","role":"answer"}]}""", "segments")]
    [InlineData("""{"model":"decision","segments":[{"text":"q","role":"question","kind":"yesno"},{"text":"a","role":"option"}]}""", "segments")]
    [InlineData("""{"model":"decision","segments":[{"text":"","role":"question"},{"text":"a","role":"option"}]}""", "segments")]
    [InlineData("""{"model":"decision","segments":[{"text":"q","role":"question"},{"text":"","role":"option"}]}""", "segments")]
    [InlineData("""{"model":"decision","segments":["just text",{"text":"a","role":"option"}]}""", "segments")]
    [InlineData("""{"model":"decision","segments":[{"text":"q","role":"question"},{"text":"a","role":"option"},{"text":"q2","role":"question"}]}""", "segments")]
    [InlineData("""{"model":"decision","segments":[{"text":"q","role":"question"},{"text":"a","role":"option"},{"text":"q2","role":"question"},{"text":"b","role":"option"},{"text":"q3","role":"question"},{"text":"c","role":"option"}]}""", "segments")]
    [InlineData("""{"model":"decision","segments":[{"text":"q","role":"question"},{"text":"a","role":"option"},{"text":"b","role":"option"},{"text":"c","role":"option"},{"text":"d","role":"option"},{"text":"e","role":"option"}]}""", "segments")]
    [InlineData("""{"model":"decision","segments":[{"text":"q","role":"question"},{"text":"a","role":"option"}],"prompts":[]}""", "prompts")]
    [InlineData("""{"model":"decision","prompts":[]}""", "prompts")]
    [InlineData("""{"model":"decision","prompts":{}}""", "prompts")]
    [InlineData("""{"model":"decision","prompts":[[{"text":"q","role":"question"},{"text":"a","role":"option"}],[{"text":"q","role":"question"}]]}""", "prompts[1]")]
    [InlineData("""{"model":"decision","prompts":[["a"],["b"],["c"],["d"]]}""", "prompts")]
    [InlineData("""{"model":"decision","segments":[{"text":"q","role":"question"},{"text":"a","role":"option"}],"parse_special_tokens":"yes"}""", "parse_special_tokens")]
    public async Task RejectsInvalidRequests(string json, string param)
    {
        var (status, body) = await Post(json);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("invalid_request_error", body.GetProperty("error").GetProperty("type").GetString());
        Assert.Equal(param, Param(body));
        Assert.Empty(_scorer.Calls);
    }

    [Fact]
    public async Task APromptOverTheTokenLimitIsAContextLengthError()
    {
        string question = new('q', 70);
        var (status, body) = await Post($$"""{"model":"decision","prompts":[{{Prompt}},[{"text":"{{question}}","role":"question"},{"text":"a","role":"option"}]]}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("context_length_exceeded", body.GetProperty("error").GetProperty("code").GetString());
        Assert.Equal("prompts[1]", Param(body));
    }

    [Fact]
    public async Task UnknownAndWrongKindModelsAreNotFound()
    {
        var (status, body) = await Post($$"""{"model":"host-sentiment","segments":{{Prompt}}}""");
        Assert.Equal(HttpStatusCode.NotFound, status);
        Assert.Contains("not a span scoring model", body.GetProperty("error").GetProperty("message").GetString());

        (status, _) = await Post($$"""{"model":"nothing","segments":{{Prompt}}}""");
        Assert.Equal(HttpStatusCode.OK, status);   // a single registered scorer answers to any name
    }

    [Fact]
    public void UsageIsNamedScoreSpans()
        => Assert.Equal(SharplightApiNames.ScoreSpans, SharplightApiNames.Of("/tenant/{id}" + Route));
}
