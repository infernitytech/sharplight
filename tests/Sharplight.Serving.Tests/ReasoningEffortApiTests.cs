using System.Net;
using Sharplight.Llm;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The request's reasoning effort reaches the decoder of a model that steers by it (#124, Raon-1): OpenAI <c>reasoning_effort</c>, thinking
/// turned off in the template (<c>none</c>), the model's default without either, and unknown efforts rejected.
/// </summary>
public class ReasoningEffortApiTests
{
    private const string Hi = """{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":3""";

    private static readonly ReasoningEffortSteering s_efforts = new(["none", "low", "medium", "high"], [0.1f, 1f, 0.7f, 0.5f], "high");

    [Theory]
    [InlineData(",\"reasoning_effort\":\"low\"}", 1f)]
    [InlineData(",\"reasoning_effort\":\"none\"}", 0.1f)]
    [InlineData(",\"chat_template_kwargs\":{\"enable_thinking\":false}}", 0.1f)]
    [InlineData(",\"reasoning_effort\":\"medium\",\"chat_template_kwargs\":{\"enable_thinking\":false}}", 0.7f)]
    [InlineData("}", 0.5f)]
    public async Task The_effort_sets_every_row_of_the_request(string rest, float scale)
    {
        await using var h = await ApiHost.Create();
        h.Decoder.ReasoningEfforts = s_efforts;
        h.Decoder.Script("ok");
        var (status, _) = await h.PostJson("/v1/chat/completions", Hi + rest);
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.NotEmpty(h.Decoder.SteeringScales);
        Assert.All(h.Decoder.SteeringScales, s => Assert.Equal(scale, s.Scale));
    }

    [Fact]
    public async Task An_effort_the_model_does_not_know_is_a_bad_request()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.ReasoningEfforts = s_efforts;
        var (status, body) = await h.PostJson("/v1/chat/completions", Hi + ",\"reasoning_effort\":\"minimal\"}");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("minimal", body.GetProperty("error").GetProperty("message").GetString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task Models_that_do_not_steer_ignore_the_effort()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("ok");
        var (status, _) = await h.PostJson("/v1/chat/completions", Hi + ",\"reasoning_effort\":\"minimal\"}");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.All(h.Decoder.SteeringScales, s => Assert.Null(s.Scale));
    }

    [Fact]
    public void The_table_gives_the_default_for_no_effort_and_nothing_for_unknown_ones()
    {
        var steering = s_efforts;
        Assert.True(steering.TryGetScale(null, out float d));
        Assert.Equal(0.5f, d);
        Assert.False(steering.TryGetScale("max", out _));
    }
}
