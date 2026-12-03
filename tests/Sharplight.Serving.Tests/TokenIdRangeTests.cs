using System.Net;
using Sharplight.Llm;
using Sharplight.Llm.Serving;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Prompt token ids outside the model's embedding table (#611) are rejected before anything runs: by the engine with
/// <c>invalid_request</c> (an HTTP 400 for token-array prompts), checked against both the logits width and the decoder's
/// <see cref="IBatchDecoder.EmbeddingRows"/>.
/// </summary>
public class TokenIdRangeTests
{
    private static GenerationRequest Req(int[] tokens) => new() { PromptTokens = tokens, MaxTokens = 4, Sampling = SamplingOptions.Greedy };

    [Theory]
    [InlineData(-1)]
    [InlineData(200)]   // the embedding rows
    [InlineData(262)]   // the vocabulary (logits width)
    [InlineData(int.MaxValue)]
    public void Engine_RejectsIdsOutsideTheEmbeddingTable(int id)
    {
        var d = new FakeBatchDecoder(1) { EmbeddingRows = 200 };
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var ex = Assert.Throws<EngineException>(() => e.Submit(Req([104, id, 105]), TestContext.Current.CancellationToken));
        Assert.Equal("invalid_request", ex.Code);
        Assert.Contains(id.ToString(), ex.Message);
        Assert.Contains("200", ex.Message);
        Assert.Equal(0, d.Length(0));
    }

    [Fact]
    public async Task Engine_AcceptsTheLastRow()
    {
        var d = new FakeBatchDecoder(1) { EmbeddingRows = 200 };
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var r = await e.Submit(Req([104, 199]), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Null(r.Failure);
        Assert.Equal(199, d.Context(0)[1]);
    }

    [Theory]
    [InlineData("[104,-1]")]
    [InlineData("[104,262]")]
    [InlineData("[104,99999]")]
    public async Task Completions_WithTokenIdsOutsideTheVocabulary_Return400(string prompt)
    {
        await using var h = await ApiHost.Create();
        var (status, body) = await h.PostJson("/v1/completions", $$"""{"prompt":{{prompt}},"max_tokens":2}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        var error = body.GetProperty("error");
        Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
        Assert.Contains("outside the vocabulary", error.GetProperty("message").GetString());

        var (ok, _) = await h.PostJson("/v1/completions", """{"prompt":[104,105,1],"max_tokens":2}""");
        Assert.Equal(HttpStatusCode.OK, ok);
    }
}
