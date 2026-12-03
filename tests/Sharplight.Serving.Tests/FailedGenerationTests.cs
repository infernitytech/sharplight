using System.Net;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Structured;
using Sharplight.Runtime;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A failed generation never looks like an answer (#660): device failures, NaN or infinite logits and failing admissions end requests with an
/// error (never with an empty or short "stop"), and what the failure left behind (KV blocks, slot contexts) is not reused.
/// </summary>
public sealed class FailedGenerationTests
{
    private const string Schema = """{"type":"object","properties":{"city":{"type":"string","maxLength":8}},"required":["city"],"additionalProperties":false}""";

    private const string ChatBody = """{"model":"fake-model","messages":[{"role":"user","content":"hi"}],"temperature":0""";

    private const string JsonFormat = ""","response_format":{"type":"json_schema","json_schema":{"name":"c","schema":""" + Schema + "}}";

    private static readonly string System = new('s', 64);

    public static TheoryData<string, float> BadLogits()
    {
        var data = new TheoryData<string, float>();
        foreach (string sampling in new[] { "greedy", "penalized", "top-k", "top-p", "full" })
        {
            foreach (float value in new[] { float.NaN, float.NegativeInfinity, float.PositiveInfinity })
            {
                data.Add(sampling, value);
            }
        }

        return data;
    }

    private static SamplingOptions Sampling(string name) => name switch
    {
        "greedy" => SamplingOptions.Greedy,
        "penalized" => SamplingOptions.Greedy with { RepetitionPenalty = 1.2f },
        "top-k" => new SamplingOptions { Temperature = 1, TopK = 40, Seed = 1 },
        "top-p" => new SamplingOptions { Temperature = 1, TopP = 0.9f, Seed = 1 },
        _ => new SamplingOptions { Temperature = 1, Seed = 1 },
    };

    private static GenerationRequest Req(string prompt, SamplingOptions? sampling = null, bool json = false, int max = 100) => new()
    {
        PromptTokens = T.Prompt(prompt), MaxTokens = max, Sampling = sampling ?? SamplingOptions.Greedy,
        Constraint = json ? new GrammarConstraint(Grammar.FromJsonSchema(Schema), new FakeTokenizer()) : null,
    };

    private static FakeBatchDecoder Decoder(int slots = 1, int kvBlockSize = 0)
    {
        var d = kvBlockSize > 0 ? new FakeBatchDecoder(slots, kvBlockSize: kvBlockSize, kvBlocks: 64) : new FakeBatchDecoder(slots);
        d.Script("""{"city":"Rome"}""");
        return d;
    }

    /// <summary>The rows of the answer from token <paramref name="from"/> on are <paramref name="value"/> everywhere.</summary>
    private static Action<int, IReadOnlyList<int>, Memory<float>> BadFrom(int from, float value) => (_, context, row) =>
    {
        int generated = context.Count - 1 - context.ToList().LastIndexOf(FakeBatchDecoder.Marker);
        if (generated >= from)
        {
            row.Span.Fill(value);
        }
    };

    [Theory]
    [MemberData(nameof(BadLogits))]
    public async Task UnusableLogits_AreAnError(string sampling, float value)
    {
        foreach (bool json in new[] { false, true })
        {
            foreach (int from in new[] { 0, 7 })
            {
                var d = Decoder();
                d.Corrupt = BadFrom(from, value);
                using var e = new InferenceEngine(d, new FakeTokenizer());
                var r = await e.Submit(Req("x", Sampling(sampling), json), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
                Assert.Equal(FinishReason.Error, r.Finish);
                Assert.Equal(from, r.Usage.CompletionTokens);
                Assert.Contains("logits", r.Failure?.Message);

                d.Corrupt = null;
                var next = await e.Submit(Req("x", json: json), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
                Assert.Equal((FinishReason.Stop, """{"city":"Rome"}"""), (next.Finish, next.Text));
            }
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(7)]
    public async Task UnusableLogits_OfADeviceSampledRow_AreAnError(int from)
    {
        var d = new FakeDeviceSamplingDecoder(Decoder());
        d.Inner.Corrupt = BadFrom(from, float.NaN);
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var r = await e.Submit(Req("x"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.NotEmpty(d.SampledRows);
        Assert.Equal(FinishReason.Error, r.Finish);
        Assert.Equal(from, r.Usage.CompletionTokens);
    }

    [Theory]
    [MemberData(nameof(BadLogits))]
    public void Samplers_RejectRowsWithoutAFiniteValue_AndNeverPickMaskedEntries(string sampling, float value)
    {
        var parameters = Sampling(sampling);
        var row = new float[260];
        row.AsSpan().Fill(value);
        Assert.Throws<InvalidLogitsException>(() => new RequestSampler(parameters with { Seed = 1 }, []).Sample(row));
        if (value > 0)
        {
            return;
        }

        // NaN or -inf next to finite entries: only these are chosen.
        row[7] = 1;
        row[9] = 0.5f;
        for (int seed = 0; seed < 50; seed++)
        {
            Assert.Contains(new RequestSampler(parameters with { Seed = seed }, []).Sample(row), new[] { 7, 9 });
        }
    }

    [Fact]
    public async Task UnusableLogits_DropTheBlocksTheyWereComputedFrom()
    {
        // A step wrote NaN keys into the system prompt's blocks: every request that attaches them fails, until they are dropped.
        var d = Decoder(kvBlockSize: 4);
        bool poisoned = true;
        d.Corrupt = (_, _, row) =>
        {
            if (poisoned)
            {
                row.Span.Fill(float.NaN);
            }
        };
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var bad = await e.Submit(Req(System + "A"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(FinishReason.Error, bad.Finish);
        poisoned = false;
        var good = await e.Submit(Req(System + "B"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(0, good.Usage.CachedTokens);
        Assert.Equal(FinishReason.Stop, good.Finish);
        Assert.Equal(64, (await e.Submit(Req(System + "C"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken)).Usage.CachedTokens);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(4)]
    public async Task DeviceFailure_DropsEverythingComputedBefore(int kvBlockSize)
    {
        // A device that runs asynchronously reports a failed step at the next one, when its request may have finished already.
        var d = Decoder(slots: 2, kvBlockSize);
        bool fail = false;
        d.Fault = _ =>
        {
            if (fail)
            {
                throw new DeviceExecutionException("fake", "command buffer failed");
            }
        };
        using var e = new InferenceEngine(d, new FakeTokenizer());
        Assert.Equal(FinishReason.Stop, (await e.Submit(Req(System + "A"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken)).Finish);
        fail = true;
        var failed = await e.Submit(Req(new string('x', 70)), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(FinishReason.Error, failed.Finish);
        Assert.Contains("command buffer failed", failed.Failure?.Message);
        fail = false;
        var after = await e.Submit(Req(System + "B"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal((FinishReason.Stop, 0), (after.Finish, after.Usage.CachedTokens));
    }

    [Fact]
    public async Task FailedAdmission_EndsTheRequestWithAnError()
    {
        var d = Decoder();
        using var e = new InferenceEngine(d, new FakeTokenizer());
        Assert.Equal(FinishReason.Stop, (await e.Submit(Req("first"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken)).Finish);

        // The device fails while the second request takes the slot of the first.
        d.ResetFault = _ => throw new DeviceExecutionException("fake", "reset failed");
        var r = await e.Submit(Req("other"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken).WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
        Assert.Equal(FinishReason.Error, r.Finish);
        Assert.Contains("reset failed", r.Failure?.Message);
        d.ResetFault = null;
        var next = await e.Submit(Req("third"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal((FinishReason.Stop, """{"city":"Rome"}"""), (next.Finish, next.Text));
        Assert.True(await e.DrainAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task HeavyLoad_WithRandomFailures_NeverEndsShort()
    {
        var d = Decoder(slots: 3, kvBlockSize: 4);
        var random = new Random(660);
        d.Fault = _ =>
        {
            if (random.Next(40) == 0)
            {
                throw new DeviceExecutionException("fake", "injected");
            }
        };
        d.Corrupt = (_, _, row) =>
        {
            if (random.Next(150) == 0)
            {
                row.Span.Fill(float.NaN);
            }
        };
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { MaxQueue = 1000 });
        int errors = 0;
        var runs = Enumerable.Range(0, 300).Select(async i =>
        {
            var r = await e.Submit(Req((i % 3 == 0 ? System : "") + i, i % 2 == 0 ? Sampling("greedy") : Sampling("top-p"), json: i % 4 != 0))
                .CompleteAsync(TestContext.Current.CancellationToken);
            if (r.Finish == FinishReason.Error)
            {
                Assert.NotNull(r.Failure?.Message);
                Interlocked.Increment(ref errors);
            }
            else
            {
                Assert.Equal((FinishReason.Stop, """{"city":"Rome"}"""), (r.Finish, r.Text));
            }
        });
        await Task.WhenAll(runs).WaitAsync(TimeSpan.FromSeconds(60), TestContext.Current.CancellationToken);
        Assert.InRange(errors, 1, 299);
    }

    [Theory]
    [InlineData(true, "")]
    [InlineData(true, JsonFormat)]
    [InlineData(false, "")]
    [InlineData(false, JsonFormat)]
    public async Task Http_FailuresAreErrorResponses(bool deviceFailure, string format)
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("""{"city":"Rome"}""");
        int step = 0;
        if (deviceFailure)
        {
            h.Decoder.Fault = _ => throw new DeviceExecutionException("fake", "injected");
        }
        else
        {
            h.Decoder.Corrupt = (_, _, row) =>
            {
                if (step++ % 8 >= 7)
                {
                    row.Span.Fill(float.NaN);
                }
            };
        }

        var (status, body) = await h.PostJson("/v1/chat/completions", ChatBody + format + "}");
        Assert.Equal(HttpStatusCode.InternalServerError, status);
        Assert.True(body.TryGetProperty("error", out _));

        step = 0;
        var events = await h.PostSse("/v1/chat/completions", ChatBody + format + ",\"stream\":true}");
        Assert.Contains("\"error\"", events[^1].Data);
        Assert.DoesNotContain(events, e => e.Data == "[DONE]" || e.Data.Contains("\"finish_reason\":\"stop\""));
    }

    [Theory]
    [InlineData("/v1/chat/completions", ChatBody)]
    [InlineData("/v1/completions", """{"model":"fake-model","prompt":"hi\u0001","temperature":0""")]
    public async Task Http_StreamCutByAShutdownIsAnError(string path, string body)
    {
        await using var h = await ApiHost.Create();
        h.Decoder.StepDelay = TimeSpan.FromMilliseconds(3);
        h.Decoder.Script("a", loop: true);
        var stream = h.PostSse(path, body + ",\"stream\":true,\"max_tokens\":100000}");
        Assert.True(await T.WaitUntil(() => h.Engine.GetMetrics().ActiveSequences == 1));
        h.Engine.Dispose();
        var events = await stream;
        Assert.Contains("\"error\"", events[^1].Data);
        Assert.DoesNotContain(events, e => e.Data == "[DONE]" || e.Data.Contains("\"finish_reason\":\"stop\""));
    }
}
