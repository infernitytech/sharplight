using System.Net;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.AspNetCore;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>
/// #1407: requests that leave the sampling fields out (coding agents send none) get the model's recommended sampling, else llama.cpp's
/// defaults, never the whole vocabulary; fields the request sets and the operator's overrides win.
/// </summary>
public class DefaultSamplingApiTests
{
    private static readonly (string, string)[] Anthropic = [("anthropic-version", "2023-06-01")];

    private static readonly (string Path, string Body, (string, string)[] Headers)[] Bare =
    [
        ("/v1/chat/completions", """{"model":"m","messages":[{"role":"user","content":"hi"}]}""", []),
        ("/v1/completions", """{"model":"m","prompt":"hi"}""", []),
        ("/v1/responses", """{"model":"m","input":"hi","store":false}""", []),
        ("/v1/messages", """{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}""", Anthropic),
    ];

    private static async Task<(ApiHost Host, List<SamplingOptions> Seen)> Create(SamplingDefaults? recommended, Action<SharplightServerOptions>? configure = null,
        SharplightRequestContext? context = null)
    {
        var h = await ApiHost.Create(configure, mo: new ModelServiceOptions { ModelName = "fake-model", DefaultMaxTokens = 16, RecommendedSampling = recommended },
            endpoint: context is null ? null : e => e.Resolver = new ScopeResolver(context));
        var seen = new List<SamplingOptions>();
        h.App.Services.GetRequiredService<SharplightServerContext>().Submitting = request =>
        {
            lock (seen)
            {
                seen.Add(request.Sampling);
            }
        };
        return (h, seen);
    }

    private static async Task<SamplingOptions> Post(ApiHost h, List<SamplingOptions> seen, string path, string body, (string, string)[] headers)
    {
        h.Decoder.Script("ok");
        seen.Clear();
        using var response = await h.PostAsync(path, body, headers);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        return Assert.Single(seen);
    }

    [Fact]
    public async Task RequestWithoutSamplingFields_GetsLlamaCppDefaults_WhenTheModelRecommendsNone()
    {
        var (h, seen) = await Create(recommended: null);
        await using var _ = h;
        foreach (var (path, body, headers) in Bare)
        {
            var sampling = await Post(h, seen, path, body, headers);
            Assert.Equal((0.8f, 40, 0.95f, 0.05f), (sampling.Temperature, sampling.TopK, sampling.TopP, sampling.MinP));
        }
    }

    [Fact]
    public async Task RequestWithoutSamplingFields_GetsTheModelsRecommendedSampling()
    {
        var (h, seen) = await Create(new SamplingDefaults { Temperature = 0.6f, TopK = 20, TopP = 0.95f });
        await using var _ = h;
        foreach (var (path, body, headers) in Bare)
        {
            var sampling = await Post(h, seen, path, body, headers);
            // min-p is not in the model's recommendation: llama.cpp's default fills it.
            Assert.Equal((0.6f, 20, 0.95f, 0.05f), (sampling.Temperature, sampling.TopK, sampling.TopP, sampling.MinP));
        }
    }

    [Fact]
    public async Task RequestFields_AndOperatorOverrides_Win()
    {
        var (h, seen) = await Create(new SamplingDefaults { Temperature = 0.6f, TopK = 20, TopP = 0.95f },
            o => o.SamplingOverrides = new SamplingDefaults { Temperature = 0.3f });
        await using var _ = h;
        var overridden = await Post(h, seen, Bare[0].Path, Bare[0].Body, []);
        Assert.Equal((0.3f, 20, 0.95f), (overridden.Temperature, overridden.TopK, overridden.TopP));

        var own = await Post(h, seen, "/v1/chat/completions", """{"model":"m","messages":[{"role":"user","content":"hi"}],"top_k":5,"top_p":1,"min_p":0}""", []);
        Assert.Equal((0.3f, 5, 1f, 0f), (own.Temperature, own.TopK, own.TopP, own.MinP));

        var greedy = await Post(h, seen, "/v1/messages", """{"model":"m","max_tokens":16,"temperature":0,"messages":[{"role":"user","content":"hi"}]}""", Anthropic);
        Assert.True(greedy.IsGreedy);
    }

    [Fact]
    public async Task FixedServerDefaults_ReplaceTheModelsRecommendation()
    {
        var fixedDefaults = new SamplingOptions { Temperature = 0.7f, TopP = 1f };
        var (h, seen) = await Create(new SamplingDefaults { Temperature = 0.6f, TopK = 20 }, o => o.DefaultSampling = fixedDefaults);
        await using var _ = h;
        Assert.Equal(fixedDefaults, await Post(h, seen, Bare[0].Path, Bare[0].Body, []));
    }

    [Fact]
    public async Task PartialRequestContextDefaults_KeepTheOtherFields()
    {
        // #1409: an endpoint / alias default with only a temperature (the enterprise server's admin defaults) keeps the model's recommended
        // top-k / top-p and the fallback's min-p instead of sampling the whole vocabulary.
        var context = new SharplightRequestContext
        {
            Defaults = new SharplightRequestDefaults { SamplingOverrides = new SamplingDefaults { Temperature = 0.2f, TopP = 0.9f } },
            ModelDefaults = new Dictionary<string, SharplightRequestDefaults>
            {
                ["m"] = new() { SamplingOverrides = new SamplingDefaults { Temperature = 0.4f } },
            },
        };
        var (h, seen) = await Create(new SamplingDefaults { Temperature = 0.6f, TopK = 20, TopP = 0.95f }, context: context);
        await using var _ = h;
        foreach (var (path, body, headers) in Bare)
        {
            var sampling = await Post(h, seen, path, body, headers);
            Assert.Equal((0.4f, 20, 0.9f, 0.05f), (sampling.Temperature, sampling.TopK, sampling.TopP, sampling.MinP));
        }

        var own = await Post(h, seen, "/v1/chat/completions", """{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":1,"top_k":5}""", []);
        Assert.Equal((1f, 5, 0.9f, 0.05f), (own.Temperature, own.TopK, own.TopP, own.MinP));
    }

    [Fact]
    public async Task PartialRequestContextDefaults_OverTheFallback_WhenTheModelRecommendsNone()
    {
        var context = new SharplightRequestContext { Defaults = new SharplightRequestDefaults { SamplingOverrides = new SamplingDefaults { Temperature = 0.2f } } };
        var (h, seen) = await Create(recommended: null, context: context);
        await using var _ = h;
        foreach (var (path, body, headers) in Bare)
        {
            var sampling = await Post(h, seen, path, body, headers);
            Assert.Equal((0.2f, 40, 0.95f, 0.05f), (sampling.Temperature, sampling.TopK, sampling.TopP, sampling.MinP));
        }
    }
}
