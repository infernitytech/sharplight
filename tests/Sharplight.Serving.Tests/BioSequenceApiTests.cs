using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// <c>/v1/bio/contacts</c> over a fake protein model hosted as a task model of the server's host: the map, the most likely pairs, errors
/// (no contact head, too long, bad parameters); <c>/v1/bio/likelihood</c> over a fake causal DNA model and the 400s of the endpoints a causal model
/// lacks (predict, contacts) or a masked model lacks (likelihood). The other <c>/v1/bio/*</c> endpoints run against ESM-2 in <see cref="BioSequenceApiRealTests"/>.
/// </summary>
public sealed class BioSequenceApiTests : IAsyncLifetime
{
    private readonly FakeBioSequenceModel _contacts = new();
    private readonly FakeBioSequenceModel _noHead = new() { PredictsContacts = false };
    private readonly FakeBioSequenceModel _causal = new() { PredictsContacts = false, IsCausal = true };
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
        builder.Services.AddSingleton(new BioSequenceApiOptions { MaxTopContacts = 50 });
        _app = builder.Build();
        _app.UseSharplightServer();
        _app.MapSharplightServer();
        await _app.StartAsync();
        _client = _app.GetTestClient();
        Register("esm", _contacts);
        Register("esm1v", _noHead);
        Register("evo", _causal);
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

    private Task<(HttpStatusCode Status, JsonElement Body)> Post(string json) => Post("/v1/bio/contacts", json);

    private async Task<(HttpStatusCode Status, JsonElement Body)> Post(string path, string json)
    {
        using var response = await _client.PostAsync(path, new StringContent(json, Encoding.UTF8, "application/json"), TestContext.Current.CancellationToken);
        string text = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        return (response.StatusCode, JsonDocument.Parse(text).RootElement.Clone());
    }

    private static string? Param(JsonElement body)
        => body.GetProperty("error").TryGetProperty("param", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() : null;

    [Fact]
    public async Task ReturnsTheMapRowMajorWithUsage()
    {
        var (status, body) = await Post("""{"model":"esm","sequence":"MKTAYIAKQR"}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("bio.contacts", body.GetProperty("object").GetString());
        Assert.Equal("esm", body.GetProperty("model").GetString());
        Assert.Equal(10, body.GetProperty("length").GetInt32());
        var rows = body.GetProperty("contacts");
        Assert.Equal(10, rows.GetArrayLength());
        for (int i = 0; i < 10; i++)
        {
            Assert.Equal(10, rows[i].GetArrayLength());
            for (int j = 0; j < 10; j++)
            {
                Assert.Equal(1.0 / (1 + Math.Abs(i - j)), rows[i][j].GetDouble(), 1e-6);
            }
        }

        Assert.False(body.TryGetProperty("top", out _));
        Assert.Equal(10, body.GetProperty("usage").GetProperty("tokens").GetInt32());
        Assert.Equal("MKTAYIAKQR", Assert.Single(_contacts.ContactCalls));
    }

    [Fact]
    public async Task ListsTheMostLikelyPairsAtTheMinimumSeparation()
    {
        // 1 / (1 + |i − j|): the best pairs at separation ≥ 6 are the |i − j| = 6 ones (ties in position order), then |i − j| = 7.
        var (status, body) = await Post("""{"model":"esm","sequence":"MKTAYIAKQR","top":5,"map":false}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.False(body.TryGetProperty("contacts", out _));
        var top = body.GetProperty("top").EnumerateArray().Select(p => (p.GetProperty("i").GetInt32(), p.GetProperty("j").GetInt32(), p.GetProperty("probability").GetDouble())).ToList();
        Assert.Equal([(1, 7), (2, 8), (3, 9), (4, 10), (1, 8)], top.Select(p => (p.Item1, p.Item2)));
        Assert.Equal(1.0 / 7, top[0].Item3, 1e-6);
        Assert.Equal(1.0 / 8, top[4].Item3, 1e-6);

        // A smaller separation; more pairs asked than exist lists all of them.
        (status, body) = await Post("""{"model":"esm","sequence":"MKTA","top":50,"min_separation":1}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal(4, body.GetProperty("contacts").GetArrayLength());
        Assert.Equal(6, body.GetProperty("top").GetArrayLength());
        Assert.Equal(1, body.GetProperty("top")[0].GetProperty("i").GetInt32());
        Assert.Equal(2, body.GetProperty("top")[0].GetProperty("j").GetInt32());
    }

    [Fact]
    public async Task RefusesModelsWithoutAContactHead()
    {
        var (status, body) = await Post("""{"model":"esm1v","sequence":"MKTAYIAK"}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("model", Param(body));
        Assert.Contains("contact", body.GetProperty("error").GetProperty("message").GetString(), StringComparison.Ordinal);
        Assert.Empty(_noHead.ContactCalls);
    }

    [Fact]
    public async Task RefusesTooLongSequencesAndBadParameters()
    {
        var (status, body) = await Post($$"""{"model":"esm","sequence":"{{new string('A', 65)}}"}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("context_length_exceeded", body.GetProperty("error").GetProperty("code").GetString());

        (status, body) = await Post("""{"model":"esm","sequence":"MKTA","top":51}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("top", Param(body));

        (status, body) = await Post("""{"model":"esm","sequence":"MKTA","min_separation":0}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("min_separation", Param(body));

        (status, body) = await Post("""{"model":"esm","sequence":"MKTA","map":false}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);

        (status, body) = await Post("""{"model":"esm","sequence":""}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("sequence", Param(body));

        (status, _) = await Post("""{"model":"nope","sequence":"MKTA"}""");
        Assert.Equal(HttpStatusCode.NotFound, status);
        Assert.Empty(_contacts.ContactCalls);
    }
    [Fact]
    public async Task ScoresSequenceLikelihoodsOfCausalModels()
    {
        var (status, body) = await Post("/v1/bio/likelihood", """{"model":"evo","sequences":["ACGTACGT","AC","A"]}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("bio.likelihood", body.GetProperty("object").GetString());
        Assert.Equal("evo", body.GetProperty("model").GetString());
        var data = body.GetProperty("data");
        Assert.Equal(3, data.GetArrayLength());
        int[] scored = [7, 1, 0];
        for (int i = 0; i < 3; i++)
        {
            Assert.Equal(i, data[i].GetProperty("index").GetInt32());
            Assert.Equal(scored[i], data[i].GetProperty("scored_tokens").GetInt32());
            Assert.Equal(-scored[i] * Math.Log(4), data[i].GetProperty("log_likelihood").GetDouble(), 1e-9);
            Assert.Equal(scored[i] == 0 ? 0 : -Math.Log(4), data[i].GetProperty("mean_log_likelihood").GetDouble(), 1e-9);
        }

        // Every token runs through the model (the scored ones plus each sequence's first).
        Assert.Equal(11, body.GetProperty("usage").GetProperty("tokens").GetInt64());
        Assert.Equal(["ACGTACGT", "AC", "A"], _causal.LikelihoodCalls);

        // A single string is one sequence.
        (status, body) = await Post("/v1/bio/likelihood", """{"model":"evo","sequences":"ACG"}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal(2, Assert.Single(body.GetProperty("data").EnumerateArray()).GetProperty("scored_tokens").GetInt32());
    }

    [Fact]
    public async Task LikelihoodRefusesMaskedModelsAndBadRequests()
    {
        var (status, body) = await Post("/v1/bio/likelihood", """{"model":"esm","sequences":["MKTA"]}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("model", Param(body));
        Assert.Contains("causal", body.GetProperty("error").GetProperty("message").GetString(), StringComparison.Ordinal);

        (status, body) = await Post("/v1/bio/likelihood", """{"model":"evo","sequences":[]}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("sequences", Param(body));

        (status, body) = await Post("/v1/bio/likelihood", """{"model":"evo","sequences":["ACGT",3]}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("sequences", Param(body));

        (status, _) = await Post("/v1/bio/likelihood", """{"model":"nope","sequences":["ACGT"]}""");
        Assert.Equal(HttpStatusCode.NotFound, status);
        Assert.Empty(_causal.LikelihoodCalls);
    }

    [Fact]
    public async Task CausalModelsPredictNoResiduesOrContacts()
    {
        var (status, body) = await Post("/v1/bio/predict", """{"model":"evo","sequence":"ACGT"}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("model", Param(body));
        Assert.Contains("/v1/bio/likelihood", body.GetProperty("error").GetProperty("message").GetString(), StringComparison.Ordinal);

        (status, body) = await Post("""{"model":"evo","sequence":"ACGTACGT"}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("model", Param(body));
        Assert.Contains("causal", body.GetProperty("error").GetProperty("message").GetString(), StringComparison.Ordinal);
        Assert.Empty(_causal.ContactCalls);
    }
}
