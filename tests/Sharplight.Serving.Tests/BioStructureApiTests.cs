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
/// <c>/v1/bio/structure</c> over a fake structure predictor hosted as a task model of the server's host: the PDB, pLDDT, pTM and the aligned error,
/// recycles, the usage name and errors (too long for the server or the model, bad recycles, a model of another kind). The real ESMFold row is in
/// <see cref="BioStructureApiRealTests"/>.
/// </summary>
public sealed class BioStructureApiTests : IAsyncLifetime
{
    private readonly FakeProteinStructurePredictor _fold = new();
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
        builder.Services.AddSingleton(new BioSequenceApiOptions { MaxStructureResidues = 40, MaxRecycles = 6 });
        _app = builder.Build();
        _app.UseSharplightServer();
        _app.MapSharplightServer();
        await _app.StartAsync();
        _client = _app.GetTestClient();
        Register("esmfold", _fold);
        Register("esm", new FakeBioSequenceModel());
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

    private async Task<(HttpStatusCode Status, JsonElement Body)> Post(string json)
    {
        using var response = await _client.PostAsync("/v1/bio/structure", new StringContent(json, Encoding.UTF8, "application/json"), TestContext.Current.CancellationToken);
        string text = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        return (response.StatusCode, JsonDocument.Parse(text).RootElement.Clone());
    }

    private static string? Param(JsonElement body)
        => body.GetProperty("error").TryGetProperty("param", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() : null;

    [Fact]
    public async Task ReturnsThePdbAndTheConfidence()
    {
        var (status, body) = await Post("""{"model":"esmfold","sequence":"mktay iakqr"}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("bio.structure", body.GetProperty("object").GetString());
        Assert.Equal("esmfold", body.GetProperty("model").GetString());
        Assert.Equal(10, body.GetProperty("length").GetInt32());
        Assert.Equal("MKTAYIAKQR", body.GetProperty("sequence").GetString());
        Assert.Equal(3, body.GetProperty("recycles").GetInt32());
        Assert.Equal(0.53, body.GetProperty("ptm").GetDouble(), 1e-6);
        var plddt = body.GetProperty("plddt").EnumerateArray().Select(p => p.GetDouble()).ToArray();
        Assert.Equal([.. Enumerable.Range(0, 10).Select(i => 90.0 - i)], plddt);
        Assert.Equal(85.5, body.GetProperty("mean_plddt").GetDouble(), 1e-4);
        Assert.False(body.TryGetProperty("pae", out _));

        // The PDB: four backbone atoms per residue (N, CA, C, O), chain A, the residue's pLDDT as B-factor.
        string pdb = body.GetProperty("pdb").GetString()!;
        var atoms = pdb.Split('\n').Where(l => l.StartsWith("ATOM", StringComparison.Ordinal)).ToList();
        Assert.Equal(40, atoms.Count);
        var alpha = atoms.Where(l => l[12..16].Trim() == "CA").ToList();
        Assert.Equal(10, alpha.Count);
        Assert.Equal("MET", alpha[0][17..20]);
        Assert.Equal(90.0, double.Parse(alpha[0][60..66], System.Globalization.CultureInfo.InvariantCulture), 1e-6);
        Assert.Equal(81.0, double.Parse(alpha[9][60..66], System.Globalization.CultureInfo.InvariantCulture), 1e-6);
        Assert.Equal(10, body.GetProperty("usage").GetProperty("tokens").GetInt32());
        Assert.Equal(("MKTAYIAKQR", (int?)null), Assert.Single(_fold.Calls));
    }

    [Fact]
    public async Task ReturnsTheAlignedErrorAndPassesTheRecycles()
    {
        var (status, body) = await Post("""{"model":"esmfold","sequence":"MKTAY","recycles":0,"pae":true}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal(0, body.GetProperty("recycles").GetInt32());
        Assert.Equal(0.5, body.GetProperty("ptm").GetDouble(), 1e-6);
        var rows = body.GetProperty("pae");
        Assert.Equal(5, rows.GetArrayLength());
        for (int i = 0; i < 5; i++)
        {
            Assert.Equal(5, rows[i].GetArrayLength());
            for (int j = 0; j < 5; j++)
            {
                Assert.Equal(Math.Abs(i - j) + 1, rows[i][j].GetDouble(), 1e-6);
            }
        }

        Assert.Equal(("MKTAY", (int?)0), Assert.Single(_fold.Calls));
    }

    [Fact]
    public async Task RefusesTooLongSequencesBadRecyclesAndOtherKinds()
    {
        // Longer than the server's limit (40): refused before the model runs.
        var (status, body) = await Post($$"""{"model":"esmfold","sequence":"{{new string('A', 41)}}"}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("context_length_exceeded", body.GetProperty("error").GetProperty("code").GetString());
        Assert.Equal("sequence", Param(body));

        // Within the server's limit but longer than the model's (here 30): the client's ArgumentException is a 400 too.
        _fold.MaxSequenceLength = 30;
        (status, body) = await Post($$"""{"model":"esmfold","sequence":"{{new string('A', 31)}}"}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("context_length_exceeded", body.GetProperty("error").GetProperty("code").GetString());

        (status, body) = await Post("""{"model":"esmfold","sequence":"MKTA","recycles":7}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("recycles", Param(body));

        (status, body) = await Post("""{"model":"esmfold","sequence":"MKTA","recycles":-1}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("recycles", Param(body));

        (status, body) = await Post("""{"model":"esmfold","sequence":""}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("sequence", Param(body));

        (status, body) = await Post("""{"sequence":"MKTA"}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("model", Param(body));

        // A protein language model is not a structure predictor (the host's "not a ... model" answer).
        (status, body) = await Post("""{"model":"esm","sequence":"MKTA"}""");
        Assert.Equal(HttpStatusCode.NotFound, status);
        Assert.Contains("protein structure", body.GetProperty("error").GetProperty("message").GetString(), StringComparison.Ordinal);

        (status, _) = await Post("""{"model":"nope","sequence":"MKTA"}""");
        Assert.Equal(HttpStatusCode.NotFound, status);
        Assert.Empty(_fold.Calls);
    }

    [Fact]
    public void HasItsUsageName()
        => Assert.Equal(SharplightApiNames.BioStructure, SharplightApiNames.Of("/v1/bio/structure"));
}
