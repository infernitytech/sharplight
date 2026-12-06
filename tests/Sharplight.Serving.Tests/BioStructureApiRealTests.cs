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
using Sharplight.Models;

namespace Sharplight.Serving.Tests;

/// <summary>
/// <c>/v1/bio/structure</c> over ESMFold (<c>~/models/hf/esmfold_v1</c>, 15.7 GB; skipped without its weights) hosted as a task model the way
/// <c>sharplight serve --model esmfold=PATH,task=protein-structure</c> does: Sharplight.Hosting on the CPU, the server serving the host's models. One trunk
/// pass (<c>"recycles": 0</c>) of the shortest sequence of Embeddings.Tests' Fixtures/esmfold_v1.json (transformers' EsmForProteinFolding) compared on the
/// per-residue pLDDT, pTM and aligned error, the PDB's atom records with the reference's.
/// </summary>
[Collection("RealModel")]
public sealed class BioStructureApiRealTests
{
    private static readonly string s_model = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "esmfold_v1");

    [Fact]
    public async Task ServesEsmFoldStructures()
    {
        Assert.SkipUnless(Sharplight.Tests.ModelFiles.HasWeights(s_model), $"{s_model} (weights) not found");
        var ct = TestContext.Current.CancellationToken;
        using var fixture = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(AppContext.BaseDirectory, "Fixtures", "esmfold_v1.json"), ct));
        var reference = fixture.RootElement.GetProperty("sequences").EnumerateArray().OrderBy(e => e.GetProperty("sequence").GetString()!.Length).First();
        string sequence = reference.GetProperty("sequence").GetString()!;
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplight();
        builder.Services.AddSharplightHosting(options =>
        {
            options.ReserveBytes = 0;
            options.Defaults.Device = DeviceSpecifications.Cpu;
            options.Models.Add(new HostedModelOptions { Name = "esmfold", Path = s_model, Kind = HostedModelKind.TaskModel, Task = ModelKinds.ProteinStructure });
        });
        builder.Services.AddSharplightServer(options => options.ServeHostModels = true);
        await using var app = builder.Build();
        app.UseSharplightServer();
        app.MapSharplightServer();
        await app.StartAsync(ct);
        using var client = app.GetTestClient();
        client.Timeout = TimeSpan.FromMinutes(30);

        string json = JsonSerializer.Serialize(new { model = "esmfold", sequence, recycles = 0, pae = true });
        using var response = await client.PostAsync("/v1/bio/structure", new StringContent(json, Encoding.UTF8, "application/json"), ct);
        using var document = JsonDocument.Parse(await response.Content.ReadAsStringAsync(ct));
        var body = document.RootElement;
        Assert.True(response.StatusCode == HttpStatusCode.OK, body.ToString());
        int n = sequence.Length;
        Assert.Equal(n, body.GetProperty("length").GetInt32());
        Assert.Equal(0, body.GetProperty("recycles").GetInt32());

        // Per-residue pLDDT is the Cα atom's (slot 1 of 37), 0-100; the reference stores 0-1.
        var expected = reference.GetProperty("no_recycles");
        var expectedPlddt = expected.GetProperty("plddt").EnumerateArray().Select(r => 100 * r[1].GetDouble()).ToArray();
        var plddt = body.GetProperty("plddt").EnumerateArray().Select(p => p.GetDouble()).ToArray();
        Assert.Equal(n, plddt.Length);
        double plddtError = plddt.Zip(expectedPlddt, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(plddtError < 0.5, $"max residue pLDDT error {plddtError:F3}");
        Assert.Equal(expected.GetProperty("ptm").GetDouble(), body.GetProperty("ptm").GetDouble(), 5e-3);
        var pae = body.GetProperty("pae").EnumerateArray().SelectMany(r => r.EnumerateArray()).Select(v => v.GetDouble()).ToArray();
        var expectedPae = expected.GetProperty("pae").EnumerateArray().SelectMany(r => r.EnumerateArray()).Select(v => v.GetDouble()).ToArray();
        Assert.Equal(n * n, pae.Length);
        double paeError = pae.Zip(expectedPae, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(paeError < 0.1, $"max aligned error error {paeError:F3} Å");

        // The PDB has the reference's atom records (serial, atom name, residue, chain, number); the reference PDB is of the recycled structure,
        // which has the same atoms.
        static List<string> Atoms(string pdb) => [.. pdb.Split('\n').Where(l => l.StartsWith("ATOM", StringComparison.Ordinal)).Select(l => l[..26])];
        Assert.Equal(Atoms(reference.GetProperty("pdb").GetString()!), Atoms(body.GetProperty("pdb").GetString()!));
        Assert.Equal(n, body.GetProperty("usage").GetProperty("tokens").GetInt32());
        TestContext.Current.TestOutputHelper?.WriteLine($"esmfold over HTTP, {n} residues, one pass: pLDDT err {plddtError:F3}, PAE err {paeError:F3}");
    }
}
