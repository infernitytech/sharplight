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
/// <c>/v1/bio/embeddings</c>, <c>/v1/bio/predict</c>, <c>/v1/bio/variants</c> and <c>/v1/bio/contacts</c> over ESM-2 8M (<c>~/models/hf/esm2_t6_8M_UR50D</c>, skipped without its weights)
/// hosted as a task model the way <c>sharplight serve --model esm=PATH,task=bio-sequence</c> does: Sharplight.Hosting on the CPU, the server serving the
/// host's models. Compared with transformers' EsmForMaskedLM (Fixtures/esm2_t6_8M_UR50D.json, the reference of Embeddings.Tests' BioSequenceReferenceTests).
/// <c>/v1/bio/likelihood</c> over tiny-random-evo (a random StripedHyena, artifact <c>models/tiny-random-evo-issue-1849.tar.gz</c> in <c>~/models/hf</c>), compared
/// with the remote code's next-token log-probabilities (Fixtures/evo-tiny-random-evo.json, the reference of Embeddings.Tests' EvoReferenceTests).
/// </summary>
[Collection("RealModel")]
public sealed class BioSequenceApiRealTests
{
    private static readonly string s_model = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "esm2_t6_8M_UR50D");
    private static readonly string s_evo = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "tiny-random-evo");

    [Fact]
    public async Task ServesEmbeddingsPredictionsAndVariantScoresOfEsm2()
    {
        Assert.SkipUnless(Sharplight.Tests.ModelFiles.HasWeights(s_model), $"{s_model} (weights) not found");
        var ct = TestContext.Current.CancellationToken;
        using var fixture = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(AppContext.BaseDirectory, "Fixtures", "esm2_t6_8M_UR50D.json"), ct));
        var reference = fixture.RootElement;
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplight();
        builder.Services.AddSharplightHosting(options =>
        {
            options.ReserveBytes = 0;
            options.Defaults.Device = DeviceSpecifications.Cpu;
            options.Models.Add(new HostedModelOptions { Name = "esm", Path = s_model, Kind = HostedModelKind.TaskModel, Task = ModelKinds.BioSequence });
        });
        builder.Services.AddSharplightServer(options => options.ServeHostModels = true);
        await using var app = builder.Build();
        app.UseSharplightServer();
        app.MapSharplightServer();
        await app.StartAsync(ct);
        using var client = app.GetTestClient();

        async Task<(HttpStatusCode Status, JsonDocument Body)> Post(string path, object request)
        {
            using var response = await client.PostAsync(path, new StringContent(JsonSerializer.Serialize(request), Encoding.UTF8, "application/json"), ct);
            return (response.StatusCode, JsonDocument.Parse(await response.Content.ReadAsStringAsync(ct)));
        }

        // Embeddings: the mean over the residues matches transformers; per-residue rows on request.
        var sequences = reference.GetProperty("sequences").EnumerateArray().Select(s => s.GetString()!).ToArray();
        var (status, body) = await Post("/v1/bio/embeddings", new { model = "esm", sequences, residues = true });
        using (body)
        {
            Assert.True(status == HttpStatusCode.OK, body.RootElement.ToString());
            var data = body.RootElement.GetProperty("data");
            Assert.Equal(sequences.Length, data.GetArrayLength());
            for (int i = 0; i < sequences.Length; i++)
            {
                var expected = reference.GetProperty("embeddings")[i].EnumerateArray().Select(v => v.GetDouble()).ToArray();
                var actual = data[i].GetProperty("embedding").EnumerateArray().Select(v => v.GetDouble()).ToArray();
                Assert.True(Cosine(actual, expected) > 0.9999, $"sequence {i}: cosine {Cosine(actual, expected):F6}");
                var residues = data[i].GetProperty("residues");
                Assert.Equal(sequences[i].Length, residues.GetArrayLength());
                Assert.Equal(actual.Length, residues[0].GetArrayLength());
            }

            Assert.Equal(sequences.Sum(s => s.Length), body.RootElement.GetProperty("usage").GetProperty("tokens").GetInt64());
        }

        // Predictions: the masked positions, their top residues ordered with the reference's log-probability for the best one.
        string masked = reference.GetProperty("masked").GetString()!;
        (status, body) = await Post("/v1/bio/predict", new { model = "esm", sequence = masked, top_k = 3 });
        using (body)
        {
            Assert.True(status == HttpStatusCode.OK, body.RootElement.ToString());
            var vocabulary = reference.GetProperty("vocabulary").EnumerateArray().Select(v => v.GetString()!).ToList();
            var logProbs = reference.GetProperty("masked_log_probs");
            var positions = body.RootElement.GetProperty("positions");
            Assert.Equal(2, positions.GetArrayLength());
            foreach (var position in positions.EnumerateArray())
            {
                Assert.True(position.GetProperty("masked").GetBoolean());
                Assert.Equal("<mask>", position.GetProperty("residue").GetString());
                var top = position.GetProperty("top");
                Assert.Equal(3, top.GetArrayLength());
                Assert.True(top[0].GetProperty("probability").GetDouble() >= top[1].GetProperty("probability").GetDouble());
                int p = position.GetProperty("position").GetInt32() - 1;
                double expected = logProbs[p][vocabulary.IndexOf(top[0].GetProperty("residue").GetString()!)].GetDouble();
                Assert.True(Math.Abs(top[0].GetProperty("logprob").GetDouble() - expected) < 5e-3, $"position {p + 1}: {top[0]} vs {expected}");
            }

            string filled = body.RootElement.GetProperty("sequence").GetString()!;
            Assert.Equal(reference.GetProperty("unmasked").GetString()!.Length, filled.Length);
        }

        // Variant scores of both methods match transformers.
        string wildType = reference.GetProperty("unmasked").GetString()!;
        var variants = reference.GetProperty("variants").EnumerateArray().Select(v => v.GetString()!).ToArray();
        foreach (string method in new[] { "masked_marginal", "wild_type_marginal" })
        {
            (status, body) = await Post("/v1/bio/variants", new { model = "esm", sequence = wildType, variants, method });
            using (body)
            {
                Assert.True(status == HttpStatusCode.OK, body.RootElement.ToString());
                Assert.Equal(method, body.RootElement.GetProperty("method").GetString());
                var scores = body.RootElement.GetProperty("scores");
                for (int i = 0; i < variants.Length; i++)
                {
                    Assert.Equal(variants[i], scores[i].GetProperty("variant").GetString());
                    double expected = reference.GetProperty(method)[i].GetDouble();
                    Assert.True(Math.Abs(scores[i].GetProperty("score").GetDouble() - expected) < 1e-2, $"{method} {variants[i]}: {scores[i]} vs {expected}");
                }
            }
        }

        // Contacts: the map matches transformers' predict_contacts; the top pairs are the reference's most likely ones at separation ≥ 6.
        string contactSequence = reference.GetProperty("contact_sequences")[0].GetString()!;
        var expectedContacts = reference.GetProperty("contacts")[0].EnumerateArray().Select(row => row.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray();
        (status, body) = await Post("/v1/bio/contacts", new { model = "esm", sequence = contactSequence, top = 5 });
        using (body)
        {
            Assert.True(status == HttpStatusCode.OK, body.RootElement.ToString());
            int length = body.RootElement.GetProperty("length").GetInt32();
            Assert.Equal(contactSequence.Length, length);
            var rows = body.RootElement.GetProperty("contacts");
            double error = 0;
            for (int i = 0; i < length; i++)
            {
                for (int j = 0; j < length; j++)
                {
                    error = Math.Max(error, Math.Abs(rows[i][j].GetDouble() - expectedContacts[i][j]));
                }
            }

            Assert.True(error < 2e-3, $"max contact probability error {error:F5}");
            var top = body.RootElement.GetProperty("top");
            Assert.Equal(5, top.GetArrayLength());
            double best = Enumerable.Range(0, length).SelectMany(i => Enumerable.Range(i + 6, Math.Max(0, length - i - 6)).Select(j => expectedContacts[i][j])).Max();
            Assert.True(Math.Abs(top[0].GetProperty("probability").GetDouble() - best) < 2e-3, $"best pair {top[0]} vs {best}");
            Assert.True(top[0].GetProperty("j").GetInt32() - top[0].GetProperty("i").GetInt32() >= 6);
        }

        // Errors: a wild-type letter that differs, a malformed variant, an unknown model.
        (status, body) = await Post("/v1/bio/variants", new { model = "esm", sequence = "MKTAYIAK", variants = new[] { "A2R" } });
        body.Dispose();
        Assert.Equal(HttpStatusCode.BadRequest, status);
        (status, body) = await Post("/v1/bio/variants", new { model = "esm", sequence = "MKTAYIAK", variants = new[] { "2R" } });
        body.Dispose();
        Assert.Equal(HttpStatusCode.BadRequest, status);
        (status, body) = await Post("/v1/bio/embeddings", new { model = "nope", sequences = "MKTAYIAK" });
        body.Dispose();
        Assert.Equal(HttpStatusCode.NotFound, status);
        await app.StopAsync(ct);
    }

    [Fact]
    public async Task ServesSequenceLikelihoodsOfEvo()
    {
        Assert.SkipUnless(Sharplight.Tests.ModelFiles.HasWeights(s_evo), $"{s_evo} (weights) not found");
        var ct = TestContext.Current.CancellationToken;
        using var fixture = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(AppContext.BaseDirectory, "Fixtures", "evo-tiny-random-evo.json"), ct));
        var reference = fixture.RootElement;
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplight();
        builder.Services.AddSharplightHosting(options =>
        {
            options.ReserveBytes = 0;
            options.Defaults.Device = DeviceSpecifications.Cpu;
            options.Models.Add(new HostedModelOptions { Name = "evo", Path = s_evo, Kind = HostedModelKind.TaskModel, Task = ModelKinds.BioSequence });
        });
        builder.Services.AddSharplightServer(options => options.ServeHostModels = true);
        await using var app = builder.Build();
        app.UseSharplightServer();
        app.MapSharplightServer();
        await app.StartAsync(ct);
        using var client = app.GetTestClient();

        async Task<(HttpStatusCode Status, JsonDocument Body)> Post(string path, object request)
        {
            using var response = await client.PostAsync(path, new StringContent(JsonSerializer.Serialize(request), Encoding.UTF8, "application/json"), ct);
            return (response.StatusCode, JsonDocument.Parse(await response.Content.ReadAsStringAsync(ct)));
        }

        // Σ log p(token | prefix) over every token but the first, as the remote code computes it.
        var sequences = reference.GetProperty("sequences").EnumerateArray().ToList();
        var texts = sequences.Select(s => s.GetProperty("text").GetString()!).ToArray();
        var (status, body) = await Post("/v1/bio/likelihood", new { model = "evo", sequences = texts });
        using (body)
        {
            Assert.True(status == HttpStatusCode.OK, body.RootElement.ToString());
            Assert.Equal("bio.likelihood", body.RootElement.GetProperty("object").GetString());
            var data = body.RootElement.GetProperty("data");
            Assert.Equal(texts.Length, data.GetArrayLength());
            long tokens = 0;
            for (int i = 0; i < texts.Length; i++)
            {
                var expected = sequences[i].GetProperty("token_log_probs").EnumerateArray().Select(v => v.GetDouble()).ToArray();
                int scored = data[i].GetProperty("scored_tokens").GetInt32();
                Assert.Equal(expected.Length, scored);
                double sum = data[i].GetProperty("log_likelihood").GetDouble();
                Assert.True(Math.Abs(sum - expected.Sum()) / expected.Length < 1e-3, $"sequence {i}: {sum} vs {expected.Sum()}");
                Assert.Equal(sum / scored, data[i].GetProperty("mean_log_likelihood").GetDouble(), 1e-9);
                tokens += scored + 1;
            }

            Assert.Equal(tokens, body.RootElement.GetProperty("usage").GetProperty("tokens").GetInt64());
        }

        // Variant scores default to the log-likelihood ratio; masked predictions and contacts are refused.
        var variants = reference.GetProperty("variants");
        var items = variants.GetProperty("items").EnumerateArray().ToList();
        (status, body) = await Post("/v1/bio/variants", new { model = "evo", sequence = variants.GetProperty("wild_type").GetString(), variants = items.Select(v => v.GetProperty("variant").GetString()).ToArray() });
        using (body)
        {
            Assert.True(status == HttpStatusCode.OK, body.RootElement.ToString());
            Assert.Equal("log_likelihood_ratio", body.RootElement.GetProperty("method").GetString());
            double wildType = variants.GetProperty("wild_type_sum_log_prob").GetDouble();
            var scores = body.RootElement.GetProperty("scores");
            for (int i = 0; i < items.Count; i++)
            {
                double expected = items[i].GetProperty("sum_log_prob").GetDouble() - wildType;
                Assert.True(Math.Abs(scores[i].GetProperty("score").GetDouble() - expected) < 0.1, $"{items[i]}: {scores[i]}");
            }
        }

        (status, body) = await Post("/v1/bio/predict", new { model = "evo", sequence = "ACGT" });
        body.Dispose();
        Assert.Equal(HttpStatusCode.BadRequest, status);
        (status, body) = await Post("/v1/bio/contacts", new { model = "evo", sequence = "ACGTACGT" });
        body.Dispose();
        Assert.Equal(HttpStatusCode.BadRequest, status);
        await app.StopAsync(ct);
    }

    private static double Cosine(double[] a, double[] b)
    {
        double dot = 0;
        double na = 0;
        double nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }

        return dot / Math.Sqrt(na * nb);
    }
}
