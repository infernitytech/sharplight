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

namespace Sharplight.Serving.Tests;

/// <summary>
/// <c>/v1/classify/entities</c> over a GLiNER checkpoint hosted as a task model without a task kind (#833): the host detects
/// <c>entity-extraction</c> from the model's <c>extract_entities</c> graph. Uses <c>~/models/hf/gliner/tiny-random-gliner</c> (artifact
/// <c>models/gliner-issue-771.tar.gz</c>, skipped without it) on the CPU; its weights are random, so the test checks the wiring, not the entities.
/// </summary>
[Collection("RealModel")]
public sealed class EntityExtractionRealTests
{
    private static readonly string s_model = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "gliner", "tiny-random-gliner");

    [Fact]
    public async Task HostedGlinerWithoutATaskKindServesEntityExtraction()
    {
        Assert.SkipUnless(Directory.Exists(s_model), $"{s_model} not found");
        var ct = TestContext.Current.CancellationToken;
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplight();
        builder.Services.AddSharplightHosting(options =>
        {
            options.ReserveBytes = 0;
            options.Defaults.Device = DeviceSpecifications.Cpu;
            options.Models.Add(new HostedModelOptions { Name = "gliner", Path = s_model, Kind = HostedModelKind.TaskModel });
        });
        builder.Services.AddSharplightServer(options => options.ServeHostModels = true);
        await using var app = builder.Build();
        app.UseSharplightServer();
        app.MapSharplightServer();
        await app.StartAsync(ct);
        using var client = app.GetTestClient();

        const string Text = "Cristiano Ronaldo was born in Funchal, Portugal.";
        string json = JsonSerializer.Serialize(new { model = "gliner", input = new[] { Text, "no entities" }, labels = new[] { "person", "location" }, threshold = 0.0 });
        using var response = await client.PostAsync("/v1/classify/entities", new StringContent(json, Encoding.UTF8, "application/json"), ct);
        string body = await response.Content.ReadAsStringAsync(ct);
        Assert.True(response.StatusCode == HttpStatusCode.OK, body);
        using var document = JsonDocument.Parse(body);
        var data = document.RootElement.GetProperty("data");
        Assert.Equal(2, data.GetArrayLength());

        // At threshold 0 every kept span is reported; each lies in the text and is labelled with a requested type.
        var entities = data[0].GetProperty("entities");
        Assert.NotEqual(0, entities.GetArrayLength());
        foreach (var entity in entities.EnumerateArray())
        {
            int start = entity.GetProperty("start").GetInt32(), end = entity.GetProperty("end").GetInt32();
            Assert.Equal(Text[start..end], entity.GetProperty("text").GetString());
            Assert.Contains(entity.GetProperty("label").GetString(), new[] { "person", "location" });
        }

        await app.StopAsync(ct);
    }
}
