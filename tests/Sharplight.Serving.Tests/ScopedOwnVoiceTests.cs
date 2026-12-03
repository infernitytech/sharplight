using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Audio;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Speech;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A chat model's own voice with per-tenant voice libraries (#1222): <c>POST /v1/audio/voices</c> with such a model saves the voice in the request's library
/// (<see cref="SharplightRequestContext.VoiceLibrary"/>), and chat <c>audio.voice</c> finds saved names there only, so two tenants' voices of the same name stay
/// apart and one tenant cannot speak with another's voice.
/// </summary>
public sealed class ScopedOwnVoiceTests : IAsyncLifetime
{
    private readonly FakeChatSpeechOutput _voice = new();
    private readonly RecordingUsageObserver _usage = new();
    private readonly string _folder = Directory.CreateTempSubdirectory("voices-").FullName;
    private FakeBatchDecoder _decoder = null!;
    private InferenceEngine _engine = null!;
    private WebApplication _app = null!;
    private HttpClient _client = null!;

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private string Shared => Path.Combine(_folder, "shared");

    private string Tenant1 => Path.Combine(_folder, "t1");

    private string Tenant2 => Path.Combine(_folder, "t2");

    public async ValueTask InitializeAsync()
    {
        _decoder = new FakeBatchDecoder(2) { HiddenSize = 4 };
        _engine = new InferenceEngine(_decoder, new FakeTokenizer());
        var model = new ModelService(_engine, ApiHost.Template, new ModelServiceOptions { ModelName = "omni", DefaultMaxTokens = 256, SpeechOutput = _voice });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSingleton(new VoiceLibrary(Shared));
        builder.Services.AddSingleton<IUsageObserver>(_usage);
        builder.Services.AddSharplightServer(ApiHost.SingleModelHost(model), options => options.ServeHostModels = true);
        _app = builder.Build();
        _app.UseSharplightServer();
        var models = new Dictionary<string, string> { ["omni"] = "omni" };
        // Tenant 3 has saved voices off (#1225) although its context names tenant 1's library.
        foreach (var (tenant, library, off) in new[] { ("1", new VoiceLibrary(Tenant1), false), ("2", new VoiceLibrary(Tenant2) { MaxVoices = 1 }, false), ("3", new VoiceLibrary(Tenant1), true) })
        {
            _app.MapGroup($"/t{tenant}").MapSharplightServer(o =>
            {
                o.Operations = false;
                o.Admin = false;
                o.KeyValidator = new ScopeKeyValidator($"scope-{tenant}", $"key-{tenant}");
                o.Resolver = new ScopeResolver(new SharplightRequestContext { Models = models, VoiceLibrary = library, SavedVoicesDisabled = off });
            });
        }

        await _app.StartAsync();
        _client = _app.GetTestClient();
    }

    public async ValueTask DisposeAsync()
    {
        _client.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        _engine.Dispose();
        Directory.Delete(_folder, recursive: true);
    }

    private async Task<HttpResponseMessage> SendAsync(HttpMethod method, string path, string key, HttpContent? content = null)
    {
        using var request = new HttpRequestMessage(method, path) { Content = content };
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
        return await _client.SendAsync(request, Ct);
    }

    private Task<HttpResponseMessage> CreateAsync(int tenant, string name, int samples)
    {
        var wav = new MemoryStream();
        WavFile.Write(wav, new AudioBuffer(new float[samples], 8000));
        var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(wav.ToArray()), "file", "voice.wav" },
            { new StringContent("omni"), "model" },
            { new StringContent(name), "name" },
        };
        return SendAsync(HttpMethod.Post, $"/t{tenant}/v1/audio/voices", $"key-{tenant}", form);
    }

    private async Task<HttpResponseMessage> ChatAsync(int tenant, string voice)
    {
        _decoder.Script("hi");
        string body = $$$"""{"model":"omni","messages":[{"role":"user","content":"hi"}],"temperature":0,"modalities":["text","audio"],"audio":{"voice":"{{{voice}}}","format":"wav"}}""";
        return await SendAsync(HttpMethod.Post, $"/t{tenant}/v1/chat/completions", $"key-{tenant}", new StringContent(body, Encoding.UTF8, "application/json"));
    }

    private async Task<string[]> ListAsync(int tenant)
    {
        using var response = await SendAsync(HttpMethod.Get, $"/t{tenant}/v1/audio/voices", $"key-{tenant}");
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        using var json = JsonDocument.Parse(await response.Content.ReadAsStringAsync(Ct));
        return [.. json.RootElement.GetProperty("data").EnumerateArray().Select(voice => voice.GetProperty("name").GetString()!)];
    }

    [Fact]
    public async Task EachTenantTakesAndSpeaksWithItsOwnVoicesOfTheModel()
    {
        // Both tenants take a voice named "anna" (from different recordings): each lands in its own library, none in the shared one.
        using (var created = await CreateAsync(1, "anna", 8000))
        {
            string text = await created.Content.ReadAsStringAsync(Ct);
            Assert.True(created.StatusCode == HttpStatusCode.OK, text);
            Assert.Equal(FakeChatSpeechOutput.Family, JsonDocument.Parse(text).RootElement.GetProperty("architecture").GetString());
        }

        using (var created = await CreateAsync(2, "anna", 4000))
        {
            Assert.Equal(HttpStatusCode.OK, created.StatusCode);
        }

        Assert.Equal(8000, new VoiceLibrary(Tenant1).Load("anna").Tensors["mean"].ToFloats()[0]);
        Assert.Equal(4000, new VoiceLibrary(Tenant2).Load("anna").Tensors["mean"].ToFloats()[0]);
        Assert.Empty(new VoiceLibrary(Shared).List());
        Assert.Equal(["anna"], await ListAsync(1));

        // Chat audio.voice "anna" is each tenant's own voice.
        using (var spoken = await ChatAsync(1, "anna"))
        {
            Assert.True(spoken.StatusCode == HttpStatusCode.OK, await spoken.Content.ReadAsStringAsync(Ct));
        }

        using (var spoken = await ChatAsync(2, "anna"))
        {
            Assert.Equal(HttpStatusCode.OK, spoken.StatusCode);
        }

        Assert.Equal([("anna", Tenant1), ("anna", Tenant2)], _voice.Answers);

        // A voice only tenant 1 has is unknown to tenant 2 (400), and tenant 2's bounds apply to the model's voices too (409).
        using (var created = await CreateAsync(1, "bert", 8000))
        {
            Assert.Equal(HttpStatusCode.OK, created.StatusCode);
        }

        using (var unknown = await ChatAsync(2, "bert"))
        {
            Assert.Equal(HttpStatusCode.BadRequest, unknown.StatusCode);
        }

        using (var full = await CreateAsync(2, "carl", 8000))
        {
            Assert.Equal(HttpStatusCode.Conflict, full.StatusCode);
        }

        // With saved voices off the model's built-in voices still speak, saved names do not.
        using (var saved = await ChatAsync(3, "anna"))
        {
            Assert.Equal(HttpStatusCode.BadRequest, saved.StatusCode);
        }

        using (var builtIn = await ChatAsync(3, "warm"))
        {
            Assert.Equal(HttpStatusCode.OK, builtIn.StatusCode);
        }

        using (var created = await CreateAsync(3, "dora", 8000))
        {
            Assert.Equal(HttpStatusCode.NotFound, created.StatusCode);
        }

        Assert.Equal(("warm", null), _voice.Answers[^1]);
        Assert.Equal(["anna"], new VoiceLibrary(Tenant2).List());
        var creations = _usage.Usages.Where(usage => usage.Api == SharplightApiNames.AudioVoices && usage.StatusCode == 200).ToList();
        Assert.Contains(creations, usage => usage is { Scope: "scope-1", InputAudioSeconds: 1 });
        Assert.Contains(creations, usage => usage is { Scope: "scope-2", InputAudioSeconds: 0.5 });
    }
}
