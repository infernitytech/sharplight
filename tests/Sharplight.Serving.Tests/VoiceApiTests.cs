using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Audio;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Speech;

namespace Sharplight.Serving.Tests;

/// <summary>
/// <c>/v1/audio/voices</c> (#1163): a voice taken from a recording by a host model is saved in the server's voice library, listed, used by name in
/// <c>/v1/audio/speech</c> (as the saved profile) and deleted.
/// </summary>
public sealed class VoiceApiTests : IAsyncLifetime
{
    private readonly FakeVoiceCloningSynthesizer _cloner = new();
    private readonly FakeSpeechSynthesizer _plain = new();
    private readonly string _folder = Directory.CreateTempSubdirectory("voices-").FullName;
    private ModelHost _host = null!;
    private WebApplication _app = null!;
    private HttpClient _client = null!;

    public async ValueTask InitializeAsync()
    {
        _host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        _host.Register(new ModelRegistration { Name = "cloning", Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new FakeTaskLoaded(_cloner)) });
        _host.Register(new ModelRegistration { Name = "plain", Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new FakeTaskLoaded(_plain)) });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSingleton(new VoiceLibrary(_folder));
        builder.Services.AddSharplightServer(_host, options => options.ServeHostModels = true);
        _app = builder.Build();
        _app.UseSharplightServer();
        _app.MapSharplightServer();
        await _app.StartAsync();
        _client = _app.GetTestClient();
    }

    public async ValueTask DisposeAsync()
    {
        _client.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        _host.Dispose();
        Directory.Delete(_folder, recursive: true);
    }

    private async Task<HttpResponseMessage> Create(string model, string name)
    {
        var wav = new MemoryStream();
        WavFile.Write(wav, new AudioBuffer(new float[8000], 8000));
        var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(wav.ToArray()), "file", "voice.wav" },
            { new StringContent(model), "model" },
            { new StringContent(name), "name" },
            { new StringContent("hello there"), "reference_text" },
        };
        return await _client.PostAsync("/v1/audio/voices", form, TestContext.Current.CancellationToken);
    }

    [Fact]
    public async Task SavesListsSpeaksWithAndDeletesAVoice()
    {
        var created = await Create("cloning", "anna");
        string body = await created.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        Assert.True(created.StatusCode == HttpStatusCode.OK, body);
        using (var json = JsonDocument.Parse(body))
        {
            Assert.Equal("anna", json.RootElement.GetProperty("name").GetString());
            Assert.Equal(FakeVoiceCloningSynthesizer.Family, json.RootElement.GetProperty("architecture").GetString());
            Assert.Equal("cloning", json.RootElement.GetProperty("model").GetString());
        }

        var saved = new VoiceLibrary(_folder).Load("anna");
        Assert.Equal("hello there", saved.ReferenceText);
        Assert.Equal([8000], saved.Tensors["samples"].ToInts());

        var list = await _client.GetStringAsync("/v1/audio/voices?architecture=" + FakeVoiceCloningSynthesizer.Family, TestContext.Current.CancellationToken);
        using (var json = JsonDocument.Parse(list))
        {
            Assert.Equal(["anna"], json.RootElement.GetProperty("data").EnumerateArray().Select(v => v.GetProperty("name").GetString()));
        }

        var speech = await _client.PostAsync("/v1/audio/speech", new StringContent("""{"model":"cloning","input":"hi","voice":"anna"}""", Encoding.UTF8, "application/json"),
            TestContext.Current.CancellationToken);
        Assert.Equal(HttpStatusCode.OK, speech.StatusCode);
        Assert.Equal("anna", _cloner.LastVoice?.Profile?.Name);

        // Built-in voices stay names.
        await _client.PostAsync("/v1/audio/speech", new StringContent("""{"model":"cloning","input":"hi","voice":"builtin"}""", Encoding.UTF8, "application/json"),
            TestContext.Current.CancellationToken);
        Assert.Equal("builtin", _cloner.LastVoice?.Name);

        var deleted = await _client.DeleteAsync("/v1/audio/voices/anna", TestContext.Current.CancellationToken);
        Assert.Equal(HttpStatusCode.OK, deleted.StatusCode);
        Assert.False(new VoiceLibrary(_folder).Contains("anna"));
        Assert.Equal(HttpStatusCode.NotFound, (await _client.DeleteAsync("/v1/audio/voices/anna", TestContext.Current.CancellationToken)).StatusCode);
    }

    [Fact]
    public async Task RefusesModelsThatTakeNoVoicesAndBuiltInNames()
    {
        Assert.Equal(HttpStatusCode.NotFound, (await Create("plain", "anna")).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await Create("cloning", "builtin")).StatusCode);
        Assert.Empty(new VoiceLibrary(_folder).List());
    }
}
