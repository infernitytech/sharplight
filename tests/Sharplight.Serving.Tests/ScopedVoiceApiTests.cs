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
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Speech;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Per-tenant voice libraries (#1206): a request context's <see cref="SharplightRequestContext.VoiceLibrary"/> replaces the application's library for
/// <c>/v1/audio/voices</c> and the saved names of <c>/v1/audio/speech</c>, so one tenant cannot list, use or delete another's voices; a bounded library refuses
/// a voice beyond its bounds with 409; usage is reported as <c>audio.voices</c> with the recording as input audio.
/// </summary>
public sealed class ScopedVoiceApiTests : IAsyncLifetime
{
    private readonly FakeVoiceCloningSynthesizer _cloner = new();
    private readonly RecordingUsageObserver _usage = new();
    private readonly string _folder = Directory.CreateTempSubdirectory("voices-").FullName;
    private ModelHost _host = null!;
    private WebApplication _app = null!;
    private HttpClient _client = null!;

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private string Shared => Path.Combine(_folder, "shared");

    private string Tenant1 => Path.Combine(_folder, "t1");

    private string Tenant2 => Path.Combine(_folder, "t2");

    public async ValueTask InitializeAsync()
    {
        _host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        _host.Register(new ModelRegistration { Name = "cloning", Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new FakeTaskLoaded(_cloner)) });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSingleton(new VoiceLibrary(Shared));
        builder.Services.AddSingleton<IUsageObserver>(_usage);
        builder.Services.AddSharplightServer(_host, options => options.ServeHostModels = true);
        _app = builder.Build();
        _app.UseSharplightServer();
        var models = new Dictionary<string, string> { ["cloning"] = "cloning" };
        _app.MapGroup("/t1").MapSharplightServer(o =>
        {
            o.Operations = false;
            o.Admin = false;
            o.KeyValidator = new ScopeKeyValidator("scope-1", "key-1");
            o.Resolver = new ScopeResolver(new SharplightRequestContext { Models = models, VoiceLibrary = new VoiceLibrary(Tenant1) { MaxVoices = 1 } });
        });
        _app.MapGroup("/t2").MapSharplightServer(o =>
        {
            o.Operations = false;
            o.Admin = false;
            o.KeyValidator = new ScopeKeyValidator("scope-2", "key-2");
            o.Resolver = new ScopeResolver(new SharplightRequestContext { Models = models, VoiceLibrary = new VoiceLibrary(Tenant2) { MaxBytes = 1 } });
        });
        _app.MapGroup("/shared").MapSharplightServer(o =>
        {
            o.Operations = false;
            o.Admin = false;
            o.KeyValidator = new ScopeKeyValidator("scope-3", "key-3");
            o.Resolver = new ScopeResolver(new SharplightRequestContext { Models = models });
        });
        _app.MapGroup("/off").MapSharplightServer(o =>
        {
            o.Operations = false;
            o.Admin = false;
            o.KeyValidator = new ScopeKeyValidator("scope-4", "key-4");
            o.Resolver = new ScopeResolver(new SharplightRequestContext { Models = models, SavedVoicesDisabled = true });
        });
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

    private async Task<HttpResponseMessage> SendAsync(HttpMethod method, string path, string key, HttpContent? content = null)
    {
        using var request = new HttpRequestMessage(method, path) { Content = content };
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
        return await _client.SendAsync(request, Ct);
    }

    private Task<HttpResponseMessage> CreateAsync(string tenant, string key, string name)
    {
        var wav = new MemoryStream();
        WavFile.Write(wav, new AudioBuffer(new float[8000], 8000));
        var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(wav.ToArray()), "file", "voice.wav" },
            { new StringContent("cloning"), "model" },
            { new StringContent(name), "name" },
        };
        return SendAsync(HttpMethod.Post, $"/{tenant}/v1/audio/voices", key, form);
    }

    private async Task<string[]> ListAsync(string tenant, string key)
    {
        using var response = await SendAsync(HttpMethod.Get, $"/{tenant}/v1/audio/voices", key);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        using var json = JsonDocument.Parse(await response.Content.ReadAsStringAsync(Ct));
        return [.. json.RootElement.GetProperty("data").EnumerateArray().Select(voice => voice.GetProperty("name").GetString()!)];
    }

    [Fact]
    public async Task EachTenantSeesUsesAndDeletesOnlyItsOwnVoices()
    {
        using (var created = await CreateAsync("t1", "key-1", "anna"))
        {
            Assert.True(created.StatusCode == HttpStatusCode.OK, await created.Content.ReadAsStringAsync(Ct));
        }

        Assert.True(new VoiceLibrary(Tenant1).Contains("anna"));
        Assert.False(new VoiceLibrary(Shared).Contains("anna"));
        Assert.Equal(["anna"], await ListAsync("t1", "key-1"));
        Assert.Empty(await ListAsync("t2", "key-2"));

        // Tenant 2 cannot speak with tenant 1's voice (the name stays a plain name) nor delete it.
        using (await SendAsync(HttpMethod.Post, "/t2/v1/audio/speech", "key-2", new StringContent("""{"model":"cloning","input":"hi","voice":"anna"}""", Encoding.UTF8, "application/json")))
        {
            Assert.Null(_cloner.LastVoice?.Profile);
        }

        using (await SendAsync(HttpMethod.Post, "/t1/v1/audio/speech", "key-1", new StringContent("""{"model":"cloning","input":"hi","voice":"anna"}""", Encoding.UTF8, "application/json")))
        {
            Assert.Equal("anna", _cloner.LastVoice?.Profile?.Name);
        }

        using (var deleted = await SendAsync(HttpMethod.Delete, "/t2/v1/audio/voices/anna", "key-2"))
        {
            Assert.Equal(HttpStatusCode.NotFound, deleted.StatusCode);
        }

        Assert.True(new VoiceLibrary(Tenant1).Contains("anna"));

        // Usage: the creation carries the recording (one second) as input audio under audio.voices.
        var creations = _usage.Usages.Where(usage => usage.Api == SharplightApiNames.AudioVoices && usage.Route.EndsWith("/v1/audio/voices", StringComparison.Ordinal)).ToList();
        Assert.Contains(creations, usage => usage is { StatusCode: 200, Scope: "scope-1", InputAudioSeconds: 1 });
        Assert.Contains(_usage.Usages, usage => usage is { Api: SharplightApiNames.AudioVoices, StatusCode: 404, Scope: "scope-2" });
    }

    [Fact]
    public async Task RequestsWithSavedVoicesOffResolveNoVoiceOfTheApplicationLibrary()
    {
        // A voice in the application's library (the StorageLayout voices folder of a host that shares its storage root with Studio or the CLI, #1225).
        new VoiceLibrary(Shared).Save(await _cloner.CreateVoiceAsync("anna", new AudioBuffer(new float[8000], 8000), cancellationToken: Ct));
        StringContent Speech() => new("""{"model":"cloning","input":"hi","voice":"anna"}""", Encoding.UTF8, "application/json");

        // Without a request library the application's library is used.
        using (var spoken = await SendAsync(HttpMethod.Post, "/shared/v1/audio/speech", "key-3", Speech()))
        {
            Assert.Equal(HttpStatusCode.OK, spoken.StatusCode);
            Assert.Equal("anna", _cloner.LastVoice?.Profile?.Name);
        }

        Assert.Equal(["anna"], await ListAsync("shared", "key-3"));

        // With saved voices off the name stays a plain name and the routes are 404, although the application has a library.
        using (var spoken = await SendAsync(HttpMethod.Post, "/off/v1/audio/speech", "key-4", Speech()))
        {
            Assert.Equal(HttpStatusCode.OK, spoken.StatusCode);
            Assert.NotNull(_cloner.LastVoice);
            Assert.Null(_cloner.LastVoice.Profile);
        }

        using (var listed = await SendAsync(HttpMethod.Get, "/off/v1/audio/voices", "key-4"))
        {
            Assert.Equal(HttpStatusCode.NotFound, listed.StatusCode);
        }

        using (var deleted = await SendAsync(HttpMethod.Delete, "/off/v1/audio/voices/anna", "key-4"))
        {
            Assert.Equal(HttpStatusCode.NotFound, deleted.StatusCode);
        }

        using (var created = await CreateAsync("off", "key-4", "bert"))
        {
            Assert.Equal(HttpStatusCode.NotFound, created.StatusCode);
        }

        Assert.Equal(["anna"], new VoiceLibrary(Shared).List());
    }

    [Fact]
    public async Task ABoundedLibraryRefusesVoicesBeyondItsBounds()
    {
        using (var first = await CreateAsync("t1", "key-1", "anna"))
        {
            Assert.Equal(HttpStatusCode.OK, first.StatusCode);
        }

        // One voice at most: a second name is refused before the model runs (no input audio metered); replacing the saved voice is fine.
        using (var second = await CreateAsync("t1", "key-1", "bert"))
        {
            Assert.Equal(HttpStatusCode.Conflict, second.StatusCode);
            using var json = JsonDocument.Parse(await second.Content.ReadAsStringAsync(Ct));
            Assert.Equal("voice_library_full", json.RootElement.GetProperty("error").GetProperty("code").GetString());
        }

        Assert.Contains(_usage.Usages, usage => usage is { Api: SharplightApiNames.AudioVoices, StatusCode: 409, InputAudioSeconds: 0 });
        using (var replaced = await CreateAsync("t1", "key-1", "anna"))
        {
            Assert.Equal(HttpStatusCode.OK, replaced.StatusCode);
        }

        // One byte at most: the voice's tensors do not fit (refused at the save, after the model pass).
        using (var large = await CreateAsync("t2", "key-2", "anna"))
        {
            Assert.Equal(HttpStatusCode.Conflict, large.StatusCode);
        }

        Assert.Empty(new VoiceLibrary(Tenant2).List());
    }

    [Fact]
    public void LibraryBoundsCountNewVoicesAndBytesAndLetRenamesThrough()
    {
        var voice = new VoiceProfile { Name = "a", Architecture = "x", Tensors = new Dictionary<string, VoiceTensor> { ["t"] = VoiceTensor.From(new float[256]) } };
        var library = new VoiceLibrary(Path.Combine(_folder, "bounded")) { MaxVoices = 2 };
        library.Save(voice);
        library.Save(voice.Renamed("b"));
        Assert.Throws<VoiceLibraryFullException>(() => library.Save(voice.Renamed("c")));
        library.Save(voice);   // replaces "a"
        library.Rename("b", "c");
        Assert.Equal(["a", "c"], library.List());

        long size = library.SizeInBytes();
        Assert.Equal(size, library.SizeOf("a") + library.SizeOf("c"));
        Assert.True(library.SizeOf("a") >= 1024);
        var bytes = new VoiceLibrary(library.Root) { MaxBytes = size + 100 };
        bytes.Save(voice);   // a replacement of the same size fits
        Assert.Throws<VoiceLibraryFullException>(() => bytes.Save(voice.Renamed("d")));
        Assert.Throws<VoiceLibraryFullException>(() => bytes.EnsureRoomFor("d", 1024));
        bytes.EnsureRoomFor("d", 50);
        Assert.Equal(["a", "c"], bytes.List());
    }
}
