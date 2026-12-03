using System.Net;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Audio;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A hosted speech-recognition model with two recognizers (<c>slots</c> 2, #979): the <c>/v1/audio/transcriptions</c> WebSocket runs one live transcription
/// per recognizer, uploads go to the least busy recognizer.
/// </summary>
public sealed class HostedSpeechRecognizerApiTests : IAsyncLifetime
{
    private readonly FakeSpeechRecognizer _slotA = new();
    private readonly FakeSpeechRecognizer _slotB = new();
    private WebApplication _app = null!;
    private ModelHost _host = null!;
    private HttpClient _client = null!;

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    public async ValueTask InitializeAsync()
    {
        _host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        _host.Register(new ModelRegistration
        {
            Name = "stt",
            Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new TaskClientInstance([_slotA, _slotB], 0, HostedModelKind.TaskModel, ownsClients: false)),
        });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightServer(_host, o => o.ServeHostModels = true);
        builder.Services.AddSingleton(new AudioApiOptions { LiveTranscriptionQueueTimeout = TimeSpan.Zero });
        _app = builder.Build();
        _app.UseSharplightServer();
        _app.MapSharplightServer();
        await _app.StartAsync(Ct);
        _client = _app.GetTestClient();
    }

    public async ValueTask DisposeAsync()
    {
        _client.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        _host.Dispose();
    }

    [Fact]
    public async Task HostedModel_RunsOneLiveTranscriptionPerSlot()
    {
        using var first = await ConnectAsync("?model=stt&update_interval=30");
        using var second = await ConnectAsync("?model=stt&update_interval=30");
        foreach (var socket in new[] { first, second })
        {
            Assert.Equal("stt", (await socket.ReceiveUntilAsync("session.created"))!.Value.GetProperty("session").GetProperty("model").GetString());
        }

        var busy = await Assert.ThrowsAnyAsync<Exception>(() => ConnectAsync("?model=stt"));
        Assert.Contains("429", busy.Message);

        // Uploads still run while every recognizer streams (queued between its passes).
        using (var upload = await PostAsync())
        {
            Assert.Equal(HttpStatusCode.OK, upload.StatusCode);
        }

        var pcm = ConversationSocket.Pcm16(new float[16000]);
        foreach (var socket in new[] { first, second })
        {
            await socket.SendBinaryAsync(pcm);
            await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
            await socket.DrainAsync();
            Assert.Equal("Hello world.", Assert.Single(socket.OfType("transcript.done")).GetProperty("text").GetString());
        }

        // Each live transcription ran on a recognizer of its own.
        Assert.True(_slotA.Calls >= 1 && _slotB.Calls >= 1, $"calls {_slotA.Calls} / {_slotB.Calls}");
    }

    [Fact]
    public async Task Uploads_GoToTheLeastBusyRecognizer()
    {
        // One after the other they stay on the first recognizer (the others compile nothing).
        for (int i = 0; i < 2; i++)
        {
            using var upload = await PostAsync();
            Assert.Equal(HttpStatusCode.OK, upload.StatusCode);
            Assert.Equal("Hello world.", JsonDocument.Parse(await upload.Content.ReadAsStringAsync(Ct)).RootElement.GetProperty("text").GetString());
        }

        Assert.Equal((2, 0), (_slotA.Calls, _slotB.Calls));

        // While the first runs one, the next goes to the second.
        var hold = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _slotA.Hold = _slotB.Hold = hold;
        _slotA.Started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var running = PostAsync();
        await _slotA.Started.Task.WaitAsync(TimeSpan.FromSeconds(10), Ct);
        var next = PostAsync();
        await _slotB.Started.Task.WaitAsync(TimeSpan.FromSeconds(10), Ct);
        hold.SetResult();
        using (var a = await running)
        using (var b = await next)
        {
            Assert.Equal((HttpStatusCode.OK, HttpStatusCode.OK), (a.StatusCode, b.StatusCode));
        }

        Assert.Equal((3, 1), (_slotA.Calls, _slotB.Calls));
    }

    private Task<ConversationSocket> ConnectAsync(string query) => ConversationSocket.ConnectToAsync(_app.GetTestServer(), "/v1/audio/transcriptions" + query);

    private async Task<HttpResponseMessage> PostAsync()
    {
        var wav = new MemoryStream();
        WavFile.Write(wav, new AudioBuffer(new float[16000], 16000));
        using var form = new MultipartFormDataContent { { new ByteArrayContent(wav.ToArray()), "file", "a.wav" }, { new StringContent("stt"), "model" } };
        return await _client.PostAsync("/v1/audio/transcriptions", form, Ct);
    }
}
