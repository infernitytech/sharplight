using System.Net;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Audio;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The audio seconds of speech requests in <see cref="SharplightUsage"/> (#1038): transcriptions count the uploaded recording as input, speech the generated audio
/// as output (WAV and streamed PCM), a live transcription the client's audio at the socket's end; no tokens.
/// </summary>
public sealed class AudioUsageTests : IAsyncLifetime
{
    private readonly FakeSpeechRecognizer _recognizer = new();
    private readonly FakeSpeechSynthesizer _synthesizer = new();
    private readonly RecordingUsageObserver _usage = new();
    private ModelHost _host = null!;
    private WebApplication _app = null!;
    private HttpClient _client = null!;

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    public async ValueTask InitializeAsync()
    {
        _host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightServer(_host);
        builder.Services.AddSharplightSpeechRecognizer(_recognizer, "whisper-1");
        builder.Services.AddSharplightSpeechSynthesizer(_synthesizer, "tts-1");
        builder.Services.AddSingleton<IUsageObserver>(_usage);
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
    public async Task Transcription_CountsTheRecordingAsInputAudio()
    {
        var wav = new MemoryStream();
        WavFile.Write(wav, new AudioBuffer(new float[24000], 16000));   // 1.5 s
        using var form = new MultipartFormDataContent { { new ByteArrayContent(wav.ToArray()), "file", "talk.wav" }, { new StringContent("whisper-1"), "model" } };
        using var response = await _client.PostAsync("/v1/audio/transcriptions", form, Ct);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);

        var usage = await UsageOfAsync(SharplightApiNames.OpenAiAudioTranscriptions);
        Assert.Equal((1.5, 0.0, 0L, 0L), (Math.Round(usage.InputAudioSeconds, 3), usage.OutputAudioSeconds, usage.InputTokens, usage.OutputTokens));
    }

    [Theory]
    [InlineData("wav")]
    [InlineData("pcm")]
    public async Task Speech_CountsTheGeneratedAudioAsOutput(string format)
    {
        // The fake speaks 100 samples at 8 kHz per word.
        using var response = await _client.PostAsJsonAsync("/v1/audio/speech", new { model = "tts-1", input = "one two three four", response_format = format }, Ct);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);

        var usage = await UsageOfAsync(SharplightApiNames.OpenAiAudioSpeech);
        Assert.Equal((0.0, 0.05, 200), (usage.InputAudioSeconds, Math.Round(usage.OutputAudioSeconds, 4), usage.StatusCode));
    }

    [Fact]
    public async Task LiveTranscription_CountsTheClientsAudioWhenTheSocketEnds()
    {
        using (var socket = await ConversationSocket.ConnectToAsync(_app.GetTestServer(), "/v1/audio/transcriptions?model=whisper-1"))
        {
            await socket.ReceiveUntilAsync("session.created");
            var pcm = ConversationSocket.Pcm16(new float[8000]);   // 0.5 s at 16 kHz, in two messages
            await socket.SendBinaryAsync(pcm[..8000]);
            await socket.SendEventAsync($$"""{"type":"input_audio_buffer.append","audio":"{{Convert.ToBase64String(pcm[8000..])}}"}""");
            await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
            await socket.DrainAsync();
        }

        var usage = await UsageOfAsync(SharplightApiNames.OpenAiAudioTranscriptions);
        Assert.Equal((0.5, 0.0, 200, true), (Math.Round(usage.InputAudioSeconds, 3), usage.OutputAudioSeconds, usage.StatusCode, usage.Streaming));
    }

    // The pipeline reports after the handler returned, which can be after the client saw the response or the close.
    private async Task<SharplightUsage> UsageOfAsync(string api)
    {
        for (int i = 0; i < 500 && !_usage.Usages.Any(usage => usage.Api == api); i++)
        {
            await Task.Delay(10, Ct);
        }

        return Assert.Single(_usage.Usages, usage => usage.Api == api);
    }
}
