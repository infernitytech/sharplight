using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Speech;

namespace Sharplight.AspNetCore;

/// <summary>
/// <c>GET /v1/realtime</c> with a WebSocket upgrade: OpenAI's Realtime API in its transcription form (<c>?intent=transcription</c>, or a session of type
/// <c>transcription</c>), over the live transcription of a speech recognizer (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>; protocol in docs/api-overview.md).
/// The client configures the session with <c>session.update</c> (GA shape) or <c>transcription_session.update</c> (beta), streams audio with
/// <c>input_audio_buffer.append</c> (base64; binary messages work too) and, without server turn detection, ends each turn with <c>input_audio_buffer.commit</c>; the
/// server answers with <c>input_audio_buffer.speech_started</c> / <c>.speech_stopped</c> / <c>.committed</c> / <c>.cleared</c>,
/// <c>conversation.item.input_audio_transcription.delta</c> (confirmed text as it is confirmed) and <c>.completed</c> (the turn's transcript).
/// The recognizer is the query's <c>model</c> (looked up before the upgrade: 404 / 429 as HTTP), else the session's <c>transcription.model</c>, else the only
/// registered recognizer; a session holds one live transcription of it for its whole length.
/// </summary>
internal static class RealtimeTranscriptionApi
{
    /// <summary>The subprotocol OpenAI's browser clients request (with <c>openai-insecure-api-key.*</c>); the server selects it when asked.</summary>
    public const string Subprotocol = "realtime";

    public static async Task HandleWebSocketAsync(HttpContext http)
    {
        try
        {
            await RunAsync(http);
        }
        catch (ApiException ex) when (!http.Response.HasStarted)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or FormatException or System.Text.Json.JsonException && !http.Response.HasStarted)
        {
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message);
        }
    }

    private static async Task RunAsync(HttpContext http)
    {
        if (!http.WebSockets.IsWebSocketRequest)
        {
            throw ApiException.BadRequest("GET /v1/realtime is the Realtime transcription WebSocket (send a WebSocket upgrade with ?intent=transcription; the server needs "
                + "app.UseWebSockets()). POST /v1/audio/transcriptions takes a whole recording.");
        }

        var query = http.Request.Query;
        string? Get(string name) => query.TryGetValue(name, out var value) ? value.FirstOrDefault() : null;
        if (Get("intent") is { Length: > 0 } intent && intent != "transcription")
        {
            throw ApiException.BadRequest($"Only the transcription intent is served (intent '{intent}'); use /v1/audio/conversation for spoken conversations.", "intent");
        }

        var settings = new RealtimeTranscriptionSettings().WithQuery(Get);
        var models = http.RequestServices.GetService<AudioApiOptions>() ?? new AudioApiOptions();
        string? queryModel = Get("model");
        (ClientSlots<ISpeechRecognizer>.Slot? Slot, IDisposable? Lease) bound = queryModel is null ? (null, null) : await LiveTranscriptionApi.AcquireAsync(http, models, queryModel);
        try
        {
            SharplightRequestFeature.Of(http)?.MarkStreaming();
            string? protocol = http.WebSockets.WebSocketRequestedProtocols.Contains(Subprotocol) ? Subprotocol : null;
            using var socket = await http.WebSockets.AcceptWebSocketAsync(protocol);
            bool beta = http.Request.Headers["OpenAI-Beta"].Any(value => value?.Contains("realtime=v1", StringComparison.OrdinalIgnoreCase) == true);
            var session = new RealtimeTranscriptionSession(socket, settings, beta, models.MaxLiveTranscriptionDuration, http.RequestAborted)
            {
                Usage = SharplightRequestFeature.Of(http),
                Services = http.RequestServices,
                BufferPool = ServerBuffers.Pool(http),
                AudioReportInterval = models.LiveAudioReportInterval,
                Bound = bound.Slot is null ? null : (bound.Slot.Client, SharplightRequestFeature.Of(http)?.Model ?? queryModel),
                Acquire = async name =>
                {
                    bound = await LiveTranscriptionApi.AcquireAsync(http, models, name);
                    return (bound.Slot!.Client, SharplightRequestFeature.Of(http)?.Model ?? name ?? models.DefaultRecognizer);
                },
            };
            await session.RunAsync(session.Describe());
        }
        finally
        {
            bound.Lease?.Dispose();
            bound.Slot?.Dispose();
        }
    }
}
