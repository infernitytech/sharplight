using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Speech;

namespace Sharplight.AspNetCore;

/// <summary>
/// OpenAI-compatible audio endpoints: <c>POST /v1/audio/transcriptions</c> and <c>POST /v1/audio/translations</c> (multipart form with
/// <c>file</c> (WAV), <c>model</c>, <c>language</c>, <c>prompt</c>, <c>response_format</c> = <c>json</c> (default), <c>text</c>, <c>srt</c>,
/// <c>vtt</c> or <c>verbose_json</c>, <c>temperature</c> (0, the default: greedy with the original Whisper's temperature fallback, as OpenAI
/// documents it), <c>timestamp_granularities[]</c> (<c>word</c>: <c>verbose_json</c> lists <c>words</c> with their times) and <c>stream</c> (<c>true</c>: server-sent
/// <c>transcript.text.delta</c> events per segment as the recognizer finishes it, then <c>transcript.text.done</c>, as OpenAI streams them)). <c>GET
/// /v1/audio/transcriptions</c> with a WebSocket upgrade is live transcription (<see cref="LiveTranscriptionApi"/>). Recognizers are registered with <c>services.AddSharplightSpeechRecognizer(...)</c>;
/// <c>MapSharplightServer</c> maps the endpoints (<see cref="SharplightEndpointOptions.Audio"/>) when any is registered or the host's models are served. Requests to one recognizer run
/// one at a time (recognizers are not thread-safe; the recognizer queues them).
/// </summary>
/// <example>
/// <code>
/// builder.Services.AddSharplight().AddSpeechRecognizer(o => { o.ModelPath = "whisper-small.slm"; o.Devices = [slot]; });
/// builder.Services.AddSharplightServer().AddSharplightSpeechRecognizer(name: "whisper-1");   // serves the container's ISpeechRecognizer
/// var app = builder.Build();
/// app.MapSharplightServer();   // curl -F file=@talk.wav -F model=whisper-1 http://host/v1/audio/transcriptions
/// </code>
/// </example>
internal static class AudioApi
{
    // A WebSocket opens with GET over HTTP/1.1 and with an extended CONNECT over HTTP/2 (RFC 8441; browsers use it when the server offers it, as Kestrel does over TLS).
    // Routing matches the request's method as sent, so an endpoint mapped with GET only answers HTTP/2 WebSockets with 405.
    private static readonly string[] WebSocketMethods = [HttpMethods.Get, HttpMethods.Connect];

    extension(IEndpointRouteBuilder routes)
    {
        /// <summary>
        /// Maps <c>/v1/audio/transcriptions</c> (<c>POST</c> a file, or a WebSocket for live transcription) and <c>/v1/audio/translations</c> (when a recognizer is
        /// registered or the server serves the host's models) and
        /// <c>/v1/audio/speech</c> (when a synthesizer is registered or the server serves the host's models, <see cref="SharplightServerOptions.ServeHostModels"/>) and
        /// <c>/v1/audio/voices</c> (saved voices, <see cref="VoiceApi"/>; when the host's models are served) and
        /// <c>/v1/audio/conversation</c> (<c>POST</c> a recording, or a WebSocket for a live conversation; when a speech-to-speech model is registered or the host's
        /// models are served; see <see cref="AudioConversationApi"/>, the WebSocket needs <c>app.UseWebSockets()</c>, which <c>UseSharplightServer</c> adds).
        /// </summary>
        internal IEndpointRouteBuilder MapSharplightAudio()
        {
            bool host = HostTaskModels.Enabled(routes.ServiceProvider);
            var registered = routes.ServiceProvider.GetService<AudioModelRegistrations>();
            if (registered is null && !host)
            {
                return routes;
            }

            if (registered is null || registered.Recognizers.Count + registered.Lazy.Count > 0 || host)
            {
                routes.MapPost("/v1/audio/transcriptions", http => Handle(http, translate: false));
                routes.MapMethods("/v1/audio/transcriptions", WebSocketMethods, LiveTranscriptionApi.HandleWebSocketAsync);
                routes.MapPost("/v1/audio/translations", http => Handle(http, translate: true));
            }

            if (host || registered?.Synthesizers.Count > 0)
            {
                routes.MapPost("/v1/audio/speech", http => HandleSpeech(http));
            }

            if (host)
            {
                routes.MapPost("/v1/audio/voices", VoiceApi.HandleCreateAsync);
                routes.MapGet("/v1/audio/voices", VoiceApi.HandleListAsync);
                routes.MapDelete("/v1/audio/voices/{name}", VoiceApi.HandleDeleteAsync);
            }

            if (host || registered?.Conversations.Count > 0)
            {
                routes.MapPost("/v1/audio/conversation", AudioConversationApi.HandlePostAsync);
                routes.MapMethods("/v1/audio/conversation", WebSocketMethods, AudioConversationApi.HandleWebSocketAsync);
            }

            return routes;
        }
    }

    private static async Task Handle(HttpContext http, bool translate)
    {
        try
        {
            await Recognize(http, translate);
        }
        catch (ApiException ex)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or InvalidDataException)
        {
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message);
        }
    }

    private static async Task Recognize(HttpContext http, bool translate)
    {
        var models = http.RequestServices.GetService<AudioApiOptions>() ?? new AudioApiOptions();
        if (http.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
        {
            limit.MaxRequestBodySize = models.MaxRequestBodyBytes;
        }

        if (!http.Request.HasFormContentType)
        {
            throw ApiException.BadRequest("The request must be multipart/form-data with a 'file' field.", "file");
        }

        var form = await http.Request.ReadFormAsync(http.RequestAborted);
        var file = form.Files.GetFile("file") ?? throw ApiException.BadRequest("Missing the 'file' field (a WAV file).", "file");
        using var leased = await Pick(http, models, form["model"].FirstOrDefault());
        var recognizer = leased.Client;
        string format = form["response_format"].FirstOrDefault() ?? "json";
        if (format is not ("json" or "text" or "srt" or "vtt" or "verbose_json"))
        {
            throw ApiException.BadRequest("'response_format' must be json, text, srt, vtt or verbose_json.", "response_format");
        }

        AudioBuffer audio;
        await using (var upload = file.OpenReadStream())
        {
            var buffer = new MemoryStream();
            await upload.CopyToAsync(buffer, http.RequestAborted);
            audio = ServerAudioFiles.Decode(http, buffer);
        }

        using var uploaded = audio;

        // Metered as the uploaded recording's length (the response's 'duration'), also when the recognition fails or the client goes away.
        SharplightRequestFeature.Of(http)?.AddInputAudio(audio.Duration);
        bool stream = form["stream"].FirstOrDefault() is { Length: > 0 } streamText
            && (bool.TryParse(streamText, out bool streamOn) ? streamOn : throw ApiException.BadRequest("'stream' must be true or false.", "stream"));
        if (stream && format is not ("json" or "text"))
        {
            throw ApiException.BadRequest("'stream' needs response_format json or text (the events carry the text and segment times).", "stream");
        }

        float temperature = float.TryParse(form["temperature"].FirstOrDefault(), NumberStyles.Float, CultureInfo.InvariantCulture, out float t) ? t : 0f;
        bool words = form["timestamp_granularities[]"].Concat(form["timestamp_granularities"]).Any(g => g == "word");
        var options = new SpeechRecognitionOptions
        {
            Language = translate ? null : NullIfEmpty(form["language"].FirstOrDefault()),
            Translate = translate,
            Prompt = NullIfEmpty(form["prompt"].FirstOrDefault()),
            Sampling = temperature > 0 ? new Llm.SamplingOptions { Temperature = temperature, TopK = 0, TopP = 1 } : Llm.SamplingOptions.Greedy,
            // As OpenAI documents it: at temperature 0 the temperature rises automatically for windows whose text fails the log-probability checks.
            TemperatureFallback = temperature > 0 ? null : TemperatureFallbackOptions.Whisper,
            Timestamps = words ? TimestampGranularity.Word : TimestampGranularity.Segment,
        };
        if (stream)
        {
            await StreamAsync(http, recognizer, audio, options);
            return;
        }

        var result = await recognizer.TranscribeAsync(audio, options, http.RequestAborted);
        await Write(http, result, format, translate);
    }

    // stream=true (OpenAI's form for an uploaded file): a transcript.text.delta event per segment as the recognizer finishes it, then transcript.text.done.
    private static async Task StreamAsync(HttpContext http, ISpeechRecognizer recognizer, AudioBuffer audio, SpeechRecognitionOptions options)
    {
        SharplightRequestFeature.Of(http)?.MarkStreaming();
        var sse = new SseWriter(http);
        await sse.FlushAsync();
        var text = new StringBuilder();
        try
        {
            await foreach (var segment in recognizer.TranscribeStreamingAsync(audio, options, http.RequestAborted))
            {
                if (segment.Text.Length == 0)
                {
                    continue;
                }

                // The first delta starts without the separating space, so the deltas concatenate to the done event's text.
                string delta = text.Length == 0 ? segment.Text.TrimStart() : segment.Text;
                text.Append(delta);
                var data = new JsonObject
                {
                    ["type"] = "transcript.text.delta",
                    ["delta"] = delta,
                    ["start"] = segment.Start.TotalSeconds,
                    ["end"] = segment.End.TotalSeconds,
                };
                if (segment.Words.Count > 0)
                {
                    var words = new JsonArray();
                    foreach (var word in segment.Words)
                    {
                        words.Add((JsonNode)new JsonObject { ["word"] = word.Text.Trim(), ["start"] = word.Start.TotalSeconds, ["end"] = word.End.TotalSeconds });
                    }

                    data["words"] = words;
                }

                sse.Data(data);
                await sse.FlushAsync();
            }

            sse.Data(new JsonObject { ["type"] = "transcript.text.done", ["text"] = text.ToString().TrimEnd(), ["duration"] = audio.Duration.TotalSeconds });
            await sse.FlushAsync();
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !http.RequestAborted.IsCancellationRequested)
        {
            // The status line is out: report the failure as an event.
            var error = new JsonObject
            {
                ["type"] = ex is ApiException api ? api.Type : ex is ArgumentException or NotSupportedException or InvalidDataException ? "invalid_request_error" : "server_error",
                ["message"] = ex.Message,
            };
            sse.Data(new JsonObject { ["type"] = "error", ["error"] = error });
            await sse.FlushAsync();
        }
    }

    private static async Task<Leased<ISpeechRecognizer>> Pick(HttpContext http, AudioApiOptions models, string? requested)
    {
        if (requested is not null && models.Recognizers.TryGetValue(requested, out var recognizer))
        {
            return new Leased<ISpeechRecognizer>(recognizer, null);
        }

        // A hosted model with several recognizers (slots) spreads uploads over them: the least busy one takes the file (ClientSlots.Share).
        if (await HostTaskModels.TryAcquireAllAsync<ISpeechRecognizer>(http, requested, "speech recognition") is { } hosted)
        {
            var shared = ClientSlots<ISpeechRecognizer>.For(hosted.Clients).Share();
            return new Leased<ISpeechRecognizer>(shared.Client, new Releases(shared, hosted.Lease));
        }

        // A single model answers to any name (clients often hard-code "whisper-1").
        if (models.Recognizers.Count > 0 && (requested is null || models.Recognizers.Count == 1))
        {
            return new Leased<ISpeechRecognizer>(models.Recognizers[models.DefaultRecognizer ?? models.Recognizers.Keys.First()], null);
        }

        throw new ApiException(404, "invalid_request_error", $"The speech model '{requested}' does not exist (available: {string.Join(", ", models.Recognizers.Keys)}).",
            "model_not_found", "model");
    }

    private static async Task HandleSpeech(HttpContext http)
    {
        try
        {
            await Speak(http);
        }
        catch (ApiException ex)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException)
        {
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message);
        }
    }

    private static async Task Speak(HttpContext http)
    {
        var models = http.RequestServices.GetService<AudioApiOptions>() ?? new AudioApiOptions();
        using var document = await HttpJson.ReadBodyAsync(http, 1024 * 1024);
        var body = document.RootElement;
        string input = body.Str("input") is { Length: > 0 } text ? text : throw ApiException.BadRequest("'input' is required.", "input");
        string format = body.Str("response_format") ?? "wav";
        if (format is not ("wav" or "pcm"))
        {
            throw ApiException.BadRequest("'response_format' must be wav (the default) or pcm (16-bit little-endian mono at the model's sample rate).", "response_format");
        }

        var (synthesizer, lease) = await AcquireSynthesizerAsync(http, models, body.Str("model"));
        using (lease)
        {
            var options = new SpeechSynthesisOptions { Voice = VoiceApi.Resolve(http, synthesizer, body.Str("voice")), Speed = body.Float("speed") ?? 1f, Instructions = body.Str("instructions") is { Length: > 0 } instructions ? instructions : null };
            var usage = SharplightRequestFeature.Of(http);
            if (format == "pcm")
            {
                http.Response.ContentType = "audio/L16; rate=" + synthesizer.SampleRate.ToString(CultureInfo.InvariantCulture) + "; channels=1";
                await foreach (var chunk in synthesizer.SynthesizeStreamingAsync(input, options, http.RequestAborted))
                {
                    using var owned = chunk;
                    usage?.AddOutputAudio(chunk.Duration);
                    var bytes = Pcm16(chunk.Samples.Span);
                    await http.Response.Body.WriteAsync(bytes, http.RequestAborted);
                    await http.Response.Body.FlushAsync(http.RequestAborted);
                }

                return;
            }

            using var result = await synthesizer.SynthesizeAsync(input, options, http.RequestAborted);
            usage?.AddOutputAudio(result.Audio.Duration);
            using var wav = ServerAudioFiles.Wav(http, result.Audio);
            http.Response.ContentType = "audio/wav";
            http.Response.ContentLength = wav.Length;
            await http.Response.Body.WriteAsync(wav.Memory, http.RequestAborted);
        }
    }

    /// <summary>
    /// The synthesizer named <paramref name="requested"/>: a registered one, else the host's task model of that name (leased; dispose the lease after the response),
    /// else the request context's <see cref="SharplightRequestContext.RemoteSynthesizer"/> (the synthesizer is the lease), else the default registered synthesizer
    /// when <paramref name="requested"/> is null or only one is registered. Shared by <c>/v1/audio/speech</c> and the spoken answers of <c>/v1/chat/completions</c>
    /// (<see cref="ChatAudioOutput"/>, which passes <c>admit</c> false: the request was admitted and is metered for its chat model).
    /// </summary>
    /// <exception cref="ApiException">404 when no such synthesizer exists.</exception>
    internal static async Task<(ISpeechSynthesizer Synthesizer, IDisposable? Lease)> AcquireSynthesizerAsync(HttpContext http, AudioApiOptions models, string? requested, string? parameter = "model",
        bool admit = true)
    {
        if (requested is not null && models.Synthesizers.TryGetValue(requested, out var registered))
        {
            return (registered, null);
        }

        if (await HostTaskModels.TryAcquireAsync<ISpeechSynthesizer>(http, requested, "speech synthesis", admit) is { } hosted)
        {
            return hosted;
        }

        if (requested is not null && SharplightRequestFeature.Of(http)?.Context.RemoteSynthesizer?.Invoke(requested) is { } remote)
        {
            // A model that runs elsewhere (a cluster's other node, #1181): admitted here like a host model, the synthesizer is the lease.
            if (admit)
            {
                try
                {
                    await SharplightServerContext.AdmitAsync(http, requested);
                }
                catch
                {
                    remote.Dispose();
                    throw;
                }
            }

            return (remote, remote);
        }

        if (models.Synthesizers.Count > 0 && (requested is null || models.Synthesizers.Count == 1))
        {
            return (models.Synthesizers[models.DefaultSynthesizer ?? models.Synthesizers.Keys.First()], null);
        }

        throw new ApiException(404, "invalid_request_error", $"The speech synthesis model '{requested}' does not exist.", "model_not_found", parameter);
    }

    private readonly record struct Leased<T>(T Client, IDisposable? Lease) : IDisposable
    {
        public void Dispose() => Lease?.Dispose();
    }

    /// <summary>Disposes its parts in order.</summary>
    private sealed class Releases(params IDisposable[] parts) : IDisposable
    {
        public void Dispose()
        {
            foreach (var part in parts)
            {
                part.Dispose();
            }
        }
    }

    private static async Task Write(HttpContext http, SpeechRecognitionResult result, string format, bool translate)
    {
        switch (format)
        {
            case "text":
                http.Response.ContentType = "text/plain; charset=utf-8";
                await http.Response.WriteAsync(result.Text + "\n", http.RequestAborted);
                return;
            case "srt" or "vtt":
                http.Response.ContentType = format == "srt" ? "application/x-subrip; charset=utf-8" : "text/vtt; charset=utf-8";
                await http.Response.WriteAsync(Subtitles(result, format == "vtt"), http.RequestAborted);
                return;
        }

        http.Response.ContentType = "application/json";
        await using var writer = new Utf8JsonWriter(http.Response.Body);
        writer.WriteStartObject();
        if (format == "verbose_json")
        {
            writer.WriteString("task", translate ? "translate" : "transcribe");
            writer.WriteString("language", result.Language);
            writer.WriteNumber("duration", result.Duration.TotalSeconds);
        }

        writer.WriteString("text", result.Text);
        if (format == "verbose_json")
        {
            writer.WriteStartArray("segments");
            for (int i = 0; i < result.Segments.Count; i++)
            {
                var segment = result.Segments[i];
                writer.WriteStartObject();
                writer.WriteNumber("id", i);
                writer.WriteNumber("start", segment.Start.TotalSeconds);
                writer.WriteNumber("end", segment.End.TotalSeconds);
                writer.WriteString("text", segment.Text);
                // OpenAI's verbose_json lists the segment's token ids; the engine does not expose model token ids in its results, so the array stays empty.
                writer.WriteStartArray("tokens");
                writer.WriteEndArray();
                if (segment.AverageLogProbability is double logProbability)
                {
                    writer.WriteNumber("avg_logprob", logProbability);
                }

                if (segment.NoSpeechProbability is double noSpeech)
                {
                    writer.WriteNumber("no_speech_prob", noSpeech);
                }

                writer.WriteEndObject();
            }

            writer.WriteEndArray();
            if (result.Segments.Any(segment => segment.Words.Count > 0))
            {
                writer.WriteStartArray("words");
                foreach (var word in result.Segments.SelectMany(segment => segment.Words))
                {
                    writer.WriteStartObject();
                    writer.WriteString("word", word.Text.Trim());
                    writer.WriteNumber("start", word.Start.TotalSeconds);
                    writer.WriteNumber("end", word.End.TotalSeconds);
                    writer.WriteEndObject();
                }

                writer.WriteEndArray();
            }
        }

        writer.WriteEndObject();
        await writer.FlushAsync(http.RequestAborted);
    }

    private static string Subtitles(SpeechRecognitionResult result, bool vtt)
    {
        var text = new StringBuilder(vtt ? "WEBVTT\n\n" : "");
        for (int i = 0; i < result.Segments.Count; i++)
        {
            var segment = result.Segments[i];
            if (!vtt)
            {
                text.Append(CultureInfo.InvariantCulture, $"{i + 1}\n");
            }

            text.Append(CultureInfo.InvariantCulture, $"{Clock(segment.Start, vtt)} --> {Clock(segment.End, vtt)}\n{segment.Text.Trim()}\n\n");
        }

        return text.ToString();
    }

    private static string Clock(TimeSpan time, bool vtt)
        => string.Create(CultureInfo.InvariantCulture, $"{(int)time.TotalHours:00}:{time.Minutes:00}:{time.Seconds:00}{(vtt ? '.' : ',')}{time.Milliseconds:000}");

    private static string? NullIfEmpty(string? value) => string.IsNullOrWhiteSpace(value) ? null : value;

    // Little-endian 16-bit PCM of float samples in [-1, 1] (clamped).
    internal static byte[] Pcm16(ReadOnlySpan<float> samples)
    {
        var bytes = new byte[samples.Length * 2];
        for (int i = 0; i < samples.Length; i++)
        {
            short sample = (short)Math.Clamp((int)MathF.Round(samples[i] * short.MaxValue), short.MinValue, short.MaxValue);
            bytes[2 * i] = (byte)sample;
            bytes[2 * i + 1] = (byte)(sample >> 8);
        }

        return bytes;
    }
}
