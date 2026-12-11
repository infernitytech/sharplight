using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Speech;

namespace Sharplight.AspNetCore;

/// <summary>
/// <c>GET /v1/audio/transcriptions</c> with a WebSocket upgrade: live transcription (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>). The client sends PCM as
/// binary messages or <c>input_audio_buffer.append</c> events and ends its input with <c>input_audio_buffer.end</c>; settings come as query parameters and, before the
/// first audio, in a <c>session.update</c> event. The server sends <c>session.created</c>, <c>transcript.partial</c> (the unconfirmed text after the last final text,
/// replacing the previous partial), <c>transcript.final</c> (newly confirmed text), <c>transcript.done</c> and <c>error</c> events. A recognizer runs one live
/// transcription at a time; connections wait for a free one up to <see cref="AudioApiOptions.LiveTranscriptionQueueTimeout"/>, then get 429 <c>model_busy</c>.
/// </summary>
internal static class LiveTranscriptionApi
{
    public static async Task HandleWebSocketAsync(HttpContext http)
    {
        try
        {
            await TranscribeAsync(http);
        }
        catch (ApiException ex) when (!http.Response.HasStarted)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or FormatException && !http.Response.HasStarted)
        {
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message);
        }
    }

    private static async Task TranscribeAsync(HttpContext http)
    {
        if (!http.WebSockets.IsWebSocketRequest)
        {
            throw ApiException.BadRequest("GET /v1/audio/transcriptions is the live transcription WebSocket (send a WebSocket upgrade; the server needs app.UseWebSockets()); "
                + "POST a file for a whole recording.");
        }

        var models = http.RequestServices.GetService<AudioApiOptions>() ?? new AudioApiOptions();
        var query = http.Request.Query;
        string? Get(string name) => query.TryGetValue(name, out var value) ? value.FirstOrDefault() : null;
        var settings = LiveSettings.Default.With(Get);
        var inputFormat = AudioConversationApi.Format(Get("input_audio_format"), "input_audio_format");
        int? inputRate = AudioConversationApi.Int(Get("input_sample_rate"), "input_sample_rate");
        if (inputRate is <= 0)
        {
            throw ApiException.BadRequest("'input_sample_rate' must be positive.", "input_sample_rate");
        }

        var (slot, lease) = await AcquireAsync(http, models, Get("model"));
        using (lease)
        using (slot)
        {
            // A recognizer that needs a language gets the server's spoken-language identifier for streams without one (#2876).
            var (recognizer, languageLease) = await SpokenLanguageModels.AttachAsync(http, slot.Client);
            using var _ = languageLease;
            int rate = inputRate ?? recognizer.SampleRate;
            SharplightRequestFeature.Of(http)?.MarkStreaming();
            string? protocol = http.WebSockets.WebSocketRequestedProtocols.Contains(AudioConversationApi.Subprotocol) ? AudioConversationApi.Subprotocol : null;
            using var socket = await http.WebSockets.AcceptWebSocketAsync(protocol);
            var session = new LiveSession(socket, recognizer, settings, inputFormat, rate, models.MaxLiveTranscriptionDuration, http.RequestAborted)
            {
                Usage = SharplightRequestFeature.Of(http),
                BufferPool = ServerBuffers.Pool(http),
                AudioReportInterval = models.LiveAudioReportInterval,
            };
            var description = settings.Describe();
            description["model"] = SharplightRequestFeature.Of(http)?.Model ?? Get("model") ?? recognizer.Metadata.ModelName;
            description["sample_rate"] = recognizer.SampleRate;
            description["input_audio_format"] = inputFormat.ToString().ToLowerInvariant();
            description["input_sample_rate"] = rate;
            await session.RunAsync(description);
        }
    }

    internal static async Task<(ClientSlots<ISpeechRecognizer>.Slot Slot, IDisposable? Lease)> AcquireAsync(HttpContext http, AudioApiOptions models, string? requested)
    {
        IReadOnlyList<ISpeechRecognizer> clients;
        IDisposable? lease = null;
        string name;
        if (requested is not null && models.Recognizers.TryGetValue(requested, out var registered))
        {
            clients = [registered];
            name = requested;
        }
        else if (await HostTaskModels.TryAcquireAllAsync<ISpeechRecognizer>(http, requested, "speech recognition") is { } hosted)
        {
            (clients, lease) = hosted;
            name = requested!;
        }
        else if (models.Recognizers.Count > 0 && (requested is null || models.Recognizers.Count == 1))
        {
            // A single model answers to any name (clients often hard-code "whisper-1"), as on POST.
            name = models.DefaultRecognizer ?? models.Recognizers.Keys.First();
            clients = [models.Recognizers[name]];
        }
        else
        {
            throw new ApiException(404, "invalid_request_error",
                $"The speech model '{requested}' does not exist{(models.Recognizers.Count > 0 ? $" (available: {string.Join(", ", models.Recognizers.Keys)})" : "")}.",
                "model_not_found", "model");
        }

        try
        {
            return (await ClientSlots<ISpeechRecognizer>.For(clients).TryAcquireAsync(models.LiveTranscriptionQueueTimeout, http.RequestAborted)
                ?? throw new ApiException(429, "rate_limit_error", $"Every live transcription of the model '{name}' is in use ({clients.Count}); retry later.", "model_busy")
                {
                    RetryAfterSeconds = 1,
                }, lease);
        }
        catch
        {
            lease?.Dispose();
            throw;
        }
    }

    /// <summary>The settings a client may give (query parameters, <c>session.update</c>).</summary>
    internal sealed record LiveSettings
    {
        public static LiveSettings Default { get; } = new();

        public string? Language { get; init; }

        public string? Prompt { get; init; }

        public LiveTranscriptionOptions Live { get; init; } = new LiveTranscriptionOptions();

        /// <summary>These settings with the ones <paramref name="get"/> gives (by parameter name; <see langword="null"/> = unchanged).</summary>
        public LiveSettings With(Func<string, string?> get)
        {
            var settings = this;
            if (get("language") is { } language)
            {
                settings = settings with { Language = string.IsNullOrWhiteSpace(language) ? null : language };
            }

            if (get("prompt") is { } prompt)
            {
                settings = settings with { Prompt = string.IsNullOrWhiteSpace(prompt) ? null : prompt };
            }

            var live = settings.Live;
            if (AudioConversationApi.Float(get("update_interval"), "update_interval") is { } interval)
            {
                live = interval is >= 0.1f and <= 30f
                    ? live with { UpdateInterval = TimeSpan.FromSeconds(interval) }
                    : throw ApiException.BadRequest("'update_interval' must be between 0.1 and 30 seconds.", "update_interval");
            }

            if (AudioConversationApi.Int(get("agreement_passes"), "agreement_passes") is { } passes)
            {
                live = passes is >= 1 and <= 10 ? live with { AgreementPasses = passes } : throw ApiException.BadRequest("'agreement_passes' must be between 1 and 10.", "agreement_passes");
            }

            if (AudioConversationApi.Float(get("max_pending_audio"), "max_pending_audio") is { } pending)
            {
                live = pending is >= 1f and <= 600f
                    ? live with { MaxPendingAudio = TimeSpan.FromSeconds(pending) }
                    : throw ApiException.BadRequest("'max_pending_audio' must be between 1 and 600 seconds.", "max_pending_audio");
            }

            if (get("partial_results") is { Length: > 0 } partial)
            {
                live = live with
                {
                    PartialResults = bool.TryParse(partial, out bool on) ? on : throw ApiException.BadRequest("'partial_results' must be true or false.", "partial_results"),
                };
            }

            return settings with { Live = live };
        }

        public SpeechRecognitionOptions ToOptions() => new() { Language = Language, Prompt = Prompt, Timestamps = TimestampGranularity.Word, Live = Live };

        public JsonObject Describe() => new()
        {
            ["language"] = Language,
            ["prompt"] = Prompt,
            ["update_interval"] = Live.UpdateInterval.TotalSeconds,
            ["agreement_passes"] = Live.AgreementPasses,
            ["max_pending_audio"] = Live.MaxPendingAudio.TotalSeconds,
            ["partial_results"] = Live.PartialResults,
        };
    }

    /// <summary>One live transcription over a WebSocket: the recognition starts with the first audio (or the input's end), after any <c>session.update</c>.</summary>
    private sealed class LiveSession(WebSocket socket, ISpeechRecognizer recognizer, LiveSettings settings, AudioConversationApi.PcmFormat inputFormat, int inputRate,
        TimeSpan? maxDuration, CancellationToken aborted)
        : RealtimeAudioSession(socket, inputFormat, inputRate, maxDuration, aborted)
    {
        private readonly TaskCompletionSource _started = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private LiveSettings _settings = settings;

        protected override string KnownEvents => "input_audio_buffer.append, input_audio_buffer.end or session.update";

        protected override void OnAudio() => _started.TrySetResult();

        protected override async ValueTask<bool> HandleEventAsync(string? type, JsonElement root)
        {
            if (type != "session.update")
            {
                return false;
            }

            if (_started.Task.IsCompleted || InputEnded.IsCompleted)
            {
                await TrySendErrorAsync("invalid_request_error", "'session.update' must come before the first audio.", "session_started");
                return true;
            }

            var fields = root.TryGetProperty("session", out var session) && session.ValueKind == JsonValueKind.Object ? session : root;
            try
            {
                _settings = _settings.With(name => fields.TryGetProperty(name, out var value) ? Text(value) : null);
            }
            catch (ApiException ex)
            {
                await TrySendErrorAsync(ex.Type, ex.Message, ex.Code ?? "invalid_setting");
                return true;
            }

            await SendAsync(new JsonObject { ["type"] = "session.updated", ["session"] = _settings.Describe() }, Aborted);
            return true;
        }

        protected override async Task RunCoreAsync(CancellationToken cancellationToken)
        {
            await Task.WhenAny(_started.Task, InputEnded).WaitAsync(cancellationToken);
            var options = _settings.ToOptions();
            var text = new StringBuilder();
            var end = TimeSpan.Zero;
            string? language = null;
            await foreach (var update in recognizer.TranscribeLiveAsync(Input.ReadAllAsync(cancellationToken), options, cancellationToken))
            {
                bool final = update.Kind == SpeechRecognitionUpdateKind.Final;
                if (final)
                {
                    text.Append(update.Text);
                    end = update.End;
                }

                language = update.Language ?? language;
                var words = new JsonArray();
                foreach (var word in update.Words)
                {
                    words.Add((JsonNode)new JsonObject { ["word"] = word.Text.Trim(), ["start"] = word.Start.TotalSeconds, ["end"] = word.End.TotalSeconds });
                }

                await SendAsync(new JsonObject
                {
                    ["type"] = final ? "transcript.final" : "transcript.partial",
                    ["text"] = update.Text,
                    ["start"] = update.Start.TotalSeconds,
                    ["end"] = update.End.TotalSeconds,
                    ["words"] = words,
                    ["language"] = update.Language,
                    ["received"] = update.Received.TotalSeconds,
                }, cancellationToken);
            }

            await SendAsync(new JsonObject { ["type"] = "transcript.done", ["text"] = text.ToString().Trim(), ["language"] = language, ["end"] = end.TotalSeconds },
                cancellationToken);
        }

        // A setting's value as the query string would carry it.
        private static string? Text(JsonElement value) => value.ValueKind switch
        {
            JsonValueKind.String => value.GetString(),
            JsonValueKind.Number => value.GetRawText(),
            JsonValueKind.True => "true",
            JsonValueKind.False => "false",
            JsonValueKind.Null => "",
            _ => throw new FormatException("Settings must be strings, numbers or booleans."),
        };
    }
}
