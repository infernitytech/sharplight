using System.Buffers.Binary;
using System.Globalization;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Speech;

namespace Sharplight.AspNetCore;

/// <summary>
/// <c>/v1/audio/conversation</c>, spoken conversation with an <see cref="ISpeechConversation"/> model (Moshi), or with a hosted chat model that hears recordings and
/// speaks in its own voice (Qwen2.5-Omni: <see cref="Llm.Serving.Chat.ChatSpeechConversation"/>, turn-based, #1193):
/// <list type="bullet">
/// <item><c>POST</c> (multipart form: <c>file</c> = WAV, <c>model</c>, <c>response_format</c> <c>json</c> (default: text, words, base64 WAV) or <c>wav</c>, and the
/// conversation settings below): the whole recording in, the model's reply out (<see cref="ISpeechConversation.RespondAsync"/>).</item>
/// <item><c>GET</c> with a WebSocket upgrade (settings as query parameters): a live conversation (<see cref="ISpeechConversation.RespondStreamingAsync"/>). The client sends
/// PCM as binary messages or <c>input_audio_buffer.append</c> events and ends its input with <c>input_audio_buffer.end</c>; the server sends
/// <c>session.created</c>, <c>response.audio.delta</c> (base64 PCM, or binary messages with <c>binary_audio=true</c>), <c>response.audio_transcript.delta</c>,
/// <c>response.done</c> and <c>error</c> events, shaped after OpenAI's Realtime API.</item>
/// </list>
/// Settings: <c>listen_after</c> (seconds of silence the model listens to after the input, default 5), <c>seed</c>, <c>temperature</c> / <c>top_k</c> (the audio
/// codes; 0 = greedy), <c>text_temperature</c> / <c>text_top_k</c>, <c>voice</c> (models with several voices: Qwen2.5-Omni's Chelsie, Ethan), and for the WebSocket <c>input_audio_format</c> / <c>output_audio_format</c> (<c>pcm16</c>
/// default, <c>float32</c>; little-endian mono), <c>input_sample_rate</c> (default the model's, other rates are resampled) and <c>chunk_frames</c>. A client runs one
/// conversation at a time; requests wait for a free one up to <see cref="AudioApiOptions.ConversationQueueTimeout"/>, then get 429 <c>model_busy</c>.
/// </summary>
internal static class AudioConversationApi
{
    /// <summary>The WebSocket subprotocol the server selects when the client offers it (browsers need one selected when they offer any).</summary>
    public const string Subprotocol = "sharplight-realtime";

    public static async Task HandlePostAsync(HttpContext http)
    {
        try
        {
            await RespondAsync(http);
        }
        catch (ApiException ex)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or InvalidDataException or FormatException)
        {
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message);
        }
    }

    public static async Task HandleWebSocketAsync(HttpContext http)
    {
        try
        {
            await RespondStreamingAsync(http);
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

    private static async Task RespondAsync(HttpContext http)
    {
        var models = http.RequestServices.GetService<AudioApiOptions>() ?? new AudioApiOptions();
        if (http.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
        {
            limit.MaxRequestBodySize = models.MaxRequestBodyBytes;
        }

        if (!http.Request.HasFormContentType)
        {
            throw ApiException.BadRequest("The request must be multipart/form-data with a 'file' field (a WAV file).", "file");
        }

        var form = await http.Request.ReadFormAsync(http.RequestAborted);
        var file = form.Files.GetFile("file") ?? throw ApiException.BadRequest("Missing the 'file' field (a WAV file).", "file");
        string format = form["response_format"].FirstOrDefault() ?? "json";
        if (format is not ("json" or "wav"))
        {
            throw ApiException.BadRequest("'response_format' must be json (the default) or wav.", "response_format");
        }

        var options = Options(name => form[name].FirstOrDefault(), streaming: false);
        AudioBuffer audio;
        await using (var stream = file.OpenReadStream())
        {
            var buffer = new MemoryStream();
            await stream.CopyToAsync(buffer, http.RequestAborted);
            audio = ServerAudioFiles.Decode(http, buffer);
        }

        using var inputAudio = audio;
        var usage = SharplightRequestFeature.Of(http);
        usage?.AddInputAudio(audio.Duration);
        var (slot, lease) = await AcquireAsync(http, models, form["model"].FirstOrDefault());
        SpeechConversationResult result;
        using (lease)
        using (slot)
        {
            result = await slot.Client.RespondAsync(audio, options, http.RequestAborted);
        }

        using var output = result;
        usage?.AddOutputAudio(result.Audio.Duration);

        using var wav = ServerAudioFiles.Wav(http, result.Audio);
        if (format == "wav")
        {
            http.Response.ContentType = "audio/wav";
            http.Response.ContentLength = wav.Length;
            await http.Response.Body.WriteAsync(wav.Memory, http.RequestAborted);
            return;
        }

        var words = new JsonArray();
        foreach (var word in result.Words)
        {
            words.Add((JsonNode)new JsonObject { ["text"] = word.Text, ["start"] = word.Time.TotalSeconds });
        }

        await HttpJson.WriteAsync(http, new JsonObject
        {
            ["text"] = result.Text,
            ["words"] = words,
            ["duration"] = result.Audio.Duration.TotalSeconds,
            ["sample_rate"] = result.Audio.SampleRate,
            ["audio"] = Convert.ToBase64String(wav.Span),
        });
    }

    private static async Task RespondStreamingAsync(HttpContext http)
    {
        if (!http.WebSockets.IsWebSocketRequest)
        {
            throw ApiException.BadRequest("GET /v1/audio/conversation is a WebSocket endpoint (send a WebSocket upgrade; the server needs app.UseWebSockets()); "
                + "POST a WAV file for a whole recording.");
        }

        var models = http.RequestServices.GetService<AudioApiOptions>() ?? new AudioApiOptions();
        var query = http.Request.Query;
        string? Get(string name) => query.TryGetValue(name, out var value) ? value.FirstOrDefault() : null;
        var options = Options(Get, streaming: true);
        var inputFormat = Format(Get("input_audio_format"), "input_audio_format");
        var outputFormat = Format(Get("output_audio_format"), "output_audio_format");
        bool binaryAudio = Get("binary_audio") is { } binary && (bool.TryParse(binary, out bool b) ? b : throw ApiException.BadRequest("'binary_audio' must be true or false.", "binary_audio"));
        int? inputRate = Int(Get("input_sample_rate"), "input_sample_rate");
        if (inputRate is <= 0)
        {
            throw ApiException.BadRequest("'input_sample_rate' must be positive.", "input_sample_rate");
        }

        var (slot, lease) = await AcquireAsync(http, models, Get("model"));
        using (lease)
        using (slot)
        {
            var client = slot.Client;
            int rate = inputRate ?? client.SampleRate;
            SharplightRequestFeature.Of(http)?.MarkStreaming();
            string? protocol = http.WebSockets.WebSocketRequestedProtocols.Contains(Subprotocol) ? Subprotocol : null;
            using var socket = await http.WebSockets.AcceptWebSocketAsync(protocol);
            var session = new LiveConversation(socket, client, options, inputFormat, outputFormat, rate, binaryAudio, models.MaxConversationDuration, http.RequestAborted)
            {
                Usage = SharplightRequestFeature.Of(http),
                AudioReportInterval = models.LiveAudioReportInterval,
            };
            await session.RunAsync(new JsonObject
            {
                ["model"] = SharplightRequestFeature.Of(http)?.Model ?? Get("model") ?? client.Metadata.ModelName,
                ["sample_rate"] = client.SampleRate,
                ["frame_samples"] = client.FrameSamples,
                ["input_audio_format"] = inputFormat.ToString().ToLowerInvariant(),
                ["input_sample_rate"] = rate,
                ["output_audio_format"] = outputFormat.ToString().ToLowerInvariant(),
                ["binary_audio"] = binaryAudio,
                ["listen_after"] = options.ListenAfter.TotalSeconds,
                ["chunk_frames"] = options.ChunkFrames,
            });
        }
    }

    private static async Task<(ClientSlots<ISpeechConversation>.Slot Slot, IDisposable? Lease)> AcquireAsync(HttpContext http, AudioApiOptions models, string? requested)
    {
        IReadOnlyList<ISpeechConversation> clients;
        IDisposable? lease = null;
        string name;
        if (requested is not null && models.Conversations.TryGetValue(requested, out var registered))
        {
            clients = [registered];
            name = requested;
        }
        else if (await HostTaskModels.TryAcquireAllAsync<ISpeechConversation>(http, requested, "speech-to-speech") is { } hosted)
        {
            (clients, lease) = hosted;
            name = requested!;
        }
        else if (await HostTaskModels.TryAcquireChatConversationAsync(http, requested) is { } chat)
        {
            // A chat model that hears recordings and speaks in its own voice (Qwen2.5-Omni, #1193): its turn-based conversation, one at a time.
            clients = [chat.Client];
            lease = chat.Lease;
            name = requested!;
        }
        else if (models.Conversations.Count > 0 && (requested is null || models.Conversations.Count == 1))
        {
            name = models.DefaultConversation ?? models.Conversations.Keys.First();
            clients = [models.Conversations[name]];
        }
        else
        {
            throw new ApiException(404, "invalid_request_error",
                $"The speech-to-speech model '{requested}' does not exist{(models.Conversations.Count > 0 ? $" (available: {string.Join(", ", models.Conversations.Keys)})" : "")}.",
                "model_not_found", "model");
        }

        try
        {
            return (await ClientSlots<ISpeechConversation>.For(clients).TryAcquireAsync(models.ConversationQueueTimeout, http.RequestAborted)
                ?? throw new ApiException(429, "rate_limit_error", $"Every conversation of the model '{name}' is in use ({clients.Count}); retry later.", "model_busy")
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

    private static SpeechConversationOptions Options(Func<string, string?> get, bool streaming)
    {
        long? seed = get("seed") is { Length: > 0 } s
            ? long.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out long value) ? value : throw ApiException.BadRequest("'seed' must be an integer.", "seed")
            : null;
        var options = new SpeechConversationOptions
        {
            AudioSampling = Sampling(Float(get("temperature"), "temperature"), Int(get("top_k"), "top_k"), seed),
            TextSampling = Sampling(Float(get("text_temperature"), "text_temperature"), Int(get("text_top_k"), "text_top_k"), seed),
        };
        if (get("voice") is { Length: > 0 } voice)
        {
            options = options with { Voice = voice };
        }

        if (Float(get("listen_after"), "listen_after") is { } listen)
        {
            options = listen is >= 0 and <= 600
                ? options with { ListenAfter = TimeSpan.FromSeconds(listen) }
                : throw ApiException.BadRequest("'listen_after' must be between 0 and 600 seconds.", "listen_after");
        }

        if (streaming && Int(get("chunk_frames"), "chunk_frames") is { } chunk)
        {
            options = chunk is >= 1 and <= 64 ? options with { ChunkFrames = chunk } : throw ApiException.BadRequest("'chunk_frames' must be between 1 and 64.", "chunk_frames");
        }

        return options;
    }

    // Unset temperature and top-k: the model's own sampling with the seed; temperature 0: greedy; else the given temperature with top-k (none when unset).
    private static SamplingOptions Sampling(float? temperature, int? topK, long? seed)
    {
        if (temperature is null && topK is null)
        {
            return new SamplingOptions { Seed = seed };
        }

        if (temperature is < 0 || topK is < 0)
        {
            throw ApiException.BadRequest("Temperatures and top-k must not be negative.");
        }

        return temperature == 0
            ? SamplingOptions.Greedy with { Seed = seed }
            : new SamplingOptions { Temperature = temperature ?? 1f, TopK = topK ?? 0, TopP = 1f, MinP = 0f, Seed = seed };
    }

    internal static float? Float(string? text, string param)
        => string.IsNullOrEmpty(text) ? null
            : float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) && float.IsFinite(value) ? value
            : throw ApiException.BadRequest($"'{param}' must be a number.", param);

    internal static int? Int(string? text, string param)
        => string.IsNullOrEmpty(text) ? null
            : int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) ? value
            : throw ApiException.BadRequest($"'{param}' must be an integer.", param);

    internal static PcmFormat Format(string? text, string param) => text switch
    {
        null or "" or "pcm16" => PcmFormat.Pcm16,
        "float32" => PcmFormat.Float32,
        _ => throw ApiException.BadRequest($"'{param}' must be pcm16 (the default) or float32.", param),
    };

    /// <summary>Little-endian mono PCM sample formats of the WebSocket.</summary>
    internal enum PcmFormat
    {
        /// <summary>16-bit signed integers.</summary>
        Pcm16,

        /// <summary>32-bit floats in [-1, 1].</summary>
        Float32,
    }

    /// <summary>Encodes float samples (clamped to [-1, 1] for <see cref="PcmFormat.Pcm16"/>).</summary>
    internal static byte[] Encode(ReadOnlySpan<float> samples, PcmFormat format)
    {
        if (format == PcmFormat.Float32)
        {
            var floats = new byte[samples.Length * 4];
            for (int i = 0; i < samples.Length; i++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(floats.AsSpan(4 * i), samples[i]);
            }

            return floats;
        }

        var bytes = new byte[samples.Length * 2];
        for (int i = 0; i < samples.Length; i++)
        {
            BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(2 * i), (short)Math.Clamp((int)MathF.Round(samples[i] * short.MaxValue), short.MinValue, short.MaxValue));
        }

        return bytes;
    }

    /// <summary>One live conversation over a WebSocket: the client's audio into <see cref="ISpeechConversation.RespondStreamingAsync"/>, the model's audio and words back as events.</summary>
    private sealed class LiveConversation(WebSocket socket, ISpeechConversation client, SpeechConversationOptions options, PcmFormat inputFormat, PcmFormat outputFormat,
        int inputRate, bool binaryAudio, TimeSpan? maxDuration, CancellationToken aborted)
        : RealtimeAudioSession(socket, inputFormat, inputRate, maxDuration, aborted)
    {
        protected override async Task RunCoreAsync(CancellationToken cancellationToken)
        {
            var text = new StringBuilder();
            var end = TimeSpan.Zero;
            await foreach (var update in client.RespondStreamingAsync(Input.ReadAllAsync(cancellationToken), options, cancellationToken))
            {
                using var chunk = update;
                Usage?.AddOutputAudio(update.Audio.Duration);
                using var mono = update.Audio.ToMono();
                var audio = Encode(mono.Samples.Span, outputFormat);
                if (binaryAudio)
                {
                    await SendBinaryAsync(audio, cancellationToken);
                }
                else
                {
                    await SendAsync(new JsonObject { ["type"] = "response.audio.delta", ["delta"] = Convert.ToBase64String(audio), ["time"] = update.Time.TotalSeconds }, cancellationToken);
                }

                foreach (var word in update.Words)
                {
                    text.Append(word.Text);
                    await SendAsync(new JsonObject { ["type"] = "response.audio_transcript.delta", ["delta"] = word.Text, ["time"] = word.Time.TotalSeconds }, cancellationToken);
                }

                end = update.Time + update.Audio.Duration;
            }

            await SendAsync(new JsonObject { ["type"] = "response.done", ["text"] = text.ToString().Trim(), ["duration"] = end.TotalSeconds }, cancellationToken);
        }
    }
}
