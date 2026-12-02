using System.Buffers.Binary;
using System.Globalization;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Speech;

namespace Sharplight.AspNetCore;

/// <summary>
/// <c>/v1/audio/conversation</c>, spoken conversation with an <see cref="ISpeechConversation"/> model (Moshi):
/// <list type="bullet">
/// <item><c>POST</c> (multipart form: <c>file</c> = WAV, <c>model</c>, <c>response_format</c> <c>json</c> (default: text, words, base64 WAV) or <c>wav</c>, and the
/// conversation settings below): the whole recording in, the model's reply out (<see cref="ISpeechConversation.RespondAsync"/>).</item>
/// <item><c>GET</c> with a WebSocket upgrade (settings as query parameters): a live conversation (<see cref="ISpeechConversation.ConverseAsync"/>). The client sends
/// PCM as binary messages or <c>input_audio_buffer.append</c> events and ends its input with <c>input_audio_buffer.end</c>; the server sends
/// <c>session.created</c>, <c>response.audio.delta</c> (base64 PCM, or binary messages with <c>binary_audio=true</c>), <c>response.audio_transcript.delta</c>,
/// <c>response.done</c> and <c>error</c> events, shaped after OpenAI's Realtime API.</item>
/// </list>
/// Settings: <c>listen_after</c> (seconds of silence the model listens to after the input, default 5), <c>seed</c>, <c>temperature</c> / <c>top_k</c> (the audio
/// codes; 0 = greedy), <c>text_temperature</c> / <c>text_top_k</c>, and for the WebSocket <c>input_audio_format</c> / <c>output_audio_format</c> (<c>pcm16</c>
/// default, <c>float32</c>; little-endian mono), <c>input_sample_rate</c> (default the model's, other rates are resampled) and <c>chunk_frames</c>. A client runs one
/// conversation at a time; requests wait for a free one up to <see cref="AudioModels.ConversationQueueTimeout"/>, then get 429 <c>model_busy</c>.
/// </summary>
internal static class AudioConversationApi
{
    /// <summary>The WebSocket subprotocol the server selects when the client offers it (browsers need one selected when they offer any).</summary>
    public const string Subprotocol = "sharplight-realtime";

    // Input buffers queued between the socket and the model: beyond them the server stops reading the socket (TCP back-pressure).
    private const int QueuedInputBuffers = 32;

    // Largest client message (a JSON event with base64 audio, or a binary PCM message): 16 MiB.
    private const int MaxMessageBytes = 16 * 1024 * 1024;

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
            await ConverseAsync(http);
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
        var models = http.RequestServices.GetService<AudioModels>() ?? new AudioModels();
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
            buffer.Position = 0;
            audio = WavFile.Read(buffer);
        }

        var (slot, lease) = await AcquireAsync(http, models, form["model"].FirstOrDefault());
        SpeechConversationResult result;
        using (lease)
        using (slot)
        {
            result = await slot.Client.RespondAsync(audio, options, http.RequestAborted);
        }

        using var wav = new MemoryStream();
        WavFile.Write(wav, result.Audio);
        if (format == "wav")
        {
            http.Response.ContentType = "audio/wav";
            http.Response.ContentLength = wav.Length;
            await http.Response.Body.WriteAsync(wav.ToArray(), http.RequestAborted);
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
            ["audio"] = Convert.ToBase64String(wav.GetBuffer(), 0, (int)wav.Length),
        });
    }

    private static async Task ConverseAsync(HttpContext http)
    {
        if (!http.WebSockets.IsWebSocketRequest)
        {
            throw ApiException.BadRequest("GET /v1/audio/conversation is a WebSocket endpoint (send a WebSocket upgrade; the server needs app.UseWebSockets()); "
                + "POST a WAV file for a whole recording.");
        }

        var models = http.RequestServices.GetService<AudioModels>() ?? new AudioModels();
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
            var session = new LiveConversation(socket, client, options, inputFormat, outputFormat, rate, binaryAudio, models.MaxConversationDuration, http.RequestAborted);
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

    private static async Task<(ConversationSlots.Slot Slot, IDisposable? Lease)> AcquireAsync(HttpContext http, AudioModels models, string? requested)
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
            return (await ConversationSlots.For(clients).TryAcquireAsync(models.ConversationQueueTimeout, http.RequestAborted)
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

    private static float? Float(string? text, string param)
        => string.IsNullOrEmpty(text) ? null
            : float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) && float.IsFinite(value) ? value
            : throw ApiException.BadRequest($"'{param}' must be a number.", param);

    private static int? Int(string? text, string param)
        => string.IsNullOrEmpty(text) ? null
            : int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) ? value
            : throw ApiException.BadRequest($"'{param}' must be an integer.", param);

    private static PcmFormat Format(string? text, string param) => text switch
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

    /// <summary>One live conversation over a WebSocket: a receive loop feeding the model's input and the model's updates sent back as events.</summary>
    private sealed class LiveConversation(WebSocket socket, ISpeechConversation client, SpeechConversationOptions options, PcmFormat inputFormat, PcmFormat outputFormat,
        int inputRate, bool binaryAudio, TimeSpan? maxDuration, CancellationToken aborted)
    {
        private readonly SemaphoreSlim _send = new(1, 1);
        private readonly Channel<AudioBuffer> _input = Channel.CreateBounded<AudioBuffer>(new BoundedChannelOptions(QueuedInputBuffers)
        {
            SingleReader = true,
            SingleWriter = true,
            FullMode = BoundedChannelFullMode.Wait,
        });

        // Bytes of a sample split across two messages.
        private readonly byte[] _partial = new byte[4];
        private int _partialCount;
        private int _inputEnded;

        public async Task RunAsync(JsonObject session)
        {
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(aborted);
            using var limit = maxDuration is { } duration ? new Timer(_ => EndInput(), null, duration, Timeout.InfiniteTimeSpan) : null;
            var receiving = ReceiveAsync(stop);
            try
            {
                await SendAsync(new JsonObject { ["type"] = "session.created", ["session"] = session }, stop.Token);
                var text = new StringBuilder();
                var end = TimeSpan.Zero;
                await foreach (var update in client.ConverseAsync(_input.Reader.ReadAllAsync(stop.Token), options, stop.Token))
                {
                    var audio = Encode(update.Audio.ToMono().Samples.Span, outputFormat);
                    if (binaryAudio)
                    {
                        await SendBinaryAsync(audio, stop.Token);
                    }
                    else
                    {
                        await SendAsync(new JsonObject { ["type"] = "response.audio.delta", ["delta"] = Convert.ToBase64String(audio), ["time"] = update.Time.TotalSeconds }, stop.Token);
                    }

                    foreach (var word in update.Words)
                    {
                        text.Append(word.Text);
                        await SendAsync(new JsonObject { ["type"] = "response.audio_transcript.delta", ["delta"] = word.Text, ["time"] = word.Time.TotalSeconds }, stop.Token);
                    }

                    end = update.Time + update.Audio.Duration;
                }

                await SendAsync(new JsonObject { ["type"] = "response.done", ["text"] = text.ToString().Trim(), ["duration"] = end.TotalSeconds }, stop.Token);
                await CloseAsync(WebSocketCloseStatus.NormalClosure, "done");
            }
            catch (OperationCanceledException) when (stop.IsCancellationRequested)
            {
                // The client closed the socket or went away: answer its close.
                await CloseAsync(WebSocketCloseStatus.NormalClosure, "closed");
            }
            catch (WebSocketException)
            {
                // The connection broke; nobody to tell.
            }
            catch (Exception ex)
            {
                await TrySendErrorAsync(ex is ApiException api ? api.Type : ex is ArgumentException or NotSupportedException ? "invalid_request_error" : "server_error",
                    ex.Message, (ex as ApiException)?.Code);
                await CloseAsync(WebSocketCloseStatus.InternalServerError, "error");
            }
            finally
            {
                // Let the receive loop see the client's close reply, then stop it.
                if (!receiving.IsCompleted)
                {
                    await Task.WhenAny(receiving, Task.Delay(TimeSpan.FromSeconds(5), CancellationToken.None));
                }

                await stop.CancelAsync();
                try
                {
                    await receiving;
                }
                catch (Exception)
                {
                    // Already handled or irrelevant once the conversation is over.
                }
            }
        }

        private void EndInput()
        {
            if (Interlocked.Exchange(ref _inputEnded, 1) == 0)
            {
                _input.Writer.TryComplete();
            }
        }

        private async Task ReceiveAsync(CancellationTokenSource stop)
        {
            var buffer = new byte[64 * 1024];
            using var message = new MemoryStream();
            try
            {
                while (true)
                {
                    message.SetLength(0);
                    WebSocketReceiveResult received;
                    do
                    {
                        received = await socket.ReceiveAsync(buffer, stop.Token);
                        if (received.MessageType == WebSocketMessageType.Close)
                        {
                            // A close before the input ended abandons the conversation; after it, it is the reply to the server's close (or an early goodbye).
                            if (Volatile.Read(ref _inputEnded) == 0 || socket.State == WebSocketState.CloseReceived)
                            {
                                await stop.CancelAsync();
                            }

                            EndInput();
                            return;
                        }

                        message.Write(buffer, 0, received.Count);
                        if (message.Length > MaxMessageBytes)
                        {
                            await TrySendErrorAsync("invalid_request_error", $"A message is larger than {MaxMessageBytes} bytes.", "message_too_large");
                            await CloseAsync(WebSocketCloseStatus.MessageTooBig, "message too large");
                            await stop.CancelAsync();
                            return;
                        }
                    }
                    while (!received.EndOfMessage);

                    if (received.MessageType == WebSocketMessageType.Binary)
                    {
                        await AppendAsync(message.GetBuffer().AsSpan(0, (int)message.Length).ToArray(), stop.Token);
                    }
                    else
                    {
                        await HandleEventAsync(message.GetBuffer().AsMemory(0, (int)message.Length), stop.Token);
                    }
                }
            }
            catch (OperationCanceledException)
            {
            }
            catch (WebSocketException)
            {
                await stop.CancelAsync();
            }
            finally
            {
                EndInput();
            }
        }

        private async Task HandleEventAsync(ReadOnlyMemory<byte> json, CancellationToken cancellationToken)
        {
            string? type = null;
            try
            {
                using var document = JsonDocument.Parse(json);
                var root = document.RootElement;
                type = root.ValueKind == JsonValueKind.Object && root.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString() : null;
                switch (type)
                {
                    case "input_audio_buffer.append":
                        if (!root.TryGetProperty("audio", out var audio) || audio.ValueKind != JsonValueKind.String)
                        {
                            await TrySendErrorAsync("invalid_request_error", "'input_audio_buffer.append' needs 'audio' (base64 PCM).", "missing_audio");
                            return;
                        }

                        await AppendAsync(audio.GetBytesFromBase64(), cancellationToken);
                        return;
                    case "input_audio_buffer.end":
                        EndInput();
                        return;
                    default:
                        await TrySendErrorAsync("invalid_request_error", $"Unknown event type '{type}' (expected input_audio_buffer.append or input_audio_buffer.end).", "unknown_event");
                        return;
                }
            }
            catch (Exception ex) when (ex is JsonException or FormatException or InvalidOperationException)
            {
                await TrySendErrorAsync("invalid_request_error", $"Invalid event{(type is null ? "" : $" '{type}'")}: {ex.Message}", "invalid_event");
            }
        }

        private async Task AppendAsync(byte[] bytes, CancellationToken cancellationToken)
        {
            if (Volatile.Read(ref _inputEnded) != 0)
            {
                await TrySendErrorAsync("invalid_request_error", "The input already ended; audio after input_audio_buffer.end is ignored.", "input_ended");
                return;
            }

            int width = inputFormat == PcmFormat.Pcm16 ? 2 : 4;
            var data = bytes.AsSpan();
            var samples = new List<float>((data.Length + _partialCount) / width);
            if (_partialCount > 0)
            {
                int take = Math.Min(width - _partialCount, data.Length);
                data[..take].CopyTo(_partial.AsSpan(_partialCount));
                _partialCount += take;
                data = data[take..];
                if (_partialCount == width)
                {
                    samples.Add(Sample(_partial));
                    _partialCount = 0;
                }
            }

            int whole = data.Length / width * width;
            for (int i = 0; i < whole; i += width)
            {
                samples.Add(Sample(data[i..]));
            }

            data[whole..].CopyTo(_partial.AsSpan(_partialCount));
            _partialCount += data.Length - whole;
            if (samples.Count > 0)
            {
                try
                {
                    await _input.Writer.WriteAsync(new AudioBuffer(samples.ToArray(), inputRate), cancellationToken);
                }
                catch (ChannelClosedException)
                {
                    // The input ended meanwhile (conversation length limit).
                }
            }
        }

        private float Sample(ReadOnlySpan<byte> bytes)
            => inputFormat == PcmFormat.Pcm16 ? BinaryPrimitives.ReadInt16LittleEndian(bytes) / 32768f : BinaryPrimitives.ReadSingleLittleEndian(bytes);

        private async Task SendAsync(JsonObject message, CancellationToken cancellationToken)
            => await SendRawAsync(Encoding.UTF8.GetBytes(HttpJson.ToJson(message)), WebSocketMessageType.Text, cancellationToken);

        private async Task SendBinaryAsync(byte[] bytes, CancellationToken cancellationToken) => await SendRawAsync(bytes, WebSocketMessageType.Binary, cancellationToken);

        private async Task SendRawAsync(byte[] bytes, WebSocketMessageType type, CancellationToken cancellationToken)
        {
            await _send.WaitAsync(cancellationToken);
            try
            {
                await socket.SendAsync(bytes, type, endOfMessage: true, cancellationToken);
            }
            finally
            {
                _send.Release();
            }
        }

        private async Task TrySendErrorAsync(string type, string message, string? code)
        {
            if (socket.State is not (WebSocketState.Open or WebSocketState.CloseReceived))
            {
                return;
            }

            try
            {
                var error = new JsonObject { ["type"] = type, ["message"] = message };
                if (code is not null)
                {
                    error["code"] = code;
                }

                await SendAsync(new JsonObject { ["type"] = "error", ["error"] = error }, aborted);
            }
            catch (Exception ex) when (ex is WebSocketException or OperationCanceledException or ObjectDisposedException)
            {
                // The connection is gone.
            }
        }

        private async Task CloseAsync(WebSocketCloseStatus status, string description)
        {
            if (socket.State is not (WebSocketState.Open or WebSocketState.CloseReceived))
            {
                return;
            }

            await _send.WaitAsync(CancellationToken.None);
            try
            {
                await socket.CloseOutputAsync(status, description, aborted);
            }
            catch (Exception ex) when (ex is WebSocketException or OperationCanceledException or ObjectDisposedException)
            {
            }
            finally
            {
                _send.Release();
            }
        }
    }
}
