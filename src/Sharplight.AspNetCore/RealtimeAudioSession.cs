using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using Sharplight.Audio;

namespace Sharplight.AspNetCore;

/// <summary>
/// One live audio session over a WebSocket (<c>/v1/audio/conversation</c>, the live <c>/v1/audio/transcriptions</c>): a receive loop turns binary PCM messages and
/// <c>input_audio_buffer.append</c> / <c>.end</c> events into the model's input (<see cref="Input"/>, bounded: a client faster than the model is slowed by TCP), and
/// <see cref="RunCoreAsync"/> sends the model's output back as events. Sends <c>session.created</c> first, closes with 1000 when done, sends an <c>error</c> event and
/// closes with 1011 on a failure.
/// </summary>
/// <param name="socket">The accepted socket.</param>
/// <param name="inputFormat">The PCM format of the client's audio.</param>
/// <param name="inputRate">The sample rate of the client's audio.</param>
/// <param name="maxDuration">Ends the input after this long, or <see langword="null"/>.</param>
/// <param name="aborted">The request's abort token.</param>
internal abstract class RealtimeAudioSession(WebSocket socket, AudioConversationApi.PcmFormat inputFormat, int inputRate, TimeSpan? maxDuration, CancellationToken aborted)
{
    // Input buffers queued between the socket and the model: beyond them the server stops reading the socket (TCP back-pressure).
    private const int QueuedInputBuffers = 32;

    // Largest client message (a JSON event with base64 audio, or a binary PCM message): 16 MiB.
    private const int MaxMessageBytes = 16 * 1024 * 1024;

    private readonly SemaphoreSlim _send = new(1, 1);
    private readonly Channel<AudioBuffer> _input = Channel.CreateBounded<AudioBuffer>(new BoundedChannelOptions(QueuedInputBuffers)
    {
        SingleReader = true,
        SingleWriter = true,
        FullMode = BoundedChannelFullMode.Wait,
    });

    private readonly PcmDecoder _decoder = new(inputFormat);
    private readonly TaskCompletionSource _ended = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private int _inputEnded;

    /// <summary>The client's audio, in order; completes when the input ends.</summary>
    protected ChannelReader<AudioBuffer> Input => _input.Reader;

    /// <summary>Completes when the input ended (<c>input_audio_buffer.end</c>, the client's close, the duration limit).</summary>
    protected Task InputEnded => _ended.Task;

    /// <summary>The request's abort token.</summary>
    protected CancellationToken Aborted => aborted;

    /// <summary>
    /// The request's usage: the client's audio that reaches the model is counted as input audio (the subclass counts the model's output audio), reported when the
    /// socket ends; <see langword="null"/> outside the server pipeline.
    /// </summary>
    internal SharplightRequestFeature? Usage { get; init; }

    /// <summary>The input event types the session takes, for the error on an unknown one.</summary>
    protected virtual string KnownEvents => "input_audio_buffer.append or input_audio_buffer.end";

    /// <summary>Runs the model over <see cref="Input"/> and sends its output; the base sends <c>session.created</c> before and closes the socket after.</summary>
    /// <param name="cancellationToken">Stops the session (the client went away).</param>
    protected abstract Task RunCoreAsync(CancellationToken cancellationToken);

    /// <summary>Handles a client event other than the input events; <see langword="false"/> when the type is unknown.</summary>
    /// <param name="type">The event type.</param>
    /// <param name="root">The event.</param>
    protected virtual ValueTask<bool> HandleEventAsync(string? type, JsonElement root) => ValueTask.FromResult(false);

    /// <summary>Called on the receive loop before the first and every later audio buffer is queued.</summary>
    protected virtual void OnAudio()
    {
    }

    /// <summary>Runs the session until the model's output ended or the client went away.</summary>
    /// <param name="session">The <c>session</c> object of the <c>session.created</c> event.</param>
    public async Task RunAsync(JsonObject session)
    {
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(aborted);
        using var limit = maxDuration is { } duration ? new Timer(_ => EndInput(), null, duration, Timeout.InfiniteTimeSpan) : null;
        var receiving = ReceiveAsync(stop);
        try
        {
            await SendAsync(new JsonObject { ["type"] = "session.created", ["session"] = session }, stop.Token);
            await RunCoreAsync(stop.Token);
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
                // Already handled or irrelevant once the session is over.
            }
        }
    }

    /// <summary>Ends the input (idempotent).</summary>
    protected void EndInput()
    {
        if (Interlocked.Exchange(ref _inputEnded, 1) == 0)
        {
            _input.Writer.TryComplete();
            _ended.TrySetResult();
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
                        // A close before the input ended abandons the session; after it, it is the reply to the server's close (or an early goodbye).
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
                    await HandleJsonAsync(message.GetBuffer().AsMemory(0, (int)message.Length), stop.Token);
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

    private async Task HandleJsonAsync(ReadOnlyMemory<byte> json, CancellationToken cancellationToken)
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
                    if (!await HandleEventAsync(type, root))
                    {
                        await TrySendErrorAsync("invalid_request_error", $"Unknown event type '{type}' (expected {KnownEvents}).", "unknown_event");
                    }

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

        var samples = _decoder.Decode(bytes);
        if (samples.Length > 0)
        {
            OnAudio();
            try
            {
                await _input.Writer.WriteAsync(new AudioBuffer(samples, inputRate), cancellationToken);
                Usage?.AddInputAudio(TimeSpan.FromSeconds((double)samples.Length / inputRate));
            }
            catch (ChannelClosedException)
            {
                // The input ended meanwhile (session length limit).
            }
        }
    }

    /// <summary>Sends a JSON event.</summary>
    protected async Task SendAsync(JsonObject message, CancellationToken cancellationToken)
        => await SendRawAsync(Encoding.UTF8.GetBytes(HttpJson.ToJson(message)), WebSocketMessageType.Text, cancellationToken);

    /// <summary>Sends a binary message.</summary>
    protected async Task SendBinaryAsync(byte[] bytes, CancellationToken cancellationToken) => await SendRawAsync(bytes, WebSocketMessageType.Binary, cancellationToken);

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

    /// <summary>Sends an <c>error</c> event unless the connection is gone.</summary>
    protected async Task TrySendErrorAsync(string type, string message, string? code)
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
