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
/// closes with 1011 on a failure. With an audio quota on the request (<see cref="ILiveAudioBudget"/>, #1177) it reports its audio every
/// <see cref="AudioReportInterval"/> and, when the quota is used up, sends an <c>error</c> event (<c>rate_limit_error</c>, code <c>quota_exceeded</c>) and closes with 1008.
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

    private PcmDecoder _decoder = new(inputFormat);
    private int _inputRate = inputRate;
    private long _receivedSamples;
    private readonly TaskCompletionSource _ended = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private int _inputEnded;
    private int _quotaExceeded;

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

    /// <summary>The pool of the session's receive / message / PCM buffers (the request's <see cref="ServerBuffers.Pool"/>).</summary>
    internal BufferPool BufferPool { get; init; } = BufferPool.Shared;

    /// <summary>How often the session reports its audio to the request's <see cref="ILiveAudioBudget"/> (<see cref="AudioApiOptions.LiveAudioReportInterval"/>).</summary>
    internal TimeSpan AudioReportInterval { get; init; } = TimeSpan.FromSeconds(1);

    /// <summary>The sample rate of the client's audio (<see cref="Input"/>'s buffers).</summary>
    protected int InputRate => Volatile.Read(ref _inputRate);

    /// <summary>
    /// The samples of client audio queued so far (read on the receive loop, e.g. in <see cref="HandleEventAsync"/>, it counts every buffer received before the event).
    /// </summary>
    protected long ReceivedSamples => Interlocked.Read(ref _receivedSamples);

    /// <summary>The type of the first event the session sends (<c>session.created</c>).</summary>
    protected virtual string CreatedEvent => "session.created";

    /// <summary>Changes the client's audio format; only before the first audio (on the receive loop, from <see cref="HandleEventAsync"/>).</summary>
    /// <param name="format">The sample format.</param>
    /// <param name="rate">The sample rate.</param>
    protected void SetInputFormat(AudioConversationApi.PcmFormat format, int rate)
    {
        if (Interlocked.Read(ref _receivedSamples) > 0)
        {
            throw new InvalidOperationException("The input format cannot change after the first audio.");
        }

        _decoder = new PcmDecoder(format);
        Volatile.Write(ref _inputRate, rate);
    }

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
        // The model's run stops on its own token when the audio quota is used up: cancelling the receive loop's token would abort the socket before the close.
        using var run = CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
        using var metering = Usage?.AudioBudget is null ? null : new CancellationTokenSource();
        var metered = metering is null ? Task.CompletedTask : MeterAsync(run, metering.Token);
        try
        {
            await SendAsync(new JsonObject { ["type"] = CreatedEvent, ["session"] = session }, run.Token);
            await RunCoreAsync(run.Token);
            if (Volatile.Read(ref _quotaExceeded) != 0)
            {
                // The model finished just as the quota stopped it.
                await CloseAsync(WebSocketCloseStatus.PolicyViolation, "quota exceeded");
            }
            else
            {
                await CloseAsync(WebSocketCloseStatus.NormalClosure, "done");
            }
        }
        catch (Exception) when (Volatile.Read(ref _quotaExceeded) != 0)
        {
            // The audio quota ended the session (the error event is sent); whatever the model threw on the cancellation does not matter.
            await CloseAsync(WebSocketCloseStatus.PolicyViolation, "quota exceeded");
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
            if (metering is not null)
            {
                await metering.CancelAsync();
                await metered;
            }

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

    // Reports the audio used so far to the request's budget every interval; when it is used up, tells the client and stops the session (RunAsync closes with 1008).
    private async Task MeterAsync(CancellationTokenSource run, CancellationToken cancellationToken)
    {
        using var timer = new PeriodicTimer(AudioReportInterval);
        try
        {
            while (await timer.WaitForNextTickAsync(cancellationToken))
            {
                if (Usage!.MeterAudio())
                {
                    continue;
                }

                // The error goes out before the run stops, so it precedes the close.
                Volatile.Write(ref _quotaExceeded, 1);
                await TrySendErrorAsync("rate_limit_error", "The audio quota of this request is used up; the session ends.", "quota_exceeded");
                await run.CancelAsync();
                EndInput();
                return;
            }
        }
        catch (OperationCanceledException)
        {
            // The session ended.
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
        // The message is received straight into a pooled writer that the session reuses (#1517).
        using var message = new PooledBufferWriter<byte>(BufferPool);
        try
        {
            while (true)
            {
                message.Clear();
                ValueWebSocketReceiveResult received;
                do
                {
                    received = await socket.ReceiveAsync(message.GetMemory(64 * 1024), stop.Token);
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

                    message.Advance(received.Count);
                    if (message.WrittenCount > MaxMessageBytes)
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
                    await AppendAsync(message.WrittenMemory, stop.Token);
                }
                else
                {
                    await HandleJsonAsync(message.WrittenMemory, stop.Token);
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

    private async Task AppendAsync(ReadOnlyMemory<byte> bytes, CancellationToken cancellationToken)
    {
        if (Volatile.Read(ref _quotaExceeded) != 0)
        {
            // The session is closing for its quota (the client was told); audio still in flight is dropped.
            return;
        }

        if (Volatile.Read(ref _inputEnded) != 0)
        {
            await TrySendErrorAsync("invalid_request_error", "The input already ended; audio after input_audio_buffer.end is ignored.", "input_ended");
            return;
        }

        var samples = _decoder.Decode(bytes.Span);
        if (samples.Length > 0)
        {
            OnAudio();
            try
            {
                int rate = InputRate;
                await _input.Writer.WriteAsync(new AudioBuffer(samples, rate), cancellationToken);
                Interlocked.Add(ref _receivedSamples, samples.Length);
                Usage?.AddInputAudio(TimeSpan.FromSeconds((double)samples.Length / rate));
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
    protected async Task SendBinaryAsync(ReadOnlyMemory<byte> bytes, CancellationToken cancellationToken) => await SendRawAsync(bytes, WebSocketMessageType.Binary, cancellationToken);

    private async Task SendRawAsync(ReadOnlyMemory<byte> bytes, WebSocketMessageType type, CancellationToken cancellationToken)
    {
        await _send.WaitAsync(cancellationToken);
        try
        {
            // A message is sent whole even when the session stops meanwhile: a cancelled send aborts the socket (no close handshake). The request's abort still stops it.
            cancellationToken.ThrowIfCancellationRequested();
            await socket.SendAsync(bytes, type, endOfMessage: true, aborted);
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
