using System.Net.WebSockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using Sharplight.Audio;
using Sharplight.Speech;

namespace Sharplight.AspNetCore;

/// <summary>
/// One OpenAI Realtime transcription session (<see cref="RealtimeTranscriptionApi"/>). The client's audio is split into turns (items) by server turn detection
/// (<see cref="SpeechTurnDetector"/>) or the client's <c>input_audio_buffer.commit</c>; each turn is one live transcription of the recognizer whose confirmed text goes out as
/// <c>conversation.item.input_audio_transcription.delta</c> events while the turn runs, and whose whole text closes it with <c>.completed</c>. Turns run one after the other.
/// </summary>
internal sealed class RealtimeTranscriptionSession(WebSocket socket, RealtimeTranscriptionSettings settings, bool beta, TimeSpan? maxDuration, CancellationToken aborted)
    : RealtimeAudioSession(socket, settings.Format, settings.Rate, maxDuration, aborted)
{
    // Turn audio queued between the splitter and the recognizer.
    private const int QueuedTurnBuffers = 32;

    private readonly string _id = "sess_" + Hex(12);

    // Commits and clears of the client, at the input position (samples received) they were sent at; the splitter applies them when its input reaches it.
    private readonly Channel<(long Position, bool Clear)> _marks = Channel.CreateUnbounded<(long, bool)>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
    private RealtimeTranscriptionSettings _settings = settings;
    private long _events;
    private string? _previousItem;
    private Turn? _turn;
    private SpeechTurnDetector? _detector;

    // The voice activity model the client named (#1786), which VoiceActivity holds.
    private string? _voiceActivityModel = settings.TurnDetection?.Model;

    /// <summary>The recognizer acquired before the upgrade (the query's model) and its name, or <see langword="null"/>.</summary>
    public (ISpeechRecognizer Recognizer, string? Name)? Bound { get; set; }

    /// <summary>The request's services: an <see cref="IVoiceActivityDetector"/> registered there detects the turns (#1780) when no other detector applies.</summary>
    public IServiceProvider? Services { get; init; }

    /// <summary>
    /// The voice activity detector of the model the client named (<see cref="RealtimeTurnDetection.Model"/>) and the lease that holds it, or <see langword="null"/>;
    /// the session replaces (and disposes) it when the client names another before the first audio. The caller disposes the last one after the session.
    /// </summary>
    public (IVoiceActivityDetector Detector, IDisposable? Lease)? VoiceActivity { get; set; }

    /// <summary>Acquires the voice activity detector the client names (<see cref="RealtimeTurnDetection.Model"/>); throws <see cref="ApiException"/> for an unknown name.</summary>
    public Func<string, Task<(IVoiceActivityDetector Detector, IDisposable? Lease)>>? AcquireVoiceActivity { get; init; }

    /// <summary>
    /// Acquires the server's default voice activity detector (#1786: the request context's <see cref="SharplightRequestContext.VoiceActivityModel"/> or
    /// <see cref="SharplightServerOptions.VoiceActivityModel"/>) when it is served here, else returns <see langword="null"/>.
    /// </summary>
    public Func<Task<(IVoiceActivityDetector Detector, IDisposable? Lease)?>>? DefaultVoiceActivity { get; init; }

    /// <summary>Acquires a recognizer by the session's model name (<see langword="null"/>: the default) when none is <see cref="Bound"/>; called at the first turn, or with server turn detection at the first audio (#1786).</summary>
    public required Func<string?, Task<(ISpeechRecognizer Recognizer, string? Name)>> Acquire { get; init; }

    protected override string CreatedEvent => beta ? "transcription_session.created" : "session.created";

    protected override string KnownEvents
        => "session.update, transcription_session.update, input_audio_buffer.append, input_audio_buffer.commit, input_audio_buffer.clear or input_audio_buffer.end";

    /// <summary>The <c>session</c> object of the session events.</summary>
    public JsonObject Describe() => _settings.Describe(_id, Bound?.Name ?? _settings.Model, beta);

    protected override async ValueTask<bool> HandleEventAsync(string? type, JsonElement root)
    {
        switch (type)
        {
            case "session.update" or "transcription_session.update":
                await UpdateAsync(type, root);
                return true;
            case "input_audio_buffer.commit":
                _marks.Writer.TryWrite((ReceivedSamples, false));
                return true;
            case "input_audio_buffer.clear":
                _marks.Writer.TryWrite((ReceivedSamples, true));
                return true;
            default:
                return false;
        }
    }

    private async Task UpdateAsync(string type, JsonElement root)
    {
        try
        {
            var updated = _settings.WithSession(root.TryGetProperty("session", out var session) ? session : default);
            if ((updated.Format != _settings.Format || updated.Rate != _settings.Rate) && ReceivedSamples > 0)
            {
                throw ApiException.BadRequest("The input format cannot change after the first audio.", "input_audio_format");
            }

            // Turning server turn detection off (and on again without naming a model) keeps the voice activity model the session holds; only naming another changes it.
            if (updated.TurnDetection is { } detection)
            {
                if (detection.Model is null && _settings.TurnDetection is null)
                {
                    updated = updated with { TurnDetection = detection with { Model = _voiceActivityModel } };
                }

                await UpdateVoiceActivityAsync(_voiceActivityModel, updated.TurnDetection!.Model);
            }

            if (updated.Format != _settings.Format || updated.Rate != _settings.Rate)
            {
                SetInputFormat(updated.Format, updated.Rate);
            }

            // Settings apply from the next turn on (the splitter reads them when it starts one).
            Volatile.Write(ref _settings, updated);
        }
        catch (Exception ex) when (ex is ApiException or FormatException or InvalidOperationException or JsonException)
        {
            await TrySendErrorAsync((ex as ApiException)?.Type ?? "invalid_request_error", ex.Message, (ex as ApiException)?.Code ?? "invalid_session");
            return;
        }

        await SendEventAsync(new JsonObject
        {
            ["type"] = type == "transcription_session.update" ? "transcription_session.updated" : "session.updated",
            ["session"] = Describe(),
        }, Aborted);
    }

    // The client named another voice activity model (#1786): the turn detector is created with the first audio, so the model is fixed from then on.
    private async Task UpdateVoiceActivityAsync(string? current, string? requested)
    {
        if (string.Equals(current, requested, StringComparison.Ordinal))
        {
            return;
        }

        if (ReceivedSamples > 0)
        {
            throw ApiException.BadRequest("The voice activity model cannot change after the first audio.", "turn_detection.model");
        }

        (IVoiceActivityDetector, IDisposable?)? acquired = null;
        if (requested is not null)
        {
            acquired = AcquireVoiceActivity is { } acquire
                ? await acquire(requested)
                : throw ApiException.BadRequest("This server takes no voice activity model.", "turn_detection.model");
        }

        var previous = VoiceActivity;
        VoiceActivity = acquired;
        _voiceActivityModel = requested;
        previous?.Lease?.Dispose();
    }

    protected override async Task RunCoreAsync(CancellationToken cancellationToken)
    {
        long consumed = 0;
        Task<bool>? inputReady = null;
        Task<bool>? markReady = null;
        try
        {
            while (true)
            {
                await ApplyMarksAsync(consumed, cancellationToken);
                if (Input.TryRead(out var buffer))
                {
                    await SplitAsync(buffer, consumed, cancellationToken);
                    consumed += buffer.FrameCount;
                    continue;
                }

                inputReady ??= Input.WaitToReadAsync(cancellationToken).AsTask();
                // A mark that is not reached yet waits for audio that is already queued: only the input can move it.
                bool markPending = _marks.Reader.TryPeek(out _);
                markReady ??= markPending ? null : _marks.Reader.WaitToReadAsync(cancellationToken).AsTask();
                var ready = markReady is null ? await Task.WhenAny(inputReady) : await Task.WhenAny(inputReady, markReady);
                if (ready == inputReady)
                {
                    inputReady = null;
                    if (!await ready)
                    {
                        break;
                    }
                }
                else
                {
                    markReady = null;
                    await ready;
                }
            }

            // The input ended: the client's last marks, then the open turn ends as if committed.
            await ApplyMarksAsync(long.MaxValue, cancellationToken);
            if (await FlushAsync(cancellationToken) is not null)
            {
                await CommitAsync(cancellationToken);
            }
        }
        finally
        {
            _detector?.Dispose();
            _detector = null;
            if (_turn is { } open)
            {
                await open.Cancellation.CancelAsync();
                open.Audio.Writer.TryComplete();
                await Task.WhenAny(open.Run);
                open.Cancellation.Dispose();
                _turn = null;
            }
        }
    }

    private async Task ApplyMarksAsync(long consumed, CancellationToken cancellationToken)
    {
        while (_marks.Reader.TryPeek(out var mark) && mark.Position <= consumed)
        {
            _marks.Reader.TryRead(out _);
            if (mark.Clear)
            {
                await ClearAsync();
            }
            else if (await FlushAsync(cancellationToken) is null)
            {
                // OpenAI refuses to commit an empty buffer.
                await TrySendErrorAsync("invalid_request_error", "Cannot commit an empty audio buffer.", "input_audio_buffer_commit_empty");
            }
            else
            {
                await CommitAsync(cancellationToken);
            }
        }
    }

    // Routes the next input audio (its first sample at stream position `position`) to the open turn, opening and closing turns on the way.
    private async Task SplitAsync(AudioBuffer buffer, long position, CancellationToken cancellationToken)
    {
        var turnDetection = Volatile.Read(ref _settings).TurnDetection;
        if (turnDetection is null)
        {
            if (_detector is { } previous)
            {
                // Audio the detector still held belongs before this buffer.
                await FlushDetectorAsync(previous, cancellationToken);
                previous.Dispose();
                _detector = null;
            }

            await (_turn ?? await StartAsync(cancellationToken)).WriteAsync(buffer.Samples, buffer.SampleRate, cancellationToken);
            return;
        }

        _detector ??= await CreateDetectorAsync(turnDetection, buffer.SampleRate);
        var detector = _detector;
        await detector.Push(buffer.Samples, position, TurnStarted(detector, cancellationToken), TurnAudio(detector, cancellationToken), TurnStopped(detector, cancellationToken),
            cancellationToken);
    }

    // A voice activity detector classifies the frames when there is one, else their level (#1780, #1786): the model the client named, the bound recognizer's own
    // (WithVoiceActivityDetector; the recognizer is bound here when the session has none yet, so its detector counts), the server's default model when it is served
    // here, or the container's.
    private async Task<SpeechTurnDetector> CreateDetectorAsync(RealtimeTurnDetection turnDetection, int rate)
    {
        var vad = VoiceActivity?.Detector;
        if (vad is null)
        {
            await BindAsync();
            vad = Bound?.Recognizer.GetService(typeof(IVoiceActivityDetector)) as IVoiceActivityDetector;
        }

        if (vad is null && DefaultVoiceActivity is { } fallback && await fallback() is { } found)
        {
            VoiceActivity = found;
            vad = found.Detector;
        }

        vad ??= Services?.GetService(typeof(IVoiceActivityDetector)) as IVoiceActivityDetector;
        return new SpeechTurnDetector(turnDetection, rate, vad is null ? null : new VoiceActivityFrameClassifier(vad, rate, turnDetection.Threshold));
    }

    // Classifies what the detector holds back (the client committed, or the input ended) so it reaches the turn before the commit.
    private Task FlushDetectorAsync(SpeechTurnDetector detector, CancellationToken cancellationToken)
        => detector.Flush(TurnStarted(detector, cancellationToken), TurnAudio(detector, cancellationToken), TurnStopped(detector, cancellationToken), cancellationToken);

    private Func<long, Task> TurnStarted(SpeechTurnDetector detector, CancellationToken cancellationToken) => async start =>
    {
        var turn = _turn ?? await StartAsync(cancellationToken);
        await SendEventAsync(new JsonObject
        {
            ["type"] = "input_audio_buffer.speech_started",
            ["audio_start_ms"] = Milliseconds(Math.Max(0, start), detector.SampleRate),
            ["item_id"] = turn.Id,
        }, cancellationToken);
    };

    private Func<ReadOnlyMemory<float>, Task> TurnAudio(SpeechTurnDetector detector, CancellationToken cancellationToken)
        => async samples => await (_turn ?? await StartAsync(cancellationToken)).WriteAsync(samples, detector.SampleRate, cancellationToken);

    private Func<long, Task> TurnStopped(SpeechTurnDetector detector, CancellationToken cancellationToken) => async end =>
    {
        if (_turn is { } turn)
        {
            await SendEventAsync(new JsonObject
            {
                ["type"] = "input_audio_buffer.speech_stopped",
                ["audio_end_ms"] = Milliseconds(end, detector.SampleRate),
                ["item_id"] = turn.Id,
            }, cancellationToken);
            await CommitAsync(cancellationToken);
        }
    };

    private async Task<Turn> StartAsync(CancellationToken cancellationToken)
    {
        await BindAsync();
        var options = Volatile.Read(ref _settings).Live.ToOptions();
        var turn = new Turn("item_" + Hex(12), CancellationTokenSource.CreateLinkedTokenSource(cancellationToken));
        turn.Run = Task.Run(() => TranscribeAsync(turn, Bound!.Value.Recognizer, options), CancellationToken.None);
        _turn = turn;
        return turn;
    }

    // Acquires the recognizer by the session's model name when none is bound yet.
    private async Task BindAsync()
    {
        if (Bound is null)
        {
            var settings = Volatile.Read(ref _settings);
            try
            {
                Bound = await Acquire(settings.Model);
            }
            catch (ApiException ex) when (settings.Model is not null && ex.Status == 404)
            {
                // OpenAI clients name OpenAI's models (gpt-4o-transcribe, whisper-1): the default recognizer serves them when there is one.
                try
                {
                    Bound = await Acquire(null);
                }
                catch (ApiException)
                {
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(ex);
                }
            }
        }
    }

    private async Task TranscribeAsync(Turn turn, ISpeechRecognizer recognizer, SpeechRecognitionOptions options)
    {
        var token = turn.Cancellation.Token;
        try
        {
            await foreach (var update in recognizer.TranscribeLiveAsync(turn.Audio.Reader.ReadAllAsync(token), options, token))
            {
                if (update.Kind == SpeechRecognitionUpdateKind.Final)
                {
                    turn.Partial = string.Empty;
                    await DeltaAsync(turn, update.Text, token);
                }
                else
                {
                    turn.Partial = update.Text;
                    if (update.Text.Length > 0)
                    {
                        // Sharplight's extension (partial_results on): the turn's unconfirmed text after its deltas, replacing the previous one.
                        await SendEventAsync(new JsonObject
                        {
                            ["type"] = "conversation.item.input_audio_transcription.partial",
                            ["item_id"] = turn.Id,
                            ["content_index"] = 0,
                            ["text"] = update.Text,
                        }, token);
                    }
                }
            }

            if (turn.Partial.Length > 0)
            {
                await DeltaAsync(turn, turn.Partial, token);
            }
        }
        catch (Exception ex)
        {
            // The splitter learns of it from its next write (or the commit's wait).
            turn.Audio.Writer.TryComplete(ex);
            throw;
        }
    }

    private async Task DeltaAsync(Turn turn, string text, CancellationToken cancellationToken)
    {
        if (text.Length == 0)
        {
            return;
        }

        // The first text of a turn has no separating space.
        var delta = turn.Text.Length == 0 ? text.TrimStart() : text;
        turn.Text.Append(delta);
        await SendEventAsync(new JsonObject
        {
            ["type"] = "conversation.item.input_audio_transcription.delta",
            ["item_id"] = turn.Id,
            ["content_index"] = 0,
            ["delta"] = delta,
        }, cancellationToken);
    }

    // The open turn after the detector's held-back audio was classified, or null.
    private async Task<Turn?> FlushAsync(CancellationToken cancellationToken)
    {
        if (_detector is { } detector)
        {
            await FlushDetectorAsync(detector, cancellationToken);
        }

        return _turn;
    }

    private async Task CommitAsync(CancellationToken cancellationToken)
    {
        var turn = _turn!;
        _turn = null;
        _detector?.EndTurn();
        turn.Audio.Writer.TryComplete();
        await SendEventAsync(new JsonObject { ["type"] = "input_audio_buffer.committed", ["previous_item_id"] = _previousItem, ["item_id"] = turn.Id }, cancellationToken);
        _previousItem = turn.Id;
        try
        {
            await turn.Run;
        }
        finally
        {
            turn.Cancellation.Dispose();
        }

        await SendEventAsync(new JsonObject
        {
            ["type"] = "conversation.item.input_audio_transcription.completed",
            ["item_id"] = turn.Id,
            ["content_index"] = 0,
            ["transcript"] = turn.Text.ToString().TrimEnd(),
            ["usage"] = new JsonObject { ["type"] = "duration", ["seconds"] = Math.Round(turn.Seconds, 3) },
        }, cancellationToken);
    }

    private async Task ClearAsync()
    {
        _detector?.Reset();
        if (_turn is { } turn)
        {
            _turn = null;
            await turn.Cancellation.CancelAsync();
            turn.Audio.Writer.TryComplete();
            try
            {
                await turn.Run;
            }
            catch (Exception)
            {
                // The turn is dropped; how it stopped does not matter.
            }
            finally
            {
                turn.Cancellation.Dispose();
            }
        }

        await SendEventAsync(new JsonObject { ["type"] = "input_audio_buffer.cleared" }, Aborted);
    }

    private async Task SendEventAsync(JsonObject message, CancellationToken cancellationToken)
    {
        var stamped = new JsonObject { ["event_id"] = $"event_{Interlocked.Increment(ref _events)}" };
        foreach (var (name, value) in message.ToList())
        {
            message.Remove(name);
            stamped[name] = value;
        }

        await SendAsync(stamped, cancellationToken);
    }

    private static int Milliseconds(long samples, int rate) => (int)(samples * 1000 / rate);

    private static string Hex(int bytes) => Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(bytes));

    /// <summary>One turn (item): its audio queue to the recognizer, the run, and the text sent so far.</summary>
    private sealed class Turn(string id, CancellationTokenSource cancellation)
    {
        public string Id { get; } = id;

        public CancellationTokenSource Cancellation { get; } = cancellation;

        public Channel<AudioBuffer> Audio { get; } = Channel.CreateBounded<AudioBuffer>(new BoundedChannelOptions(QueuedTurnBuffers)
        {
            SingleReader = true,
            SingleWriter = true,
            FullMode = BoundedChannelFullMode.Wait,
        });

        public Task Run { get; set; } = Task.CompletedTask;

        public StringBuilder Text { get; } = new();

        public string Partial { get; set; } = string.Empty;

        public double Seconds { get; private set; }

        public async Task WriteAsync(ReadOnlyMemory<float> samples, int rate, CancellationToken cancellationToken)
        {
            if (samples.IsEmpty)
            {
                return;
            }

            try
            {
                await Audio.Writer.WriteAsync(new AudioBuffer(samples, rate), cancellationToken);
                Seconds += (double)samples.Length / rate;
            }
            catch (ChannelClosedException)
            {
                // The recognizer failed: its exception.
                await Run;
                throw;
            }
        }
    }
}
