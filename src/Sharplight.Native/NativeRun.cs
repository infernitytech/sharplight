using System.Threading.Channels;
using Sharplight.Audio;

namespace Sharplight.Native;

/// <summary>
/// The state both streaming handles (<see cref="NativeLiveTranscription"/>, <see cref="NativeSpeechConversation"/>) share: the queue of pushed audio, the stop
/// source linked to the host's cancellation, the task of the run and the reason it was aborted. Safe to call from any thread; the run task reads
/// <see cref="Input"/> and completes it at its end.
/// </summary>
internal sealed class NativeRun
{
    private readonly Channel<AudioBuffer> _input = Channel.CreateUnbounded<AudioBuffer>(new UnboundedChannelOptions { SingleReader = true });
    private readonly CancellationTokenSource _stop;
    private readonly CancellationToken _hostCancellation;
    private readonly string _endedMessage;
    private Exception? _abortReason;
    private Task _run = Task.CompletedTask;

    /// <summary>Takes over <paramref name="stop"/>; <paramref name="endedMessage"/> is what a push after the end reports when the run did not fail.</summary>
    public NativeRun(CancellationTokenSource stop, CancellationToken hostCancellation, string endedMessage)
    {
        _stop = stop;
        _hostCancellation = hostCancellation;
        _endedMessage = endedMessage;
    }

    /// <summary>Whether the run has ended (input finished and flushed, cancelled or failed).</summary>
    public bool Ended => _run.IsCompleted;

    /// <summary>The pushed audio, until the input is finished or the run stops.</summary>
    public IAsyncEnumerable<AudioBuffer> Input => _input.Reader.ReadAllAsync(_stop.Token);

    /// <summary>The token the run observes: cancelled by the host's cancellation and by <see cref="Abort"/>.</summary>
    public CancellationToken StopToken => _stop.Token;

    /// <summary>Starts <paramref name="body"/> on a task of its own.</summary>
    public void Start(Func<Task> body) => _run = Task.Run(body, CancellationToken.None);

    /// <summary>Called by the run when it has delivered what it got: some enumerations end quietly when cancelled, which must still count as cancelled.</summary>
    public void ThrowIfCancelled()
    {
        _hostCancellation.ThrowIfCancellationRequested();
        _stop.Token.ThrowIfCancellationRequested();
    }

    /// <summary>Called by the run after each delivery: no delivery after the host's cancel returned (it reaches the linked stop source on another thread).</summary>
    public void ThrowIfHostCancelled() => _hostCancellation.ThrowIfCancellationRequested();

    /// <summary>Closes the input.</summary>
    public void CompleteInput() => _input.Writer.TryComplete();

    /// <summary>Queues audio (the caller's copy); refuses it once the run has ended, with the run's error.</summary>
    public void Push(float[] samples, int sampleRate, int channels)
    {
        if (_run.IsCompleted)
        {
            ThrowEnded();
        }

        if (samples.Length == 0)
        {
            return;
        }

        if (!_input.Writer.TryWrite(new AudioBuffer(samples, sampleRate, channels)))
        {
            ThrowEnded();
        }
    }

    /// <summary>Ends the input and waits for the run to end; throws the run's error.</summary>
    public void Finish()
    {
        _input.Writer.TryComplete();
        try
        {
            ThrowRunError();
        }
        finally
        {
            _stop.Dispose();
        }
    }

    /// <summary>Stops the run soon (the host's model unload, the engine's end) and waits for it; <paramref name="reason"/> is what a later push / finish reports.</summary>
    public void Abort(Exception reason)
    {
        Interlocked.CompareExchange(ref _abortReason, reason, null);
        try
        {
            _stop.Cancel();
        }
        catch (ObjectDisposedException)
        {
            // Finished meanwhile.
        }

        try
        {
            _run.GetAwaiter().GetResult();
        }
        catch (Exception)
        {
            // Reported by Finish.
        }
    }

    /// <summary>Waits up to <paramref name="timeout"/> for the run to end by itself (a model unload's drain time).</summary>
    public void WaitForEnd(TimeSpan timeout)
    {
        try
        {
            _run.Wait(timeout);
        }
        catch (Exception)
        {
            // Reported by Finish.
        }
    }

    private void ThrowEnded()
    {
        ThrowRunError();
        throw new NativeApiException(NativeStatus.InvalidState, _endedMessage);
    }

    /// <summary>Throws the run's error (the abort reason instead of the cancellation it caused); nothing when it succeeded.</summary>
    private void ThrowRunError()
    {
        try
        {
            _run.GetAwaiter().GetResult();
        }
        catch (OperationCanceledException) when (Failure() is { } failure)
        {
            throw failure;
        }
    }

    /// <summary>Why the run was stopped, when not by the host's cancellation.</summary>
    private Exception? Failure() => _hostCancellation.IsCancellationRequested ? null : Volatile.Read(ref _abortReason);
}
