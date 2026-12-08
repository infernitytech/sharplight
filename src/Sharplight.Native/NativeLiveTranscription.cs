using System.Runtime.InteropServices;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Speech;

namespace Sharplight.Native;

/// <summary>
/// What a live transcription handle stands for (#959): <see cref="ISpeechRecognizer.TranscribeLiveAsync"/> of a loaded speech recognition model, reading the pushed
/// audio from a channel on a task of its own and passing each update to the host's callback there (one at a time). It holds a lease on the model from the start to
/// the end of the run, and is the model's only live transcription meanwhile (<see cref="NativeModel.Live"/>), holding its <see cref="NativeModel.Recognizer"/>.
/// </summary>
internal sealed class NativeLiveTranscription
{
    /// <summary>Flag <c>SHARPLIGHT_LIVE_NO_PARTIALS</c> (translation is <c>SHARPLIGHT_TRANSCRIBE_TRANSLATE</c>, shared with whole recordings).</summary>
    public const uint NoPartials = 2;

    private readonly NativeRun _run;
    private readonly unsafe delegate* unmanaged[Cdecl]<void*, NativeTranscriptUpdate*, void> _callback;
    private readonly unsafe void* _userData;
    private readonly NativeModel _model;
    private readonly ModelLease _lease;

    private unsafe NativeLiveTranscription(NativeModel model, ModelLease lease, CancellationTokenSource stop, CancellationToken hostCancellation,
        delegate* unmanaged[Cdecl]<void*, NativeTranscriptUpdate*, void> callback, void* userData)
    {
        _model = model;
        _lease = lease;
        _run = new NativeRun(stop, hostCancellation, "The live transcription has ended.");
        _callback = callback;
        _userData = userData;
    }

    /// <summary>The engine's handle.</summary>
    public nint Engine => _model.Engine;

    /// <summary>Whether the run has ended (input finished and flushed, cancelled or failed).</summary>
    public bool Ended => _run.Ended;

    /// <summary>Starts the run on <paramref name="recognizer"/>; takes over <paramref name="lease"/> and <paramref name="stop"/> (also when it throws).</summary>
    public static unsafe NativeLiveTranscription Start(NativeModel model, ModelLease lease, ISpeechRecognizer recognizer, SpeechRecognitionOptions options,
        CancellationTokenSource stop, CancellationToken hostCancellation, delegate* unmanaged[Cdecl]<void*, NativeTranscriptUpdate*, void> callback, void* userData)
    {
        var live = new NativeLiveTranscription(model, lease, stop, hostCancellation, callback, userData);
        if (Interlocked.CompareExchange(ref model.Live, live, null) is not null)
        {
            lease.Dispose();
            stop.Dispose();
            throw new NativeApiException(NativeStatus.InvalidState,
                "A live transcription runs on this model already; finish it first (a speech model runs one at a time).");
        }

        if (!model.Recognizer.Wait(0))
        {
            Interlocked.CompareExchange(ref model.Live, null, live);
            lease.Dispose();
            stop.Dispose();
            throw new NativeApiException(NativeStatus.InvalidState,
                "A transcription (sharplight_model_transcribe) runs on this model; start the live transcription when it has returned (a speech model runs one at a time).");
        }

        live._run.Start(() => live.RunAsync(recognizer, options));
        return live;
    }

    private async Task RunAsync(ISpeechRecognizer recognizer, SpeechRecognitionOptions options)
    {
        try
        {
            // Through the interface: recognizers that stream natively override it.
            await foreach (var update in recognizer.TranscribeLiveAsync(_run.Input, options, _run.StopToken).ConfigureAwait(false))
            {
                Send(update);

                // sharplight_cancellation_cancel() reaches the linked stop source on another thread: no update after the host's cancel returned.
                _run.ThrowIfHostCancelled();
            }

            // Some recognizers end the enumeration quietly when cancelled.
            _run.ThrowIfCancelled();
        }
        finally
        {
            _run.CompleteInput();
            _model.Recognizer.Release();
            _lease.Dispose();
            Interlocked.CompareExchange(ref _model.Live, null, this);
        }
    }

    private unsafe void Send(SpeechRecognitionUpdate update)
    {
        byte* text = Utf8.Allocate(update.Text);
        byte* language = update.Language is null ? null : Utf8.Allocate(update.Language);
        try
        {
            var native = new NativeTranscriptUpdate
            {
                StructSize = (uint)sizeof(NativeTranscriptUpdate),
                Kind = update.Kind == SpeechRecognitionUpdateKind.Final ? 1 : 0,
                StartMs = update.Start.TotalMilliseconds,
                EndMs = update.End.TotalMilliseconds,
                ReceivedMs = update.Received.TotalMilliseconds,
                Text = text,
                Language = language,
            };
            NativeCallbacks.Enter();
            try
            {
                _callback(_userData, &native);
            }
            finally
            {
                NativeCallbacks.Exit();
            }
        }
        finally
        {
            NativeMemory.Free(text);
            NativeMemory.Free(language);
        }
    }

    /// <summary>Queues audio (the caller's copy); refuses it once the run has ended, with the run's error.</summary>
    public void Push(float[] samples, int sampleRate, int channels) => _run.Push(samples, sampleRate, channels);

    /// <summary>Ends the input and waits until the rest is transcribed and its updates are delivered; throws the run's error.</summary>
    public void Finish() => _run.Finish();

    /// <summary>Stops the run soon (the host's model unload, the engine's end) and waits for it; <paramref name="reason"/> is what a later push / finish reports.</summary>
    public void Abort(Exception reason) => _run.Abort(reason);

    /// <summary>Waits up to <paramref name="timeout"/> for the run to end by itself (a model unload's drain time).</summary>
    public void WaitForEnd(TimeSpan timeout) => _run.WaitForEnd(timeout);
}
