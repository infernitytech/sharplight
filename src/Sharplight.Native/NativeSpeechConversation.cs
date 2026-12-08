using System.Runtime.InteropServices;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Speech;

namespace Sharplight.Native;

/// <summary>
/// What a speech conversation handle stands for (#1500): <see cref="ISpeechConversation.RespondStreamingAsync"/> of a loaded speech-to-speech model (Moshi) or of a
/// chat model that hears recordings and speaks (<see cref="Llm.Serving.Chat.ChatSpeechConversation"/>: Qwen2.5-Omni, MiniCPM-o), reading the pushed audio from a
/// channel on a task of its own and passing the model's text pieces and audio to the host's callbacks there (one at a time). It holds a lease on the model from the
/// start to the end of the run, and is the model's only conversation meanwhile (<see cref="NativeModel.Conversation"/>).
/// </summary>
internal sealed class NativeSpeechConversation
{
    private readonly NativeRun _run;
    private readonly unsafe delegate* unmanaged[Cdecl]<void*, byte*, double, void> _onText;
    private readonly unsafe delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> _onAudio;
    private readonly unsafe void* _userData;
    private readonly NativeModel _model;
    private readonly ModelLease _lease;

    private unsafe NativeSpeechConversation(NativeModel model, ModelLease lease, CancellationTokenSource stop, CancellationToken hostCancellation,
        delegate* unmanaged[Cdecl]<void*, byte*, double, void> onText, delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> onAudio, void* userData)
    {
        _model = model;
        _lease = lease;
        _run = new NativeRun(stop, hostCancellation, "The speech conversation has ended.");
        _onText = onText;
        _onAudio = onAudio;
        _userData = userData;
    }

    /// <summary>The engine's handle.</summary>
    public nint Engine => _model.Engine;

    /// <summary>Starts the run on <paramref name="client"/>; takes over <paramref name="lease"/> and <paramref name="stop"/> (also when it throws).</summary>
    public static unsafe NativeSpeechConversation Start(NativeModel model, ModelLease lease, ISpeechConversation client, SpeechConversationOptions options,
        CancellationTokenSource stop, CancellationToken hostCancellation, delegate* unmanaged[Cdecl]<void*, byte*, double, void> onText,
        delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> onAudio, void* userData)
    {
        var conversation = new NativeSpeechConversation(model, lease, stop, hostCancellation, onText, onAudio, userData);
        if (Interlocked.CompareExchange(ref model.Conversation, conversation, null) is not null)
        {
            lease.Dispose();
            stop.Dispose();
            throw new NativeApiException(NativeStatus.InvalidState,
                "A speech conversation runs on this model already; finish it first (a model holds one conversation at a time).");
        }

        conversation._run.Start(() => conversation.RunAsync(client, options));
        return conversation;
    }

    private async Task RunAsync(ISpeechConversation client, SpeechConversationOptions options)
    {
        try
        {
            await foreach (var update in client.RespondStreamingAsync(_run.Input, options, _run.StopToken).ConfigureAwait(false))
            {
                using var owned = update;
                Send(update);

                // sharplight_cancellation_cancel() reaches the linked stop source on another thread: nothing after the host's cancel returned.
                _run.ThrowIfHostCancelled();
            }

            // Some clients end the enumeration quietly when cancelled.
            _run.ThrowIfCancelled();
        }
        finally
        {
            _run.CompleteInput();
            _lease.Dispose();
            Interlocked.CompareExchange(ref _model.Conversation, null, this);
        }
    }

    /// <summary>The update's text pieces (in order, with their times), then its audio.</summary>
    private unsafe void Send(SpeechConversationUpdate update)
    {
        if (_onText != null)
        {
            foreach (var word in update.Words)
            {
                if (word.Text.Length == 0)
                {
                    continue;
                }

                byte* text = Utf8.Allocate(word.Text);
                NativeCallbacks.Enter();
                try
                {
                    _onText(_userData, text, word.Time.TotalMilliseconds);
                }
                finally
                {
                    NativeCallbacks.Exit();
                    NativeMemory.Free(text);
                }
            }
        }

        if (_onAudio != null && update.Audio.FrameCount > 0)
        {
            NativeSpeechSynthesis.Send(_onAudio, _userData, update.Audio, update.Time.TotalMilliseconds);
        }
    }

    /// <summary>Queues audio (the caller's copy); refuses it once the run has ended, with the run's error.</summary>
    public void Push(float[] samples, int sampleRate, int channels) => _run.Push(samples, sampleRate, channels);

    /// <summary>Ends the input and waits until the model's reply (and its listening time) is delivered; throws the run's error.</summary>
    public void Finish() => _run.Finish();

    /// <summary>Stops the run soon (the host's model unload, the engine's end) and waits for it; <paramref name="reason"/> is what a later push / finish reports.</summary>
    public void Abort(Exception reason) => _run.Abort(reason);

    /// <summary>Waits up to <paramref name="timeout"/> for the run to end by itself (a model unload's drain time).</summary>
    public void WaitForEnd(TimeSpan timeout) => _run.WaitForEnd(timeout);
}
