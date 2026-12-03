using System.Threading.Channels;
using Sharplight.Speech;
using Sharplight.Studio.Services.Runtime;

namespace Sharplight.Studio.ViewModels.Chat;

/// <summary>
/// An answer that is read aloud while it is generated (<see cref="ChatMediaViewModel.BeginSpeaking"/>): the streamed content goes in with
/// <see cref="Append"/>, <see cref="SpeakableSentences"/> cuts it into sentences and each one is queued to the synthesizer and player as soon
/// as it is complete. <see cref="Complete"/> speaks the rest once the answer is finished, <see cref="Cancel"/> stops at once (a failed
/// answer). When the chat model has a voice of its own, <see cref="OwnVoice"/> goes with the chat request and the model speaks the answer itself (the
/// sentences are then only read when it declines). Safe to call from the thread that reads the chat stream while the playback runs on another.
/// </summary>
internal sealed class SpokenAnswer
{
    private readonly Lock _lock = new();
    private readonly SpeakableSentences _cutter = new();
    private readonly Channel<string> _sentences = Channel.CreateUnbounded<string>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
    private readonly CancellationTokenSource _speech;

    /// <summary>Starts an answer whose playback stops with <paramref name="speech"/>.</summary>
    /// <param name="speech">Cancelled by Stop, a new answer or <see cref="Cancel"/>.</param>
    /// <param name="ownVoice">The chat model's own voice to request (<see cref="ChatInput.Voice"/>), or null.</param>
    internal SpokenAnswer(CancellationTokenSource speech, ChatVoice? ownVoice = null)
    {
        _speech = speech;
        OwnVoice = ownVoice;
    }

    /// <summary>
    /// The chat model's own voice: send it with the chat request (<see cref="ChatInput.Voice"/>), and the model speaks the answer itself; null when the chat
    /// model has none (the sentences are read by the chosen speech-synthesis model).
    /// </summary>
    public ChatVoice? OwnVoice { get; }

    /// <summary>The speakable sentences in the order they completed; the reader ends after <see cref="Complete"/>.</summary>
    internal ChannelReader<string> Sentences => _sentences.Reader;

    /// <summary>The playback: completes when the last sentence was played, the answer was stopped or reading failed (never throws).</summary>
    public Task Playback { get; internal set; } = Task.CompletedTask;

    /// <summary>Adds the next piece of the answer's content (Markdown) and queues the sentences it completed.</summary>
    /// <param name="delta">The content that follows what was appended before.</param>
    public void Append(string delta)
    {
        lock (_lock)
        {
            if (_speech.IsCancellationRequested)
            {
                return;
            }

            foreach (string sentence in _cutter.Append(delta))
            {
                _sentences.Writer.TryWrite(sentence);
            }
        }
    }

    /// <summary>The answer is complete: queues what is left to speak and lets the playback end after it.</summary>
    public void Complete()
    {
        lock (_lock)
        {
            if (_cutter.Flush() is { } rest && !_speech.IsCancellationRequested)
            {
                _sentences.Writer.TryWrite(rest);
            }

            _sentences.Writer.TryComplete();
        }

        // A model that ignored the voice has streamed its whole answer by now: read the sentences instead.
        OwnVoice?.Decline();
    }

    /// <summary>Stops reading this answer (it failed); nothing more is spoken.</summary>
    public void Cancel()
    {
        lock (_lock)
        {
            _sentences.Writer.TryComplete();
        }

        OwnVoice?.Dispose();
        try
        {
            _speech.Cancel();
        }
        catch (ObjectDisposedException)
        {
            // The playback already ended.
        }
    }
}
