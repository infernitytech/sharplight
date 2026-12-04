using Sharplight.Audio;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>
/// Asks a chat model to speak its answer in its own voice (<see cref="ChatInput.Voice"/>, #1180). MiniCPM-o speaks from the hidden states of the answer it
/// generates (its spoken prompt differs too), not arbitrary text, so the voice rides on the chat request itself: a model with a voice of its own
/// (<see cref="Models.ModelCapabilities.SpeechOutput"/>) <see cref="Attach"/>es the answer's audio before it streams any text; any other model, or one whose
/// voice failed to start, <see cref="Decline"/>s and the caller reads the text with a speech-synthesis model instead. <see cref="Dispose"/> stops the audio
/// and releases what the model holds for it (its lease); call it once the audio was played or is no longer wanted.
/// </summary>
/// <param name="name">The voice to speak with, or null for the model's default.</param>
internal sealed class ChatVoice(string? name = null) : IDisposable
{
    private readonly TaskCompletionSource<IAsyncEnumerable<AudioBuffer>?> _audio = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly Lock _lock = new();
    private IDisposable? _owner;
    private bool _disposed;

    /// <summary>The voice to speak with, or null for the model's default.</summary>
    public string? Name { get; } = name;

    /// <summary>The answer's audio (mono chunks, read once), or null when the model does not speak it (<see cref="Decline"/>, <see cref="Dispose"/>).</summary>
    public Task<IAsyncEnumerable<AudioBuffer>?> Audio => _audio.Task;

    /// <summary>Why the model does not speak the answer although it has a voice (its speech models failed to load, ...), or null.</summary>
    public Exception? Failure { get; private set; }

    /// <summary>The model speaks the answer: <paramref name="audio"/> yields it, <paramref name="owner"/> is disposed with this voice.</summary>
    /// <param name="audio">The answer's audio.</param>
    /// <param name="owner">What the audio needs until it was played (the spoken answer, the model's lease).</param>
    public void Attach(IAsyncEnumerable<AudioBuffer> audio, IDisposable owner)
    {
        lock (_lock)
        {
            if (!_disposed && !_audio.Task.IsCompleted)
            {
                _owner = owner;
                _audio.TrySetResult(audio);
                return;
            }
        }

        owner.Dispose();
    }

    /// <summary>The model does not speak the answer (no-op once attached).</summary>
    /// <param name="failure">Why, when the model has a voice that failed; null when it has none.</param>
    public void Decline(Exception? failure = null)
    {
        lock (_lock)
        {
            if (!_audio.Task.IsCompleted)
            {
                Failure = failure;
                _audio.TrySetResult(null);
            }
        }
    }

    /// <summary>Stops the audio and releases what it holds.</summary>
    public void Dispose()
    {
        IDisposable? owner;
        lock (_lock)
        {
            _disposed = true;
            owner = _owner;
            _owner = null;
            _audio.TrySetResult(null);
        }

        owner?.Dispose();
    }
}
