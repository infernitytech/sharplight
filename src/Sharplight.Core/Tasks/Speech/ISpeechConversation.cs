using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>
/// Spoken conversation (kind <see cref="Models.ModelKinds.SpeechToSpeech"/>): the user's audio in, the model's spoken reply (and the text it says) out. Full-duplex models
/// such as Kyutai's Moshi listen and speak at once on one timeline: every 80 ms frame of the user's audio yields one frame of the model's audio, silence included, so a reply
/// overlaps or follows the user's speech the way the model chooses. Follows the task-client pattern of every model kind (<see cref="ITaskClient"/>); implementations come
/// from architecture packages (<see cref="ITaskClientFactory"/>). One conversation at a time per client.
/// </summary>
public interface ISpeechConversation : ITaskClient
{
    /// <summary>The sample rate of the produced audio and of the audio the model listens to (e.g. 24000; other input rates are resampled).</summary>
    public int SampleRate { get; }

    /// <summary>The audio samples of one step (one frame of the model's codec: 1920 at 24 kHz for Moshi).</summary>
    public int FrameSamples { get; }

    /// <summary>
    /// Runs the model over a whole recording of the user, followed by <see cref="SpeechConversationOptions.ListenAfter"/> of silence in which the model can finish its reply.
    /// </summary>
    /// <param name="input">The user's audio (any rate and channel count).</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops between steps.</param>
    /// <returns>The model's audio on the input's timeline (as long as the input plus the trailing silence) and its text.</returns>
    public Task<SpeechConversationResult> RespondAsync(AudioBuffer input, SpeechConversationOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Streams a conversation: the user's audio arrives in buffers of any length (a microphone's, at any rate), and the model's audio and text come back as they are produced,
    /// in chunks of <see cref="SpeechConversationOptions.ChunkFrames"/> frames. When <paramref name="input"/> ends, the model keeps listening to silence for
    /// <see cref="SpeechConversationOptions.ListenAfter"/>, then the enumeration ends.
    /// </summary>
    /// <param name="input">The user's audio, in order.</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops between steps; the enumeration ends.</param>
    public IAsyncEnumerable<SpeechConversationUpdate> RespondStreamingAsync(IAsyncEnumerable<AudioBuffer> input, SpeechConversationOptions? options = null,
        CancellationToken cancellationToken = default);
}
