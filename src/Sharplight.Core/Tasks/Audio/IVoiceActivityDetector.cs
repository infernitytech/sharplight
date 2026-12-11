using Sharplight.Tasks;

namespace Sharplight.Audio;

/// <summary>
/// Voice activity detection (kind <see cref="Models.ModelKinds.VoiceActivity"/>): audio in, the stretches of speech out. Follows the task-client pattern of every model kind
/// (<see cref="ITaskClient"/>). The calls run off the caller's thread. Not thread-safe: use one detector per concurrent request.
/// </summary>
public interface IVoiceActivityDetector : ITaskClient
{
    /// <summary>The sample rate the detector analyzes (audio is converted to mono at this rate first).</summary>
    public int SampleRate { get; }

    /// <summary>The number of samples one probability covers.</summary>
    public int FrameSamples { get; }

    /// <summary>
    /// Starts a stateful frame-by-frame analysis of an audio stream (#2873): push the audio in pieces of any size as it arrives (a recording, a live
    /// connection) and get the probabilities of the frames each piece completes; the detector's state carries over between the pieces. Several streams
    /// of one detector may run at once (their frames are serialized).
    /// </summary>
    /// <param name="sampleRate">The rate of the mono audio the stream takes, or <see langword="null"/> for the detector's <see cref="SampleRate"/> (other rates are resampled on the fly).</param>
    /// <returns>The stream; the caller disposes it.</returns>
    public IVoiceActivityStream CreateStream(int? sampleRate = null);

    /// <summary>
    /// The speech probability of every frame of the audio (frame <c>i</c> covers the samples <c>[i · FrameSamples, (i + 1) · FrameSamples)</c> at <see cref="SampleRate"/>):
    /// one <see cref="CreateStream">stream</see> over the whole audio, flushed at its end.
    /// </summary>
    /// <param name="audio">The audio.</param>
    /// <param name="cancellationToken">Stops the analysis between frames.</param>
    /// <returns>One probability per frame, rented from the model's <see cref="BufferPool"/>: the caller owns it and disposes it (docs/api/buffers.md).</returns>
    public Task<PooledBuffer<float>> GetProbabilitiesAsync(AudioBuffer audio, CancellationToken cancellationToken = default);

    /// <summary>Finds the speech segments of the audio; their positions are in samples of the audio's own sample rate.</summary>
    /// <param name="audio">The audio.</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops the analysis between frames.</param>
    public Task<IReadOnlyList<SpeechSegment>> DetectAsync(AudioBuffer audio, VoiceActivityDetectionOptions? options = null, CancellationToken cancellationToken = default);

    /// <inheritdoc/>
    /// <remarks>
    /// The default analyzes one second of silence (#1468), so the first runs of the detector's graph and host code happen at load (Silero on the
    /// CPU: the first request on jfk.wav took 520 ms, a warm one 160 ms).
    /// </remarks>
    async Task ITaskClient.PrepareAsync(CancellationToken cancellationToken)
    {
        using var probabilities = await GetProbabilitiesAsync(new AudioBuffer(new float[SampleRate], SampleRate, 1), cancellationToken).ConfigureAwait(false);
    }
}
