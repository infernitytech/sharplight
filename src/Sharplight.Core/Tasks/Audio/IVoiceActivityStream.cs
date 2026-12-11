namespace Sharplight.Audio;

/// <summary>
/// A stateful frame-by-frame voice activity analysis of one audio stream (#2873), created by <see cref="IVoiceActivityDetector.CreateStream"/>: push the
/// audio in pieces of any size as it arrives, and every call returns the speech probabilities of the detector frames it completed. The detector's state
/// (Silero: the LSTM state and the context samples before each frame) carries over from frame to frame, so a stream gives the probabilities of one
/// whole-buffer analysis of the same audio (<see cref="IVoiceActivityDetector.GetProbabilitiesAsync"/>), whatever the piece sizes.
/// </summary>
/// <remarks>
/// Probability <c>i</c> covers the detector's samples <c>[i · FrameSamples, (i + 1) · FrameSamples)</c> at the detector's rate, counted from the start of
/// the stream or the last <see cref="Reset"/> / <see cref="Flush"/>. Audio pushed at another rate (<see cref="SampleRate"/>) is resampled on the fly
/// (a delay of about 1 ms); the samples of the incomplete frame wait in the stream until the next call.
/// One stream is not thread-safe; several streams of one detector may run on different threads (the detector serializes their frames).
/// Dispose the stream when done; a stream fails with <see cref="ObjectDisposedException"/> once its detector is disposed.
/// </remarks>
public interface IVoiceActivityStream : IDisposable
{
    /// <summary>The sample rate of the mono audio this stream takes.</summary>
    public int SampleRate { get; }

    /// <summary>The number of the detector's samples (at its own <see cref="IVoiceActivityDetector.SampleRate"/>) one probability covers.</summary>
    public int FrameSamples { get; }

    /// <summary>The duration one probability covers.</summary>
    public TimeSpan FrameDuration { get; }

    /// <summary>The probabilities returned since the stream started (or since the last <see cref="Reset"/> / <see cref="Flush"/>).</summary>
    public long FrameCount { get; }

    /// <summary>The number of probabilities pushing <paramref name="samples"/> more samples returns now (the size <see cref="Push(ReadOnlySpan{float}, Span{float}, CancellationToken)"/> needs).</summary>
    /// <param name="samples">The samples of the next piece.</param>
    public int GetFrameCount(int samples);

    /// <summary>Analyzes the next piece of audio on the caller's thread and writes the probabilities of the frames it completed (the allocation-free form).</summary>
    /// <param name="samples">The next mono samples at <see cref="SampleRate"/>; any length, copied before the call returns.</param>
    /// <param name="probabilities">Room for at least <see cref="GetFrameCount"/> probabilities.</param>
    /// <param name="cancellationToken">Stops the analysis between frames; the stream must then be <see cref="Reset"/>.</param>
    /// <returns>The number of probabilities written.</returns>
    public int Push(ReadOnlySpan<float> samples, Span<float> probabilities, CancellationToken cancellationToken = default);

    /// <summary>Analyzes the next piece of audio on the caller's thread.</summary>
    /// <param name="samples">The next mono samples at <see cref="SampleRate"/>; any length, copied before the call returns.</param>
    /// <param name="cancellationToken">Stops the analysis between frames; the stream must then be <see cref="Reset"/>.</param>
    /// <returns>The probabilities of the frames this piece completed (possibly none), rented from the model's <see cref="BufferPool"/>: the caller disposes them.</returns>
    public PooledBuffer<float> Push(ReadOnlySpan<float> samples, CancellationToken cancellationToken = default);

    /// <summary>Analyzes the next piece of audio off the caller's thread.</summary>
    /// <param name="samples">The next mono samples at <see cref="SampleRate"/>; borrowed until the task completes.</param>
    /// <param name="cancellationToken">Stops the analysis between frames; the stream must then be <see cref="Reset"/>.</param>
    /// <returns>The probabilities of the frames this piece completed (possibly none), rented from the model's <see cref="BufferPool"/>: the caller disposes them.</returns>
    public Task<PooledBuffer<float>> ProcessAsync(ReadOnlyMemory<float> samples, CancellationToken cancellationToken = default);

    /// <summary>
    /// Ends the audio: completes the last, partial frame with zeros (as the whole-buffer analysis does at the end of an audio) and returns its probability, then
    /// starts over as after <see cref="Reset"/>. Without a partial frame nothing is returned.
    /// </summary>
    /// <param name="cancellationToken">Stops the analysis between frames.</param>
    /// <returns>The remaining probabilities (none or one; two at most when resampling), rented from the model's <see cref="BufferPool"/>: the caller disposes them.</returns>
    public PooledBuffer<float> Flush(CancellationToken cancellationToken = default);

    /// <summary>Starts over: clears the detector's state, the context and the buffered samples (e.g. when the client discards its audio).</summary>
    public void Reset();
}
