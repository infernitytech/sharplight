using Sharplight.Tasks;

namespace Sharplight.Audio;

/// <summary>
/// A neural audio codec (kind <see cref="Models.ModelKinds.AudioCodec"/>: EnCodec, DAC, Mimi, SNAC, ...): audio in, discrete residual-vector-quantizer codes
/// out, and codes back to audio. Follows the task-client pattern of every model kind (<see cref="ITaskClient"/>). The calls run the compiled graphs off the
/// caller's thread. Not thread-safe: use one codec per concurrent request.
/// </summary>
public interface IAudioCodec : ITaskClient
{
    /// <summary>The sample rate of the audio the codec takes and returns.</summary>
    public int SampleRate { get; }

    /// <summary>The audio channels the codec takes and returns (1, or 2 for a stereo codec such as EnCodec 48 kHz).</summary>
    public int Channels => 1;

    /// <summary>The number of audio samples one frame of codes covers.</summary>
    public int SamplesPerFrame { get; }

    /// <summary>The frames per second (<c>SampleRate / SamplesPerFrame</c>).</summary>
    public double FrameRate { get; }

    /// <summary>The number of codebooks the codec has.</summary>
    public int CodebookCount { get; }

    /// <summary>The number of codebooks used when <see cref="AudioCodecOptions.Codebooks"/> is not set.</summary>
    public int DefaultCodebooks { get; }

    /// <summary>The number of entries of each codebook (the codes are in <c>[0, CodebookSize)</c>).</summary>
    public int CodebookSize { get; }

    /// <summary>
    /// Encodes audio: it is converted to <see cref="SampleRate"/> and <see cref="Channels"/> first (mono codecs average the channels, stereo codecs copy a
    /// mono signal into both), and zero-padded at the end to a whole number of frames (of each chunk, for chunked codecs).
    /// </summary>
    /// <param name="audio">The audio.</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops encoding between segments.</param>
    /// <returns>The codes; they own pooled memory, the caller disposes them.</returns>
    public Task<CodecCodes> EncodeAsync(AudioBuffer audio, AudioCodecOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Decodes codes back to audio at <see cref="SampleRate"/> with <see cref="Channels"/> channels; fewer codebooks than <see cref="CodebookCount"/> give a
    /// lower-quality reconstruction.
    /// </summary>
    /// <param name="codes">The codes.</param>
    /// <param name="cancellationToken">Stops decoding between segments.</param>
    /// <returns>The audio; it owns pooled memory, the caller disposes it. The codes are not disposed.</returns>
    public Task<AudioBuffer> DecodeAsync(CodecCodes codes, CancellationToken cancellationToken = default);
}
