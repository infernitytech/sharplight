namespace Sharplight.Audio;

/// <summary>
/// The token stage of a codec-based <see cref="IMusicGenerator"/>: the codec codes before the codec's decoder. A parity-test hook (codes are compared with the
/// reference pipeline's); reached by testing the client.
/// </summary>
internal interface IMusicCodeGenerator
{
    /// <summary>
    /// Generates the codec codes of the music (the codebook streams of the model's audio codec, the delay pattern removed). Stereo models return their
    /// codebooks in the decoder's order, left and right alternating (<c>L0, R0, L1, R1, ...</c>).
    /// </summary>
    /// <param name="request">What to generate.</param>
    /// <param name="options">Guidance, sampling and seed, or <see langword="null"/> for the model's defaults.</param>
    /// <param name="cancellationToken">Stops generation between steps.</param>
    /// <returns>The codes.</returns>
    public Task<CodecCodes> GenerateCodesAsync(MusicGenerationRequest request, MusicGenerationOptions? options = null, CancellationToken cancellationToken = default);
}
