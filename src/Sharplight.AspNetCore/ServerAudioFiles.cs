using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;

namespace Sharplight.AspNetCore;

/// <summary>
/// Reads uploaded audio files and writes WAV answers with the container's <see cref="IAudioFileDecoder"/> / <see cref="IAudioFileEncoder"/>
/// (<c>AddSharplightServer</c> registers the WAV ones; <c>AddSharplightAudio()</c> adds FLAC, MP3 and Ogg uploads), else with the built-in WAV codec.
/// </summary>
internal static class ServerAudioFiles
{
    private static readonly WavAudioFileDecoder s_wavDecoder = new();
    private static readonly WavAudioFileEncoder s_wavEncoder = new();

    /// <summary>Decodes an uploaded file.</summary>
    /// <param name="http">The request (its services hold the decoder).</param>
    /// <param name="upload">The file's bytes (read only during the call; uploads come through <see cref="ServerBuffers.DecodeAudioAsync"/>, a pooled buffer).</param>
    /// <exception cref="InvalidDataException">The file is corrupt or in an unsupported format.</exception>
    public static AudioBuffer Decode(HttpContext http, ReadOnlyMemory<byte> upload)
    {
        ArgumentNullException.ThrowIfNull(http);
        var decoder = http.RequestServices.GetService<IAudioFileDecoder>() ?? s_wavDecoder;
        return decoder.Decode(upload);
    }

    /// <summary>The encoder of the WAV answers.</summary>
    /// <param name="http">The request (its services hold the encoder).</param>
    public static IAudioFileEncoder Encoder(HttpContext http)
    {
        ArgumentNullException.ThrowIfNull(http);
        return http.RequestServices.GetService<IAudioFileEncoder>() ?? s_wavEncoder;
    }

    /// <summary>A 16-bit WAV file of <paramref name="audio"/>, in a pooled buffer the caller disposes.</summary>
    /// <param name="http">The request (its services hold the encoder).</param>
    /// <param name="audio">The audio.</param>
    public static PooledBuffer<byte> Wav(HttpContext http, AudioBuffer audio) => Encoder(http).Encode(audio);
}
