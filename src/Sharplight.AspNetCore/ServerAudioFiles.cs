using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;

namespace Sharplight.AspNetCore;

/// <summary>
/// Reads uploaded audio files and writes WAV answers with the container's <see cref="IAudioFileDecoder"/> / <see cref="IAudioFileEncoder"/>
/// (<c>AddSharplightServer</c> registers the WAV ones; <c>AddSharplightAudio()</c> adds FLAC, MP3 and Ogg uploads).
/// </summary>
internal static class ServerAudioFiles
{
    /// <summary>Decodes an uploaded file.</summary>
    /// <param name="http">The request (its services hold the decoder).</param>
    /// <param name="upload">The file's bytes.</param>
    /// <exception cref="InvalidDataException">The file is corrupt or in an unsupported format.</exception>
    public static AudioBuffer Decode(HttpContext http, MemoryStream upload)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentNullException.ThrowIfNull(upload);
        var decoder = http.RequestServices.GetService<IAudioFileDecoder>()
            ?? throw new InvalidOperationException("No IAudioFileDecoder is registered: call services.AddSharplightServer() or services.AddWavAudio().");
        return decoder.Decode(upload.GetBuffer().AsMemory(0, (int)upload.Length));
    }

    /// <summary>The encoder of the WAV answers.</summary>
    /// <param name="http">The request (its services hold the encoder).</param>
    public static IAudioFileEncoder Encoder(HttpContext http)
    {
        ArgumentNullException.ThrowIfNull(http);
        return http.RequestServices.GetService<IAudioFileEncoder>()
            ?? throw new InvalidOperationException("No IAudioFileEncoder is registered: call services.AddSharplightServer() or services.AddWavAudio().");
    }

    /// <summary>A 16-bit WAV file of <paramref name="audio"/>.</summary>
    /// <param name="http">The request (its services hold the encoder).</param>
    /// <param name="audio">The audio.</param>
    public static byte[] Wav(HttpContext http, AudioBuffer audio) => Encoder(http).Encode(audio);
}
