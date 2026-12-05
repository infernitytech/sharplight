using Sharplight.Audio;

namespace Sharplight.Studio.Services.Audio;

/// <summary>Encoding for files the Studio keeps (run history attachments): they outlive the pooled buffer, so they are copied out of it.</summary>
internal static class AudioFileEncoderExtensions
{
    extension(IAudioFileEncoder encoder)
    {
        /// <summary>Encodes <paramref name="audio"/> (16-bit WAV) to a new array, returning the pooled buffer at once.</summary>
        /// <param name="audio">The audio.</param>
        /// <returns>The encoded file.</returns>
        public byte[] EncodeToArray(AudioBuffer audio)
        {
            using var encoded = encoder.Encode(audio);
            return encoded.ToArray();
        }
    }
}
