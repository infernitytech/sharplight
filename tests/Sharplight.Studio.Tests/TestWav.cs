using Sharplight.Audio;

namespace Sharplight.Studio.Tests;

/// <summary>Reads and writes the WAV files of the tests through the built-in WAV codec (<see cref="TestAudioFiles"/>).</summary>
internal static class TestWav
{
    /// <summary>Reads a WAV file.</summary>
    /// <param name="path">The file.</param>
    public static AudioBuffer Read(string path) => TestAudioFiles.WavDecoder.Decode(path);

    /// <summary>Reads a WAV file from a stream (to its end).</summary>
    /// <param name="stream">The stream; not disposed.</param>
    public static AudioBuffer Read(Stream stream)
    {
        using var copy = new MemoryStream();
        stream.CopyTo(copy);
        return TestAudioFiles.WavDecoder.Decode(copy.ToArray());
    }

    /// <summary>Writes a 16-bit WAV file.</summary>
    /// <param name="path">The file (created or replaced).</param>
    /// <param name="audio">The audio.</param>
    public static void Write(string path, AudioBuffer audio) => TestAudioFiles.WavEncoder.Save(audio, path);

    /// <summary>Writes a 16-bit WAV file to a stream.</summary>
    /// <param name="stream">The stream; not disposed.</param>
    /// <param name="audio">The audio.</param>
    public static void Write(Stream stream, AudioBuffer audio)
    {
        using var wav = TestAudioFiles.WavEncoder.Encode(audio);
        stream.Write(wav.Span);
    }
}
