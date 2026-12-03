using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;

namespace Sharplight.Studio.Tests;

/// <summary>The audio file codecs of the tests, resolved the way an application gets them: WAV only (<c>AddWavAudioCodecs</c>) or native (<c>AddSharplightAudio</c>).</summary>
internal static class TestAudioFiles
{
    private static readonly ServiceProvider s_wav = new ServiceCollection().AddWavAudioCodecs().BuildServiceProvider();
    private static readonly ServiceProvider s_native = new ServiceCollection().AddSharplightAudio().BuildServiceProvider();

    /// <summary>The built-in WAV decoder.</summary>
    public static IAudioFileDecoder WavDecoder => s_wav.GetRequiredService<IAudioFileDecoder>();

    /// <summary>The built-in WAV encoder.</summary>
    public static IAudioFileEncoder WavEncoder => s_wav.GetRequiredService<IAudioFileEncoder>();

    /// <summary>The native decoder (FLAC, MP3, Ogg; WAV when the native library is missing).</summary>
    public static IAudioFileDecoder NativeDecoder => s_native.GetRequiredService<IAudioFileDecoder>();

    /// <summary>The native encoder (WAV, Ogg Opus; WAV only when the native library is missing).</summary>
    public static IAudioFileEncoder NativeEncoder => s_native.GetRequiredService<IAudioFileEncoder>();
}
