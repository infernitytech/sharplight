namespace Sharplight.Audio;

/// <summary>Settings of <see cref="NativeAudioDeviceProvider"/> and of the native audio library behind it and the file codecs; bindable from configuration.</summary>
public sealed class NativeAudioDeviceOptions
{
    /// <summary>
    /// Uses the null backend: one virtual playback and one virtual capture device that consume and produce silence in real time, without
    /// touching hardware. For tests and headless machines. Default false.
    /// </summary>
    public bool UseNullBackend { get; set; }

    /// <summary>
    /// The path of the native audio library (<c>libsharplight_audio.so</c>, <c>.dylib</c>, <c>sharplight_audio.dll</c>), tried before the
    /// application's normal probing, or <see langword="null"/> (default) for the NuGet <c>runtimes/&lt;rid&gt;/native</c> asset. The library is
    /// loaded once per process, by the first codec or device that needs it: set it before, a different path afterwards throws
    /// <see cref="InvalidOperationException"/>. Without it the variable <c>SHARPLIGHT_AUDIO_LIBRARY</c> applies.
    /// </summary>
    public string? LibraryPath { get; set; }
}
