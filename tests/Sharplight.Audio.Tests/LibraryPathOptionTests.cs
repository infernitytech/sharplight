using Microsoft.Extensions.Options;
using Sharplight.Audio.Native;

namespace Sharplight.Audio.Tests;

/// <summary><see cref="NativeAudioDeviceOptions.LibraryPath"/> (#1091): the native library loads once per process, so a path set afterwards fails.</summary>
public sealed class LibraryPathOptionTests
{
    [Fact]
    public void ADifferentPathAfterTheLoadThrows()
    {
        _ = NativeAudioLibrary.IsAvailable;
        string other = Path.Combine(Path.GetTempPath(), "no-audio-library-here.so");
        Assert.Throws<InvalidOperationException>(() => new NativeAudioDeviceProvider(Options.Create(new NativeAudioDeviceOptions { LibraryPath = other })));
        using var provider = new NativeAudioDeviceProvider(Options.Create(new NativeAudioDeviceOptions { UseNullBackend = true }));
    }
}
