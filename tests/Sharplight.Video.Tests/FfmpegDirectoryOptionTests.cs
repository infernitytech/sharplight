using Microsoft.Extensions.Options;
using Sharplight.Video.Ffmpeg;

namespace Sharplight.Video.Tests;

/// <summary><see cref="SharplightVideoOptions.FfmpegDirectory"/> (#1091): FFmpeg loads once per process, so a directory set afterwards fails.</summary>
public sealed class FfmpegDirectoryOptionTests
{
    [Fact]
    public void ADifferentDirectoryAfterTheLoadThrows()
    {
        _ = FfmpegLoader.Result;
        string other = Path.Combine(Path.GetTempPath(), "no-ffmpeg-here");
        Assert.Throws<InvalidOperationException>(() => FfmpegLoader.Configure(other));
        Assert.Throws<InvalidOperationException>(() => new FfmpegVideoDecoder(Options.Create(new SharplightVideoOptions { FfmpegDirectory = other })));
        FfmpegLoader.Configure(null);
        _ = new FfmpegVideoDecoder(Options.Create(new SharplightVideoOptions()));
    }
}
