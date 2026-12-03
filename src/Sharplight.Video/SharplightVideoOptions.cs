namespace Sharplight.Video;

/// <summary>Settings of the video services of <c>Sharplight.Video</c>; bind from configuration or set through <c>AddSharplightVideo(configure)</c>.</summary>
public sealed class SharplightVideoOptions
{
    /// <summary>
    /// Whether the encoders offer the hardware codecs (NVENC, VideoToolbox, Media Foundation) that work on this machine. Each is tried once
    /// per process with a small trial encode. Defaults to true; ignored on Windows, where only the software codecs are offered.
    /// </summary>
    public bool EnableHardwareEncoders { get; set; } = true;

    /// <summary>
    /// A directory with Sharplight's FFmpeg libraries (<see cref="BundledFfmpeg.LibraryFileNames"/>), searched before the application's
    /// own, or <see langword="null"/> (default) for those of the application (the <c>runtimes/&lt;rid&gt;/native</c> assets). FFmpeg is
    /// loaded once per process, when the first encoder or decoder needs it: set it before, a different directory afterwards throws
    /// <see cref="InvalidOperationException"/>. Without it the variable <c>SHARPLIGHT_FFMPEG_DIR</c> applies.
    /// </summary>
    public string? FfmpegDirectory { get; set; }
}
