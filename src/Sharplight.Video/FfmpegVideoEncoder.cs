using Microsoft.Extensions.Options;
using Sharplight.Video.Ffmpeg;

namespace Sharplight.Video;

/// <summary>
/// Encodes one format (<see cref="VideoFormats.Mp4"/>, <see cref="VideoFormats.WebM"/>, <see cref="VideoFormats.Mov"/>,
/// <see cref="VideoFormats.Matroska"/>, <see cref="VideoFormats.Gif"/> or <see cref="VideoFormats.Apng"/>) with the FFmpeg libraries
/// Sharplight ships (<see cref="BundledFfmpeg"/>): H.264 (OpenH264), AV1 (SVT-AV1), VP9 / VP8 (libvpx), ProRes, FFV1, APNG, GIF with an
/// optimized palette, the hardware encoders of the machine, and an AAC / Opus / FLAC / PCM sound track from <see cref="VideoClip.Audio"/>.
/// Takes precedence over the managed GIF and APNG encoders (<see cref="Priority"/>); <see cref="IsAvailable"/> is false when the libraries
/// are missing, and the catalog then falls back to the managed encoders.
/// </summary>
internal sealed class FfmpegVideoEncoder : IVideoEncoder
{
    /// <summary>The <see cref="Priority"/> of the bundled encoders (the managed ones have 0).</summary>
    public const int BundledPriority = 10;

    private readonly FfmpegContainer _container;
    private readonly bool _hardware;

    /// <summary>Creates the encoder of one format.</summary>
    /// <param name="format">The format id (<see cref="VideoFormats"/>).</param>
    /// <param name="options">Whether hardware encoders are offered, and where FFmpeg is (<see cref="SharplightVideoOptions.FfmpegDirectory"/>);
    /// <see langword="null"/> uses the defaults.</param>
    /// <exception cref="ArgumentException">The format is not one of the bundled formats.</exception>
    /// <exception cref="InvalidOperationException">FFmpeg was already loaded from another directory than <see cref="SharplightVideoOptions.FfmpegDirectory"/>.</exception>
    public FfmpegVideoEncoder(string format, IOptions<SharplightVideoOptions>? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(format);
        FfmpegLoader.Configure(options?.Value.FfmpegDirectory);
        _container = FfmpegContainers.ForFormat(format);
        _hardware = options?.Value.EnableHardwareEncoders ?? true;
    }

    /// <summary>The formats this encoder class handles (one instance per format).</summary>
    public static IReadOnlyList<string> Formats { get; } = [.. FfmpegContainers.All.Select(c => c.Format)];

    /// <inheritdoc />
    public string Format => _container.Format;

    /// <inheritdoc />
    public IReadOnlyList<string> FileExtensions => _container.FileExtensions;

    /// <inheritdoc />
    public bool IsAvailable => BundledFfmpeg.IsAvailable;

    /// <inheritdoc />
    public int Priority => BundledPriority;

    /// <inheritdoc />
    /// <remarks>The first call tries the hardware encoders once (tens of milliseconds); call it off the UI thread.</remarks>
    public IReadOnlyList<VideoCodecInfo> Codecs => IsAvailable ? [.. UsableCodecs().Select(c => c.ToInfo(_container.AudioCodecs))] : [];

    /// <inheritdoc />
    public async Task EncodeAsync(VideoClip clip, Stream output, VideoEncodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(clip);
        ArgumentNullException.ThrowIfNull(output);
        BundledFfmpeg.ThrowIfUnavailable();
        VideoEncodeOptions settings = options ?? new VideoEncodeOptions();
        await Task.Run(
            () =>
            {
                FfmpegEncodePlan plan = FfmpegEncodePlanner.Create(_container, UsableCodecs(), clip, settings, output.CanSeek);
                FfmpegVideoWriter.Write(plan, clip, output, cancellationToken);
            },
            cancellationToken).ConfigureAwait(false);
    }

    private IReadOnlyList<FfmpegCodec> UsableCodecs() => FfmpegCodecProbe.Usable(_container, _hardware);
}
