using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Sharplight.Audio;
using Sharplight.Video.Ffmpeg;

namespace Sharplight.Video;

/// <summary>
/// Reads video files with the FFmpeg libraries Sharplight ships (<see cref="BundledFfmpeg"/>): H.264, HEVC, VP8, VP9, AV1 (dav1d), ProRes,
/// MPEG-1/2/4, FFV1, GIF, APNG and more in MP4 / MOV, Matroska / WebM, AVI, MPEG-TS, Ogg and image sequences, with AAC, MP3, Opus, Vorbis,
/// FLAC, AC-3 and PCM audio. Decoding runs on the thread pool.
/// </summary>
internal sealed class FfmpegVideoDecoder : IVideoDecoder
{
    private const int FrameQueueLength = 4;
    private const int AudioQueueLength = 4;

    // Frames per chunk of ReadAudioChunksAsync: about 4 s at 16 kHz, 1.4 s at 48 kHz.
    private const int AudioChunkFrames = 1 << 16;
    private readonly BufferPool _pool;

    /// <summary>Creates the decoder.</summary>
    /// <param name="options">Where FFmpeg is (<see cref="SharplightVideoOptions.FfmpegDirectory"/>); <see langword="null"/> uses the defaults.</param>
    /// <param name="pool">The pool of the decoded frames' pixels (a registered <see cref="BufferPool"/>; <see langword="null"/>: <see cref="BufferPool.Shared"/>).</param>
    /// <exception cref="InvalidOperationException">FFmpeg was already loaded from another directory than <see cref="SharplightVideoOptions.FfmpegDirectory"/>.</exception>
    public FfmpegVideoDecoder(Microsoft.Extensions.Options.IOptions<SharplightVideoOptions>? options = null, BufferPool? pool = null)
    {
        FfmpegLoader.Configure(options?.Value.FfmpegDirectory);
        _pool = pool ?? BufferPool.Shared;
    }

    /// <inheritdoc />
    public bool IsAvailable => BundledFfmpeg.IsAvailable;

    /// <inheritdoc />
    public IReadOnlyList<string> FileExtensions { get; } =
        [".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".gif", ".apng", ".mpg", ".mpeg", ".ts", ".m2ts", ".flv", ".ogv", ".ivf", ".y4m"];

    /// <inheritdoc />
    public Task<VideoInfo> ProbeAsync(string path, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        BundledFfmpeg.ThrowIfUnavailable();
        return Task.Run(
            () =>
            {
                using var reader = new FfmpegVideoReader(path);
                return reader.Probe();
            },
            cancellationToken);
    }

    /// <inheritdoc />
    public async IAsyncEnumerable<VideoFrame> ReadFramesAsync(string path, VideoDecodeOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        BundledFfmpeg.ThrowIfUnavailable();
        VideoDecodeOptions settings = options ?? new VideoDecodeOptions();
        var channel = Channel.CreateBounded<VideoFrame>(new BoundedChannelOptions(FrameQueueLength) { SingleReader = true, SingleWriter = true });
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        Task producer = Task.Run(() => Produce(path, settings, channel.Writer, stop.Token), CancellationToken.None);
        try
        {
            // A decode error completes the channel with the exception, so it surfaces here.
            await foreach (VideoFrame frame in channel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                yield return frame;
            }
        }
        finally
        {
            // Stops the decoder when the consumer leaves early and waits for it to release the native resources.
            await stop.CancelAsync().ConfigureAwait(false);
            await producer.ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);
        }
    }

    /// <inheritdoc />
    public Task<AudioBuffer?> ReadAudioAsync(string path, int? sampleRate = null, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (sampleRate is int rate)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rate, nameof(sampleRate));
        }

        BundledFfmpeg.ThrowIfUnavailable();
        return Task.Run(
            () =>
            {
                using var reader = new FfmpegVideoReader(path);
                return reader.ReadAudio(sampleRate, cancellationToken);
            },
            cancellationToken);
    }

    /// <inheritdoc />
    public async IAsyncEnumerable<AudioBuffer> ReadAudioChunksAsync(string path, int? sampleRate = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (sampleRate is int rate)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rate, nameof(sampleRate));
        }

        BundledFfmpeg.ThrowIfUnavailable();
        var channel = Channel.CreateBounded<AudioBuffer>(new BoundedChannelOptions(AudioQueueLength) { SingleReader = true, SingleWriter = true });
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        Task producer = Task.Run(() => ProduceAudio(path, sampleRate, channel.Writer, stop.Token), CancellationToken.None);
        try
        {
            await foreach (AudioBuffer chunk in channel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                yield return chunk;
            }
        }
        finally
        {
            await stop.CancelAsync().ConfigureAwait(false);
            await producer.ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);

            // Chunks the consumer never took go back to the pool.
            while (channel.Reader.TryRead(out AudioBuffer? left))
            {
                left.Dispose();
            }
        }
    }

    private void ProduceAudio(string path, int? sampleRate, ChannelWriter<AudioBuffer> writer, CancellationToken cancellationToken)
    {
        try
        {
            using var reader = new FfmpegVideoReader(path, _pool);
            reader.ReadAudioChunks(sampleRate, AudioChunkFrames, chunk => Write(writer, chunk, cancellationToken), cancellationToken);
            writer.Complete();
        }
        catch (Exception exception)
        {
            writer.Complete(exception);
        }
    }

    private void Produce(string path, VideoDecodeOptions options, ChannelWriter<VideoFrame> writer, CancellationToken cancellationToken)
    {
        try
        {
            using var reader = new FfmpegVideoReader(path, _pool);
            reader.ReadFrames(options, frame => Write(writer, frame, cancellationToken), cancellationToken);
            writer.Complete();
        }
        catch (Exception exception)
        {
            writer.Complete(exception);
        }
    }

    private static void Write<T>(ChannelWriter<T> writer, T item, CancellationToken cancellationToken)
        where T : IDisposable
    {
        try
        {
            while (!writer.TryWrite(item))
            {
                if (!writer.WaitToWriteAsync(cancellationToken).AsTask().GetAwaiter().GetResult())
                {
                    throw new OperationCanceledException(cancellationToken);
                }
            }
        }
        catch
        {
            item.Dispose();
            throw;
        }
    }
}
