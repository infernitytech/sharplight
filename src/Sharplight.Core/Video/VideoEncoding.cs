namespace Sharplight.Video;

/// <summary>The shared entry of the encoders that build a whole file in memory before writing it.</summary>
internal static class VideoEncoding
{
    /// <summary>Validates the arguments, encodes the clip on the thread pool and writes the result to <paramref name="output"/>.</summary>
    /// <param name="clip">The clip to encode.</param>
    /// <param name="output">Receives the encoded file.</param>
    /// <param name="options">The encode options, or <see langword="null"/> for the defaults.</param>
    /// <param name="encode">The blocking encoder of the whole file.</param>
    /// <param name="cancellationToken">Cancels the encode and the write.</param>
    public static async Task EncodeAsync(VideoClip clip, Stream output, VideoEncodeOptions? options,
        Func<VideoClip, VideoEncodeOptions, CancellationToken, byte[]> encode, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(clip);
        ArgumentNullException.ThrowIfNull(output);
        VideoEncodeOptions settings = options ?? new VideoEncodeOptions();
        byte[] bytes = await Task.Run(() => encode(clip, settings, cancellationToken), cancellationToken).ConfigureAwait(false);
        await output.WriteAsync(bytes, cancellationToken).ConfigureAwait(false);
    }
}
