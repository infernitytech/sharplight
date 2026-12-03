using Sharplight.Audio;
using Sharplight.Video;

namespace Sharplight.Hosting.Tests;

/// <summary>An <see cref="IVideoDecoder"/> that only reports availability (hosting's wiring tests never decode).</summary>
internal sealed class StubVideoDecoder(bool available) : IVideoDecoder
{
    public bool IsAvailable => available;

    public IReadOnlyList<string> FileExtensions => [".mp4"];

    public Task<VideoInfo> ProbeAsync(string path, CancellationToken cancellationToken = default) => throw new NotSupportedException();

    public IAsyncEnumerable<VideoFrame> ReadFramesAsync(string path, VideoDecodeOptions? options = null, CancellationToken cancellationToken = default) =>
        throw new NotSupportedException();

    public Task<AudioBuffer?> ReadAudioAsync(string path, int? sampleRate = null, CancellationToken cancellationToken = default) => throw new NotSupportedException();
}
