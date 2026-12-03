using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A codec without voices (EnCodec, Mimi, ...): codes are the samples, decoding returns silence.</summary>
internal sealed class FakePlainCodec : IAudioCodec
{
    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.AudioCodec, "fake-mimi", "mimi");

    public int SampleRate => 8000;

    public int SamplesPerFrame => 80;

    public double FrameRate => 100;

    public int CodebookCount => 8;

    public int DefaultCodebooks => 8;

    public int CodebookSize => 2048;

    public Task<CodecCodes> EncodeAsync(AudioBuffer audio, AudioCodecOptions? options = null, CancellationToken cancellationToken = default)
        => Task.FromResult(new CodecCodes(1, 1, new[] { 0 }));

    public Task<AudioBuffer> DecodeAsync(CodecCodes codes, CancellationToken cancellationToken = default) => Task.FromResult(new AudioBuffer(new float[80], SampleRate));

    public object? GetService(Type serviceType, object? serviceKey = null) => serviceKey is null && serviceType.IsInstanceOfType(this) ? this : null;

    public void Dispose()
    {
    }
}
