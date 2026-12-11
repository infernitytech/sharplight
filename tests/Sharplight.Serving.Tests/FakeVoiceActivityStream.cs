using Sharplight.Audio;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The stream of <see cref="FakeVoiceActivityDetector"/> (#2873): frame <c>i</c> is the stream's samples <c>[round(i · L), round((i + 1) · L))</c> with
/// <c>L = 512 · rate / 16000</c>, classified as the fake classifies a whole-buffer frame (no resampling: the sign rule does not depend on the rate).
/// </summary>
internal sealed class FakeVoiceActivityStream(FakeVoiceActivityDetector detector, int sampleRate) : IVoiceActivityStream
{
    private readonly List<float> _pending = [];

    public int SampleRate => sampleRate;

    public int FrameSamples => detector.FrameSamples;

    public TimeSpan FrameDuration => TimeSpan.FromSeconds((double)detector.FrameSamples / detector.SampleRate);

    public long FrameCount { get; private set; }

    private double FrameLength => detector.FrameSamples * (double)sampleRate / detector.SampleRate;

    public int GetFrameCount(int samples)
    {
        long frames = FrameCount;
        long available = _pending.Count + samples;
        while (End(frames) - Start(FrameCount) <= available)
        {
            frames++;
        }

        return (int)(frames - FrameCount);
    }

    public int Push(ReadOnlySpan<float> samples, Span<float> probabilities, CancellationToken cancellationToken = default)
    {
        detector.Count();
        int count = GetFrameCount(samples.Length);
        _pending.AddRange(samples);
        for (int i = 0; i < count; i++)
        {
            int length = (int)(End(FrameCount) - Start(FrameCount));
            probabilities[i] = FakeVoiceActivityDetector.Probability(_pending.GetRange(0, length).ToArray());
            _pending.RemoveRange(0, length);
            FrameCount++;
        }

        return count;
    }

    public PooledBuffer<float> Push(ReadOnlySpan<float> samples, CancellationToken cancellationToken = default)
    {
        var result = BufferPool.Shared.Rent<float>(GetFrameCount(samples.Length));
        Push(samples, result.Span, cancellationToken);
        return result;
    }

    public Task<PooledBuffer<float>> ProcessAsync(ReadOnlyMemory<float> samples, CancellationToken cancellationToken = default)
        => Task.FromResult(Push(samples.Span, cancellationToken));

    public PooledBuffer<float> Flush(CancellationToken cancellationToken = default)
    {
        var result = BufferPool.Shared.Rent<float>(_pending.Count > 0 ? 1 : 0);
        if (_pending.Count > 0)
        {
            result.Span[0] = FakeVoiceActivityDetector.Probability(_pending.ToArray());
        }

        Reset();
        return result;
    }

    public void Reset()
    {
        _pending.Clear();
        FrameCount = 0;
    }

    public void Dispose()
    {
    }

    private long Start(long frame) => (long)Math.Round(frame * FrameLength);

    private long End(long frame) => Start(frame + 1);
}
