using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A voice activity detector (16 kHz, 512-sample frames like Silero) that tells a smooth tone from noise by level-independent means: a frame's speech probability is
/// 0.9 when nearly all neighboring samples share their sign (a low tone), else 0.1 (sign-flipping noise, however loud) (#1780).
/// </summary>
internal sealed class FakeVoiceActivityDetector : IVoiceActivityDetector
{
    private int _calls;

    public TaskClientMetadata Metadata { get; } = new("voice-activity", "fake-silero", "fake");

    public int SampleRate => 16000;

    public int FrameSamples => 512;

    /// <summary>The number of <see cref="GetProbabilitiesAsync"/> calls and stream pushes.</summary>
    public int Calls => Volatile.Read(ref _calls);

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public IVoiceActivityStream CreateStream(int? sampleRate = null)
        => new FakeVoiceActivityStream(this, sampleRate ?? SampleRate);

    /// <summary>Counts a call.</summary>
    internal void Count()
        => Interlocked.Increment(ref _calls);

    /// <summary>The probability of a frame of samples (at any rate).</summary>
    internal static float Probability(ReadOnlySpan<float> frame)
    {
        int same = 0;
        for (int j = 1; j < frame.Length; j++)
        {
            same += MathF.Sign(frame[j]) == MathF.Sign(frame[j - 1]) && frame[j] != 0 ? 1 : 0;
        }

        return frame.Length > 1 && same >= 0.9 * (frame.Length - 1) ? 0.9f : 0.1f;
    }

    public Task<PooledBuffer<float>> GetProbabilitiesAsync(AudioBuffer audio, CancellationToken cancellationToken = default)
    {
        Interlocked.Increment(ref _calls);
        using var mono = audio.ConvertTo(SampleRate, 1);
        var samples = mono.Samples.Span;
        int frames = (samples.Length + FrameSamples - 1) / FrameSamples;
        var result = BufferPool.Shared.Rent<float>(frames);
        for (int i = 0; i < frames; i++)
        {
            result.Span[i] = Probability(samples.Slice(i * FrameSamples, Math.Min(FrameSamples, samples.Length - (i * FrameSamples))));
        }

        return Task.FromResult(result);
    }

    public Task<IReadOnlyList<SpeechSegment>> DetectAsync(AudioBuffer audio, VoiceActivityDetectionOptions? options = null, CancellationToken cancellationToken = default)
        => throw new NotSupportedException();

    public void Dispose()
    {
    }
}
