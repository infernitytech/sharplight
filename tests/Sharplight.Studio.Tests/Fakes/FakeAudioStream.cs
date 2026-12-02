using System.Threading.Channels;
using Sharplight.Audio;
using Sharplight.Studio.Services.Audio;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A live "microphone" stream whose audio the test writes.</summary>
internal sealed class FakeAudioStream(int sampleRate) : IAudioStream
{
    private readonly Channel<AudioBuffer> _buffers = Channel.CreateUnbounded<AudioBuffer>();
    private long _samples;

    /// <summary>The rate the page asked for.</summary>
    public int SampleRate { get; } = sampleRate;

    /// <summary>The stream was stopped.</summary>
    public bool IsStopped { get; private set; }

    public IAsyncEnumerable<AudioBuffer> Buffers => _buffers.Reader.ReadAllAsync();

    public double CapturedSeconds => Interlocked.Read(ref _samples) / (double)SampleRate;

    /// <summary>Delivers <paramref name="seconds"/> of a quiet tone at the stream's rate.</summary>
    public void Speak(double seconds)
    {
        int count = (int)(seconds * SampleRate);
        Interlocked.Add(ref _samples, count);
        _buffers.Writer.TryWrite(new AudioBuffer(Enumerable.Range(0, count).Select(i => 0.1f * MathF.Sin(2 * MathF.PI * 200 * i / SampleRate)).ToArray(), SampleRate));
    }

    public void Stop()
    {
        IsStopped = true;
        _buffers.Writer.TryComplete();
    }

    public void Dispose() => Stop();
}
