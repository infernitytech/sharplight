using Sharplight.Audio;

namespace Sharplight.Studio.Services.Audio;

/// <summary>A live microphone stream (<see cref="IAudioRecorder.StartStream"/>).</summary>
internal interface IAudioStream : IDisposable
{
    /// <summary>The captured audio in order, in buffers of a few tens of milliseconds; the sequence ends once the stream is stopped and drained. Read it once.</summary>
    public IAsyncEnumerable<AudioBuffer> Buffers { get; }

    /// <summary>The audio captured so far, in seconds.</summary>
    public double CapturedSeconds { get; }

    /// <summary>Stops capturing: the samples captured until now are still delivered, then <see cref="Buffers"/> ends.</summary>
    public void Stop();
}
