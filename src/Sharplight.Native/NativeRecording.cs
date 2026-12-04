using Sharplight.Audio;

namespace Sharplight.Native;

/// <summary>A recording of a one-shot call (#1518): the host's samples copied into a pooled buffer, returned when the call is done.</summary>
/// <param name="buffer">The pooled copy.</param>
/// <param name="audio">The recording over <paramref name="buffer"/>.</param>
internal sealed class NativeRecording(PooledBuffer<float> buffer, AudioBuffer audio) : IDisposable
{
    /// <summary>The recording; valid until <see cref="Dispose"/>.</summary>
    public AudioBuffer Audio { get; } = audio;

    /// <summary>Returns the copy to the pool.</summary>
    public void Dispose() => buffer.Dispose();
}
