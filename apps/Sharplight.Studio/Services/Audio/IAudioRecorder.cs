namespace Sharplight.Studio.Services.Audio;

/// <summary>Records the microphone to a WAV file.</summary>
internal interface IAudioRecorder
{
    /// <summary>Whether a microphone can be recorded on this machine (an audio input device was found).</summary>
    public bool IsAvailable { get; }

    /// <summary>Why <see cref="IsAvailable"/> is false, or what records the sound.</summary>
    public string Description { get; }

    /// <summary>Starts recording to <paramref name="path"/> (mono, 16 kHz, 16 bit).</summary>
    /// <param name="path">The WAV file to write.</param>
    /// <returns>The running recording; disposing it or <see cref="IRecording.StopAsync"/> finishes the file.</returns>
    public IRecording Start(string path);

    /// <summary>Starts streaming the microphone (mono): the captured samples arrive as buffers while it runs, for a model that listens live.</summary>
    /// <param name="sampleRate">The capture rate (the model's own rate saves a resampling step).</param>
    /// <returns>The running stream; <see cref="IAudioStream.Stop"/> ends it.</returns>
    public IAudioStream StartStream(int sampleRate);
}
