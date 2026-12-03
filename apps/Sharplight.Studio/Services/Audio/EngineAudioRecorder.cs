using Sharplight.Audio;
using Sharplight.Studio.Services.Settings;

namespace Sharplight.Studio.Services.Audio;

/// <summary>Records the microphone through Sharplight.Audio (mono, 16 kHz) on the input device chosen in the settings.</summary>
internal sealed class EngineAudioRecorder(IAudioDeviceProvider devices, IAudioFileEncoder encoder, ISettingsService settings) : IAudioRecorder
{
    private const int SampleRate = 16000;

    /// <inheritdoc/>
    public bool IsAvailable => devices.IsAvailable && devices.GetDevices(AudioDeviceKind.Capture).Count > 0;

    /// <inheritdoc/>
    public string Description => IsAvailable
        ? $"Records through {devices.Description}."
        : $"No microphone found ({devices.Description}); choose an audio file instead.";

    /// <inheritdoc/>
    public IRecording Start(string path)
    {
        if (!IsAvailable)
        {
            throw new NotSupportedException(Description);
        }

        return new CaptureRecording(Open(SampleRate, TimeSpan.FromSeconds(2)), encoder, path);
    }

    /// <inheritdoc/>
    public IAudioStream StartStream(int sampleRate)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        if (!IsAvailable)
        {
            throw new NotSupportedException(Description);
        }

        return new CaptureStream(Open(sampleRate, TimeSpan.FromSeconds(1)));
    }

    private IAudioInput Open(int sampleRate, TimeSpan buffer)
    {
        var options = new AudioStreamOptions
        {
            SampleRate = sampleRate,
            Channels = 1,
            BufferDuration = buffer,
            DeviceName = AudioDeviceChoice.Resolve(devices, AudioDeviceKind.Capture, settings.Current.AudioInputDevice),
        };
        IAudioInput input = devices.OpenInput(options);
        try
        {
            input.Start();
        }
        catch
        {
            input.Dispose();
            throw;
        }

        return input;
    }
}
