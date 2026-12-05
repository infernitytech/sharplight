using Sharplight.Audio;
using Sharplight.Studio.Services.Settings;

namespace Sharplight.Studio.Services.Audio;

/// <summary>
/// Plays audio through Sharplight.Audio on the output device chosen in the settings. Sound is written to the device a little ahead of
/// time (<see cref="Lead"/>) and scaled by the hub's gain as it is written, so pause, seek and volume changes are heard within that lead.
/// </summary>
internal sealed class EngineAudioPlayer(IAudioDeviceProvider devices, ISettingsService settings, AudioPlaybackHub hub) : IAudioPlayer
{
    /// <summary>How much sound is queued ahead of the device: the delay of pause, seek and volume changes.</summary>
    internal static readonly TimeSpan Lead = TimeSpan.FromMilliseconds(120);

    private const int PollMilliseconds = 10;

    /// <inheritdoc/>
    public bool IsAvailable => devices.IsAvailable && devices.GetDevices(AudioDeviceKind.Playback).Count > 0;

    /// <inheritdoc/>
    public string Description => IsAvailable
        ? $"Plays through {devices.Description}."
        : $"No audio output found ({devices.Description}); the audio is saved and can be opened with the system player.";

    /// <inheritdoc/>
    public AudioPlaybackHub Hub => hub;

    /// <inheritdoc/>
    public async Task PlayAsync(AudioBuffer audio, AudioTransport transport, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ArgumentNullException.ThrowIfNull(transport);
        if (!IsAvailable)
        {
            throw new NotSupportedException(Description);
        }

        using IAudioOutput output = Open(audio);
        using AudioBuffer converted = await Task.Run(() => audio.ConvertTo(output.SampleRate, output.Channels), cancellationToken).ConfigureAwait(false);
        int channels = output.Channels;
        int rate = output.SampleRate;
        long total = converted.FrameCount;
        int lead = LeadFrames(rate);
        float[] scratch = new float[lead * channels];
        long next = 0;
        long floor = 0;
        bool running = false;
        try
        {
            while (true)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (transport.TakeSeek(out TimeSpan seek))
                {
                    next = Math.Clamp((long)Math.Round(seek.TotalSeconds * rate), 0, total);
                    floor = next;
                    transport.Report(TimeOf(next, rate));
                }

                if (transport.IsPaused)
                {
                    if (running)
                    {
                        output.Stop();
                        running = false;
                    }

                    await Task.Delay(PollMilliseconds, cancellationToken).ConfigureAwait(false);
                    continue;
                }

                if (!running)
                {
                    output.Start();
                    running = true;
                }

                int queued = output.QueuedFrames;
                transport.Report(TimeOf(Math.Max(floor, next - queued), rate));
                if (next >= total)
                {
                    if (transport.Loop && total > 0)
                    {
                        next = 0;
                        floor = 0;
                        continue;
                    }

                    if (queued == 0)
                    {
                        transport.Report(TimeOf(total, rate));
                        return;
                    }

                    await Task.Delay(PollMilliseconds, cancellationToken).ConfigureAwait(false);
                    continue;
                }

                int frames = (int)Math.Min(Math.Min(lead - queued, output.FreeFrames), total - next);
                int accepted = frames <= 0 ? 0 : WriteScaled(output, converted.Samples.Span.Slice((int)(next * channels), frames * channels), scratch);
                next += accepted;
                if (accepted < frames || frames <= 0)
                {
                    await Task.Delay(PollMilliseconds, cancellationToken).ConfigureAwait(false);
                }
            }
        }
        catch (OperationCanceledException)
        {
            output.Stop();
            throw;
        }
    }

    /// <inheritdoc/>
    public async Task PlayStreamAsync(IAsyncEnumerable<AudioBuffer> audio, CancellationToken cancellationToken)
    {
        if (!IsAvailable)
        {
            throw new NotSupportedException(Description);
        }

        IAudioOutput? output = null;
        try
        {
            float[] scratch = [];
            await foreach (AudioBuffer buffer in audio.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                using AudioBuffer received = buffer;
                output ??= Open(buffer);
                if (scratch.Length == 0)
                {
                    scratch = new float[LeadFrames(output.SampleRate) * output.Channels];
                }

                using AudioBuffer converted = buffer.ConvertTo(output.SampleRate, output.Channels);
                output.Start();
                await QueueAsync(output, converted.Samples, scratch, cancellationToken).ConfigureAwait(false);
            }

            if (output is not null)
            {
                await output.DrainAsync(cancellationToken).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException)
        {
            output?.Stop();
            throw;
        }
        finally
        {
            output?.Dispose();
        }
    }

    private IAudioOutput Open(AudioBuffer audio) => devices.OpenOutput(new AudioStreamOptions
    {
        SampleRate = audio.SampleRate,
        Channels = Math.Min(audio.Channels, 2),
        DeviceName = AudioDeviceChoice.Resolve(devices, AudioDeviceKind.Playback, settings.Current.AudioOutputDevice),
    });

    /// <summary>Writes <paramref name="samples"/> at the hub's gain, keeping at most <see cref="Lead"/> queued ahead of the device.</summary>
    private async Task QueueAsync(IAudioOutput output, ReadOnlyMemory<float> samples, float[] scratch, CancellationToken cancellationToken)
    {
        int channels = output.Channels;
        int lead = scratch.Length / channels;
        int offset = 0;
        while (offset < samples.Length)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int frames = Math.Min(Math.Min(lead - output.QueuedFrames, output.FreeFrames), (samples.Length - offset) / channels);
            int accepted = frames <= 0 ? 0 : WriteScaled(output, samples.Span.Slice(offset, frames * channels), scratch);
            offset += accepted * channels;
            if (accepted < frames || frames <= 0)
            {
                await Task.Delay(PollMilliseconds, cancellationToken).ConfigureAwait(false);
            }
        }
    }

    private int WriteScaled(IAudioOutput output, ReadOnlySpan<float> samples, float[] scratch)
    {
        float gain = hub.Gain;
        if (gain == 1f)
        {
            return output.Write(samples);
        }

        Span<float> scaled = scratch.AsSpan(0, samples.Length);
        for (int i = 0; i < samples.Length; i++)
        {
            scaled[i] = samples[i] * gain;
        }

        return output.Write(scaled);
    }

    private static int LeadFrames(int sampleRate) => Math.Max(1, (int)(sampleRate * Lead.TotalSeconds));

    private static TimeSpan TimeOf(long frames, int sampleRate) => TimeSpan.FromSeconds((double)frames / sampleRate);
}
