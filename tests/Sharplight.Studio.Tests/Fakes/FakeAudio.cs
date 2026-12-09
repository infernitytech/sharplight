using Sharplight.Studio.Services.Audio;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>Audio output and microphone stand-ins: playback and recording are recorded, nothing is heard.</summary>
internal sealed class FakeAudio : IAudioPlayer, IAudioRecorder
{
    public bool IsAvailable { get; set; } = true;

    public string Description => IsAvailable ? "Fake audio." : "No audio device.";

    /// <summary>The shared volume (in memory).</summary>
    public AudioPlaybackHub Hub { get; } = new();

    /// <summary>Audio played so far through <see cref="PlayAsync"/>.</summary>
    public List<Sharplight.Audio.AudioBuffer> Played { get; } = [];

    /// <summary>The transport of the last <see cref="PlayAsync"/>.</summary>
    public AudioTransport? LastTransport { get; private set; }

    /// <summary>Gates playback: when set, <see cref="PlayAsync"/> waits for it (or cancellation).</summary>
    public TaskCompletionSource? PlayGate { get; set; }

    /// <summary>What a recording writes to the file when it stops.</summary>
    public Action<string>? OnRecorded { get; set; }

    public async Task PlayAsync(Sharplight.Audio.AudioBuffer audio, AudioTransport transport, CancellationToken cancellationToken)
    {
        Played.Add(audio);
        LastTransport = transport;
        if (PlayGate is { } gate)
        {
            await gate.Task.WaitAsync(cancellationToken);
        }

        transport.TakeSeek(out _);
        transport.Report(audio.Duration);
    }

    /// <summary>The buffers played through <see cref="PlayStreamAsync"/>, in order.</summary>
    public List<Sharplight.Audio.AudioBuffer> Streamed { get; } = [];

    public async Task PlayStreamAsync(IAsyncEnumerable<Sharplight.Audio.AudioBuffer> audio, CancellationToken cancellationToken)
    {
        await foreach (var buffer in audio.WithCancellation(cancellationToken))
        {
            Streamed.Add(buffer);
        }
    }

    /// <summary>Runs while the "microphone" opens (inside <see cref="Start"/>).</summary>
    public Action? OnStarting { get; set; }

    public IRecording Start(string path)
    {
        OnStarting?.Invoke();
        return new FakeRecording(() => OnRecorded?.Invoke(path));
    }

    /// <summary>The last stream <see cref="StartStream"/> started (a test writes the "microphone" audio into it).</summary>
    public FakeAudioStream? LastStream { get; private set; }

    /// <summary>Raised when a live stream starts.</summary>
    public event Action<FakeAudioStream>? StreamStarted;

    public IAudioStream StartStream(int sampleRate)
    {
        var stream = new FakeAudioStream(sampleRate);
        LastStream = stream;
        StreamStarted?.Invoke(stream);
        return stream;
    }

    private sealed class FakeRecording(Action stopped) : IRecording
    {
        public Task StopAsync()
        {
            stopped();
            return Task.CompletedTask;
        }

        public void Dispose()
        {
        }
    }
}
