namespace Sharplight.Studio.Services.Audio;

/// <summary>
/// The controls of one playback, shared between the player view model (UI thread) and <see cref="IAudioPlayer.PlayAsync(Sharplight.Audio.AudioBuffer, AudioTransport, CancellationToken)"/>
/// (a worker): pause, seek and loop requests one way, the position the other. Cancelling the playback's token stops it.
/// </summary>
internal sealed class AudioTransport
{
    private readonly Lock _gate = new();
    private TimeSpan? _seek;
    private TimeSpan _position;
    private volatile bool _paused;
    private volatile bool _loop;

    /// <summary>Creates a transport that starts at <paramref name="start"/>.</summary>
    /// <param name="start">Where playback begins.</param>
    public AudioTransport(TimeSpan start = default)
    {
        _position = start;
        if (start > TimeSpan.Zero)
        {
            _seek = start;
        }
    }

    /// <summary>Playback holds (the output stops; queued sound stays queued) until this is cleared.</summary>
    public bool IsPaused
    {
        get => _paused;
        set => _paused = value;
    }

    /// <summary>Playback starts again from the beginning at the end instead of finishing.</summary>
    public bool Loop
    {
        get => _loop;
        set => _loop = value;
    }

    /// <summary>What has been heard so far: the position of the sound leaving the output now.</summary>
    public TimeSpan Position
    {
        get
        {
            lock (_gate)
            {
                return _seek ?? _position;
            }
        }
    }

    /// <summary>Asks the player to continue at <paramref name="position"/> (clamped to the audio by the player).</summary>
    /// <param name="position">The new position.</param>
    public void Seek(TimeSpan position)
    {
        lock (_gate)
        {
            _seek = position < TimeSpan.Zero ? TimeSpan.Zero : position;
        }
    }

    /// <summary>For the player: takes a pending seek request.</summary>
    /// <param name="position">The requested position.</param>
    /// <returns>Whether there was one.</returns>
    public bool TakeSeek(out TimeSpan position)
    {
        lock (_gate)
        {
            position = _seek ?? default;
            bool pending = _seek.HasValue;
            _seek = null;
            return pending;
        }
    }

    /// <summary>For the player: reports the position being heard (ignored while a seek request is pending).</summary>
    /// <param name="position">The position.</param>
    public void Report(TimeSpan position)
    {
        lock (_gate)
        {
            _position = position;
        }
    }
}
