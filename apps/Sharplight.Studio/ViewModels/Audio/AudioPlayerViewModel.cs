using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Audio;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Audio;

namespace Sharplight.Studio.ViewModels.Audio;

/// <summary>
/// One audio player (<c>AudioPlayerView</c>): play / pause, stop, skip, a waveform timeline to seek on, elapsed and total time, repeat,
/// and the shared volume. Every place in Studio that plays a clip uses one; starting a player pauses the one that played before.
/// </summary>
internal sealed partial class AudioPlayerViewModel : ObservableObject, IDisposable
{
    /// <summary>How far the skip buttons jump.</summary>
    public static readonly TimeSpan SkipStep = TimeSpan.FromSeconds(10);

    private const int PeakCount = 600;
    private const int PositionIntervalMilliseconds = 40;

    private readonly StudioServices _services;
    private AudioBuffer? _audio;
    private AudioTransport? _transport;
    private CancellationTokenSource? _playback;
    private bool _reporting;
    private int _loads;

    /// <summary>Creates an empty player.</summary>
    /// <param name="services">The audio output, decoder and platform services.</param>
    public AudioPlayerViewModel(StudioServices services)
    {
        _services = services;
    }

    /// <summary>The shared volume and mute switch.</summary>
    public AudioPlaybackHub Hub => _services.Player.Hub;

    /// <summary>The file being played, when the audio came from one (opened by the system player when there is no audio output).</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(OpenExternallyCommand))]
    public partial string? Path { get; private set; }

    /// <summary>Audio is loaded.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(TogglePlayCommand), nameof(StopCommand), nameof(SkipBackwardCommand), nameof(SkipForwardCommand))]
    public partial bool HasAudio { get; private set; }

    /// <summary>The sound is being heard (not paused).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(PlayIcon), nameof(PlayTip))]
    public partial bool IsPlaying { get; private set; }

    /// <summary>A playback is held at <see cref="Position"/>.</summary>
    [ObservableProperty]
    public partial bool IsPaused { get; private set; }

    /// <summary>The playback position in seconds; setting it seeks (the timeline binds it two-way).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(PositionText))]
    public partial double Position { get; set; }

    /// <summary>The length of the audio in seconds.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(DurationText))]
    public partial double Duration { get; private set; }

    /// <summary>The waveform outline the timeline draws (peaks scaled to 0..1), or null while there is no audio.</summary>
    [ObservableProperty]
    public partial IReadOnlyList<float>? Peaks { get; private set; }

    /// <summary>Playback starts again at the end.</summary>
    [ObservableProperty]
    public partial bool IsLooping { get; set; }

    /// <summary>Why the audio cannot be played or loaded; empty when all is well.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasMessage))]
    public partial string Message { get; private set; } = "";

    /// <summary>There is a <see cref="Message"/>.</summary>
    public bool HasMessage => Message.Length > 0;

    /// <summary>The elapsed time.</summary>
    public string PositionText => AudioFormat.Clock(TimeSpan.FromSeconds(Position));

    /// <summary>The length.</summary>
    public string DurationText => AudioFormat.Clock(TimeSpan.FromSeconds(Duration));

    /// <summary>The icon of the play button.</summary>
    public string PlayIcon => IsPlaying ? "IconPause" : "IconPlay";

    /// <summary>The tooltip of the play button.</summary>
    public string PlayTip => IsPlaying ? "Pause" : "Play";

    /// <summary>The decoded audio, or null.</summary>
    public AudioBuffer? Audio => _audio;

    /// <summary>Decodes <paramref name="path"/> and shows it, stopped at the start; a file that cannot be read leaves the player empty with a message.</summary>
    /// <param name="path">The audio file.</param>
    /// <returns>Whether the file could be loaded.</returns>
    public async Task<bool> LoadAsync(string path)
    {
        int load = Reset();
        Path = path;
        try
        {
            var decoder = _services.Decoder;
            var (audio, peaks) = await Task.Run(() =>
            {
                AudioBuffer decoded = decoder.Decode(path);
                return (decoded, WaveformPeaks.Of(decoded, PeakCount));
            });
            if (load != _loads)
            {
                return false;
            }

            Show(audio, peaks);
            return true;
        }
        catch (Exception error) when (error is IOException or InvalidDataException or NotSupportedException or UnauthorizedAccessException or ArgumentException or InvalidOperationException)
        {
            if (load == _loads)
            {
                Message = $"The audio could not be read: {error.Message}";
            }

            return false;
        }
    }

    /// <summary>Shows decoded audio, stopped at the start.</summary>
    /// <param name="audio">The audio.</param>
    /// <param name="path">The file it is stored in, if any.</param>
    public void Load(AudioBuffer audio, string? path = null)
    {
        ArgumentNullException.ThrowIfNull(audio);
        Reset();
        Path = path;
        Show(audio, WaveformPeaks.Of(audio, PeakCount));
    }

    /// <summary>Stops and empties the player.</summary>
    public void Clear()
    {
        Reset();
        Path = null;
    }

    /// <summary>Plays from the current position (from the start when at the end), pauses, or resumes.</summary>
    /// <returns>Completes when a playback this call started has ended (finished, stopped or failed).</returns>
    [RelayCommand(CanExecute = nameof(HasAudio), AllowConcurrentExecutions = true)]
    private async Task TogglePlayAsync()
    {
        if (_audio is not { } audio)
        {
            return;
        }

        if (_transport is { } running)
        {
            if (running.IsPaused)
            {
                Resume(running);
            }
            else
            {
                Pause();
            }

            return;
        }

        var player = _services.Player;
        if (!player.IsAvailable)
        {
            Message = player.Description;
            if (Path is { } path)
            {
                _services.Platform.Open(path);
            }

            return;
        }

        Message = "";
        double start = Position >= Duration - 0.05 ? 0 : Position;
        var transport = new AudioTransport(TimeSpan.FromSeconds(start)) { Loop = IsLooping };
        var playback = new CancellationTokenSource();
        _transport = transport;
        _playback = playback;
        SetPosition(start);
        IsPaused = false;
        IsPlaying = true;
        player.Hub.Claim(this, Pause);
        try
        {
            Task playing = Task.Run(() => player.PlayAsync(audio, transport, playback.Token), CancellationToken.None);
            while (!playing.IsCompleted)
            {
                await Task.WhenAny(playing, Task.Delay(PositionIntervalMilliseconds, CancellationToken.None));
                if (ReferenceEquals(_transport, transport))
                {
                    _services.Dispatcher.Post(() =>
                    {
                        if (ReferenceEquals(_transport, transport))
                        {
                            SetPosition(transport.Position.TotalSeconds);
                        }
                    });
                }
            }

            await playing;
        }
        catch (OperationCanceledException)
        {
            // Stopped.
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or NotSupportedException or System.ComponentModel.Win32Exception)
        {
            _services.Dispatcher.Post(() => Message = $"The audio could not be played: {error.Message}");
        }
        finally
        {
            playback.Dispose();
            _services.Dispatcher.Post(() => Finished(transport));
        }
    }

    /// <summary>Stops and goes back to the start.</summary>
    [RelayCommand(CanExecute = nameof(HasAudio))]
    public void Stop()
    {
        EndPlayback();
        SetPosition(0);
    }

    /// <summary>Jumps back by <see cref="SkipStep"/>.</summary>
    [RelayCommand(CanExecute = nameof(HasAudio))]
    private void SkipBackward() => Position = Math.Max(0, Position - SkipStep.TotalSeconds);

    /// <summary>Jumps ahead by <see cref="SkipStep"/>.</summary>
    [RelayCommand(CanExecute = nameof(HasAudio))]
    private void SkipForward() => Position = Math.Min(Duration, Position + SkipStep.TotalSeconds);

    /// <summary>Opens the file in the system's audio program.</summary>
    [RelayCommand(CanExecute = nameof(CanOpenExternally))]
    private void OpenExternally()
    {
        if (Path is { } path)
        {
            _services.Platform.Open(path);
        }
    }

    private bool CanOpenExternally() => Path is not null;

    /// <summary>Holds the playback where it is (also what another player starting does to this one).</summary>
    public void Pause()
    {
        if (_transport is { } transport)
        {
            transport.IsPaused = true;
            SetPosition(transport.Position.TotalSeconds);
            IsPaused = true;
        }

        IsPlaying = false;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        EndPlayback();
    }

    partial void OnPositionChanged(double value)
    {
        if (_reporting)
        {
            return;
        }

        double clamped = Math.Clamp(double.IsFinite(value) ? value : 0, 0, Duration);
        if (clamped != value)
        {
            Position = clamped;
            return;
        }

        _transport?.Seek(TimeSpan.FromSeconds(value));
    }

    partial void OnIsLoopingChanged(bool value)
    {
        if (_transport is { } transport)
        {
            transport.Loop = value;
        }
    }

    private void Resume(AudioTransport transport)
    {
        _services.Player.Hub.Claim(this, Pause);
        transport.IsPaused = false;
        IsPaused = false;
        IsPlaying = true;
    }

    private void Finished(AudioTransport transport)
    {
        if (!ReferenceEquals(_transport, transport))
        {
            return;
        }

        _transport = null;
        _playback = null;
        _services.Player.Hub.Release(this);
        SetPosition(transport.Position.TotalSeconds);
        IsPlaying = false;
        IsPaused = false;
    }

    private void EndPlayback()
    {
        var playback = _playback;
        _transport = null;
        _playback = null;
        if (playback is not null)
        {
            try
            {
                playback.Cancel();
            }
            catch (ObjectDisposedException)
            {
                // The playback already ended.
            }

            _services.Player.Hub.Release(this);
        }

        IsPlaying = false;
        IsPaused = false;
    }

    private int Reset()
    {
        EndPlayback();
        _audio = null;
        Message = "";
        HasAudio = false;
        Peaks = null;
        Duration = 0;
        SetPosition(0);
        return ++_loads;
    }

    private void Show(AudioBuffer audio, float[] peaks)
    {
        _audio = audio;
        Duration = audio.Duration.TotalSeconds;
        Peaks = peaks;
        SetPosition(0);
        HasAudio = true;
        OnPropertyChanged(nameof(Audio));
    }

    private void SetPosition(double seconds)
    {
        _reporting = true;
        try
        {
            Position = Math.Clamp(seconds, 0, Duration);
        }
        finally
        {
            _reporting = false;
        }
    }
}
