using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Studio.Services.Settings;

namespace Sharplight.Studio.Services.Audio;

/// <summary>
/// What every audio player in Studio shares: the volume and mute switch (saved in the settings and applied to everything played,
/// streamed speech and video sound included) and which player has the output, so starting one pauses the other.
/// </summary>
internal sealed partial class AudioPlaybackHub : ObservableObject
{
    private readonly ISettingsService? _settings;
    private readonly Lock _gate = new();
    private object? _owner;
    private Action? _release;
    private volatile float _gain;

    /// <summary>Creates the hub with the saved volume.</summary>
    /// <param name="settings">Where the volume is read from and saved to; null keeps it in memory (tests).</param>
    public AudioPlaybackHub(ISettingsService? settings = null)
    {
        _settings = settings;
        Volume = Math.Clamp(settings?.Current.PlaybackVolume ?? 1, 0, 1);
        IsMuted = settings?.Current.PlaybackMuted ?? false;
        UpdateGain();
    }

    /// <summary>The volume slider's position, 0 to 1 (the gain follows a cubic curve, see <see cref="Gain"/>).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(VolumeText), nameof(VolumeIcon), nameof(VolumeTip))]
    public partial double Volume { get; set; }

    /// <summary>Nothing is heard.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(VolumeIcon), nameof(VolumeTip))]
    public partial bool IsMuted { get; set; }

    /// <summary>The factor applied to the samples: 0 when muted, else <see cref="Volume"/> cubed (about 60 dB of range, even steps to the ear).</summary>
    public float Gain => _gain;

    /// <summary>The volume in percent.</summary>
    public string VolumeText => $"{Math.Round(Volume * 100)} %";

    /// <summary>The icon of the mute button.</summary>
    public string VolumeIcon => IsMuted || Volume <= 0 ? "IconSpeakerMuted" : "IconSpeaker";

    /// <summary>The tooltip of the mute button.</summary>
    public string VolumeTip => IsMuted ? "Unmute" : $"Mute (volume {VolumeText})";

    /// <summary>Mutes or unmutes every player.</summary>
    [RelayCommand]
    private void ToggleMute() => IsMuted = !IsMuted;

    /// <summary>
    /// Gives the output to <paramref name="owner"/>: the player that had it before is released (paused or stopped) through the action it
    /// passed. Claiming again as the same owner only replaces the action.
    /// </summary>
    /// <param name="owner">The player taking the output.</param>
    /// <param name="release">How to pause or stop <paramref name="owner"/> when another player claims the output.</param>
    public void Claim(object owner, Action release)
    {
        Action? previous = null;
        lock (_gate)
        {
            if (!ReferenceEquals(_owner, owner))
            {
                previous = _release;
            }

            _owner = owner;
            _release = release;
        }

        previous?.Invoke();
    }

    /// <summary>Gives the output back when <paramref name="owner"/> still has it (it stopped by itself).</summary>
    /// <param name="owner">The player that stopped.</param>
    public void Release(object owner)
    {
        lock (_gate)
        {
            if (ReferenceEquals(_owner, owner))
            {
                _owner = null;
                _release = null;
            }
        }
    }

    partial void OnVolumeChanged(double value)
    {
        double clamped = Math.Clamp(double.IsFinite(value) ? value : 1, 0, 1);
        if (clamped != value)
        {
            Volume = clamped;
            return;
        }

        if (IsMuted && value > 0)
        {
            IsMuted = false;
        }

        UpdateGain();
        Save();
    }

    partial void OnIsMutedChanged(bool value)
    {
        UpdateGain();
        Save();
    }

    private void UpdateGain() => _gain = IsMuted ? 0f : (float)(Volume * Volume * Volume);

    private void Save()
    {
        if (_settings is null)
        {
            return;
        }

        double volume = Math.Round(Volume, 2);
        bool muted = IsMuted;
        if (_settings.Current.PlaybackVolume != volume || _settings.Current.PlaybackMuted != muted)
        {
            _settings.Update(settings => settings with { PlaybackVolume = volume, PlaybackMuted = muted });
        }
    }
}
