using CommunityToolkit.Mvvm.Input;
using Sharplight.Studio.Services;

namespace Sharplight.Studio.ViewModels.Audio;

/// <summary>One stem of a separation result with its own player and export.</summary>
internal sealed partial class StemViewModel
{
    private readonly AudioPageViewModel _page;

    /// <param name="page">The page whose exporter the stem uses.</param>
    /// <param name="services">The audio output and decoder of the stem's player.</param>
    /// <param name="name">The stem's name.</param>
    /// <param name="path">The stored WAV file.</param>
    public StemViewModel(AudioPageViewModel page, StudioServices services, string name, string path)
    {
        _page = page;
        Name = name;
        Path = path;
        Player = new AudioPlayerViewModel(services);
        _ = Player.LoadAsync(path);
    }

    /// <summary>The stem's name.</summary>
    public string Name { get; }

    /// <summary>The stored WAV file.</summary>
    public string Path { get; }

    /// <summary>The stem's player.</summary>
    public AudioPlayerViewModel Player { get; }

    /// <summary>Saves the stem where the user chooses.</summary>
    [RelayCommand]
    private Task SaveAsync() => _page.SaveFileAsync(Path, $"{Name}.wav");
}
