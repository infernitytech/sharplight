using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Platform;

namespace Sharplight.Studio.ViewModels.Image;

/// <summary>
/// The ControlNet of an image model (the load panel and the Image page share it): none, or one file or diffusers folder, chosen from the
/// library's ControlNets, a file or a folder. Changes raise <see cref="Changed"/>.
/// </summary>
internal sealed partial class ControlNetPickerViewModel : ObservableObject
{
    private readonly IPlatformServices _platform;
    private readonly Func<IReadOnlyList<LibraryEntry>> _library;

    /// <param name="platform">The file and folder pickers.</param>
    /// <param name="library">The library entries; the ControlNets among them are offered.</param>
    public ControlNetPickerViewModel(IPlatformServices platform, Func<IReadOnlyList<LibraryEntry>> library)
    {
        _platform = platform;
        _library = library;
    }

    /// <summary>Raised when the ControlNet was chosen or removed.</summary>
    public event EventHandler? Changed;

    /// <summary>The ControlNet file or folder, or empty for none.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasControlNet), nameof(Name), nameof(Available))]
    public partial string Path { get; set; } = "";

    /// <summary>A ControlNet is chosen.</summary>
    public bool HasControlNet => Path.Length > 0;

    /// <summary>The file or folder name shown (the folder's name for a diffusers weights file).</summary>
    public string Name => NameOf(Path);

    /// <summary>The name shown for a ControlNet file or folder (the folder's name for a diffusers weights file).</summary>
    /// <param name="path">The ControlNet file or folder.</param>
    public static string NameOf(string path)
    {
        string trimmed = System.IO.Path.TrimEndingDirectorySeparator(path);
        string name = System.IO.Path.GetFileName(trimmed);
        return name.StartsWith("diffusion_pytorch_model", StringComparison.OrdinalIgnoreCase)
            ? System.IO.Path.GetFileName(System.IO.Path.GetDirectoryName(trimmed)) ?? name
            : name;
    }

    /// <summary>The ControlNets of the library other than the chosen one.</summary>
    public IReadOnlyList<LibraryEntry> Available
        => [.. _library().Where(entry => entry.Kind == ModelKindCatalog.ControlNet && entry.Path != Path)];

    /// <summary>Tells the view that the library changed, so the ControlNets it offers are listed again.</summary>
    public void RefreshAvailable() => OnPropertyChanged(nameof(Available));

    partial void OnPathChanged(string value) => Changed?.Invoke(this, EventArgs.Empty);

    /// <summary>Whether the choice differs from <paramref name="path"/> (null or empty: none).</summary>
    /// <param name="path">The ControlNet to compare with.</param>
    public bool Differs(string? path) => !string.Equals(Path, path ?? "", StringComparison.Ordinal);

    [RelayCommand]
    private async Task ChooseFileAsync()
    {
        var files = await _platform.PickFilesAsync("Choose a ControlNet file", [new FileFilter("ControlNet files", ["*.safetensors", "*.pth"])], allowMultiple: false);
        if (files.Count > 0)
        {
            Path = files[0];
        }
    }

    [RelayCommand]
    private async Task ChooseFolderAsync()
    {
        if (await _platform.PickFolderAsync("Choose a diffusers ControlNet folder (config.json + diffusion_pytorch_model.safetensors)") is { } folder)
        {
            Path = folder;
        }
    }

    [RelayCommand]
    private void UseLibrary(LibraryEntry entry) => Path = entry.Path;

    [RelayCommand]
    private void Remove() => Path = "";
}
