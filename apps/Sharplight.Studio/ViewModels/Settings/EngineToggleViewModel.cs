using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Runtime;

namespace Sharplight.Studio.ViewModels.Settings;

/// <summary>One engine feature toggle of the settings: a name and a value.</summary>
internal sealed partial class EngineToggleViewModel : ObservableObject
{
    private readonly Action _changed;
    private readonly Action<EngineToggleViewModel> _remove;
    private readonly bool _initialized;

    public EngineToggleViewModel(string name, string value, Action changed, Action<EngineToggleViewModel> remove)
    {
        _changed = changed;
        _remove = remove;
        Name = name;
        Value = value;
        _initialized = true;
    }

    /// <summary>The toggle's name, with or without the <c>SHARPLIGHT_</c> prefix.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsInvalid))]
    public partial string Name { get; set; }

    /// <summary>The value; empty hides the environment variable of that name.</summary>
    [ObservableProperty]
    public partial string Value { get; set; }

    /// <summary>The name cannot be a toggle's, so the row is not saved (a new, empty row is not flagged).</summary>
    public bool IsInvalid => !string.IsNullOrWhiteSpace(Name) && !FeatureToggles.IsValidName(Name);

    [RelayCommand]
    private void Remove() => _remove(this);

    partial void OnNameChanged(string value) => Changed();

    partial void OnValueChanged(string value) => Changed();

    private void Changed()
    {
        if (_initialized)
        {
            _changed();
        }
    }
}
