using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Runtime;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Platform;
using Sharplight.Studio.Services.Precompile;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>
/// The *Precompile for other devices* panel: precompiles a library package for devices that are not present, as well as (optionally)
/// for this machine. Targets are known device models (with the target machine's driver version and optional components such as
/// cuBLASLt) and device profile files exported on other machines; for them the portable stage runs, and for CUDA also the per-architecture cubins (other providers' device code needs the device).
/// </summary>
internal sealed partial class PrecompileTargetsViewModel : ObservableObject
{
    /// <summary>Appended to the name of a profile target, so its result row is not mixed up with a local device of the same model.</summary>
    internal const string OfflineSuffix = " (not present)";

    private static readonly FileFilter s_profiles = new("Device profiles", ["*.json"]);

    private readonly StudioServices _services;
    private readonly Func<LibraryEntryViewModel, PrecompileTargets, Task> _precompile;
    private readonly Action _closed;

    /// <param name="entry">The package to precompile.</param>
    /// <param name="services">The app services (the precompiler lists the known models and builds their profiles).</param>
    /// <param name="precompile">Runs the precompile for the chosen targets (the library's precompile with progress on the card).</param>
    /// <param name="closed">Hides the panel.</param>
    public PrecompileTargetsViewModel(LibraryEntryViewModel entry, StudioServices services, Func<LibraryEntryViewModel, PrecompileTargets, Task> precompile, Action closed)
    {
        Entry = entry;
        _services = services;
        _precompile = precompile;
        _closed = closed;
        var known = services.Precompiler.KnownDevices();
        KnownDevices = [.. known.Select(device => new KnownDeviceChoiceViewModel(device))];
        OptionalFeatures = [.. known.SelectMany(device => device.OptionalFeatures).Distinct(StringComparer.OrdinalIgnoreCase)
            .Select(feature => new OptionalFeatureChoiceViewModel(feature))];
    }

    /// <summary>The package.</summary>
    public LibraryEntryViewModel Entry { get; }

    /// <summary>Also precompile for every execution provider and device on this machine (both stages).</summary>
    [ObservableProperty]
    public partial bool IncludeThisMachine { get; set; }

    /// <summary>The device models the providers can describe without having them.</summary>
    public IReadOnlyList<KnownDeviceChoiceViewModel> KnownDevices { get; }

    /// <summary>Whether any known models are offered (a Studio without the CUDA provider has none).</summary>
    public bool HasKnownDevices => KnownDevices.Count > 0;

    /// <summary>
    /// Driver version of the target machine in the provider's notation (CUDA: the CUDA version the driver implements, e.g. <c>13.0</c>);
    /// empty for the oldest driver the provider supports.
    /// </summary>
    [ObservableProperty]
    public partial string Driver { get; set; } = "";

    /// <summary>Optional components of the target machine (CUDA: cuBLASLt).</summary>
    public IReadOnlyList<OptionalFeatureChoiceViewModel> OptionalFeatures { get; }

    /// <summary>Profile files added as targets.</summary>
    public ObservableCollection<ProfileFileViewModel> ProfileFiles { get; } = [];

    /// <summary>Why the targets cannot be compiled, or empty.</summary>
    [ObservableProperty]
    public partial string Error { get; set; } = "";

    /// <summary>Asks for profile files and adds the valid ones; the others are named in <see cref="Error"/>.</summary>
    [RelayCommand]
    private async Task AddProfileFileAsync()
    {
        var files = await _services.Platform.PickFilesAsync("Add device profiles", [s_profiles], allowMultiple: true);
        AddProfileFiles(files);
    }

    /// <summary>Reads <paramref name="paths"/> as device profiles and adds the ones a registered provider compiles for.</summary>
    public void AddProfileFiles(IReadOnlyList<string> paths)
    {
        var errors = new List<string>();
        foreach (var path in paths)
        {
            if (ProfileFiles.Any(file => string.Equals(file.Path, path, StringComparison.Ordinal)))
            {
                continue;
            }

            DeviceProfile profile;
            try
            {
                profile = DeviceProfile.Load(path);
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException or InvalidDataException)
            {
                errors.Add($"{Path.GetFileName(path)}: {error.Message}");
                continue;
            }

            if (!_services.Precompiler.CanCompileFor(profile))
            {
                errors.Add($"{Path.GetFileName(path)}: no execution provider in this Studio generates code for {profile.Provider} {profile.CodeTarget}.");
                continue;
            }

            ProfileFiles.Add(new ProfileFileViewModel(path, profile));
        }

        Error = string.Join(" ", errors);
    }

    [RelayCommand]
    private void RemoveProfileFile(ProfileFileViewModel file) => ProfileFiles.Remove(file);

    /// <summary>
    /// The targets as chosen: the known models' profiles for the target machine and the profile files, each named with
    /// <see cref="OfflineSuffix"/>; null with <see cref="Error"/> set when nothing is chosen or a known model rejects the options.
    /// </summary>
    public PrecompileTargets? BuildTargets()
    {
        var profiles = new List<DeviceProfile>();
        var options = new KnownDeviceOptions { Driver = Driver.Trim().Length == 0 ? null : Driver.Trim() };
        foreach (var feature in _services.Settings.Current.DisabledFeatures)
        {
            options.DisabledFeatures.Add(feature);
        }

        foreach (var choice in KnownDevices.Where(choice => choice.IsSelected))
        {
            foreach (var feature in OptionalFeatures.Where(f => f.IsSelected && choice.Device.OptionalFeatures.Contains(f.Feature, StringComparer.OrdinalIgnoreCase)))
            {
                options.OptionalFeatures.Add(feature.Feature);
            }

            try
            {
                profiles.Add(Offline(_services.Precompiler.CreateKnownProfile(choice.Device, options)));
            }
            catch (ArgumentException error)
            {
                string message = error.ParamName is null ? error.Message : error.Message.Replace($" (Parameter '{error.ParamName}')", "", StringComparison.Ordinal);
                Error = $"{choice.Device.QualifiedId}: {message}";
                return null;
            }

            options.OptionalFeatures.Clear();
        }

        profiles.AddRange(ProfileFiles.Select(file => Offline(file.Profile)));
        if (profiles.Count == 0 && !IncludeThisMachine)
        {
            Error = "Choose a device model or add a profile file.";
            return null;
        }

        Error = "";
        return new PrecompileTargets(IncludeThisMachine, profiles);
    }

    /// <summary>Starts the precompile for the chosen targets and closes the panel; progress and the result show on the model's card.</summary>
    [RelayCommand]
    private async Task PrecompileAsync()
    {
        if (BuildTargets() is not { } targets)
        {
            return;
        }

        _closed();
        await _precompile(Entry, targets);
    }

    [RelayCommand]
    private void Close() => _closed();

    private static DeviceProfile Offline(DeviceProfile profile) => profile.WithoutFeatures([], profile.Name + OfflineSuffix);
}
