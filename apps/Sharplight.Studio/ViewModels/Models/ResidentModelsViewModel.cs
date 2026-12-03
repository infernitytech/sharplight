using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>The resident-models panel: every model kept on a device, its state and memory, and each device's budget.</summary>
internal sealed partial class ResidentModelsViewModel : ObservableObject
{
    private readonly StudioServices _services;
    private readonly INavigator _navigator;
    private readonly object _refreshLock = new();
    private bool _refreshing;
    private bool _refreshAgain;

    public ResidentModelsViewModel(StudioServices services, INavigator navigator)
    {
        _services = services;
        _navigator = navigator;
        services.Runtime.ModelsChanged += (_, _) => services.Dispatcher.Post(Refresh);
        Refresh();
    }

    /// <summary>The models.</summary>
    public ObservableCollection<LoadedModelViewModel> Models { get; } = [];

    /// <summary>Device memory.</summary>
    [ObservableProperty]
    public partial IReadOnlyList<DeviceBudgetViewModel> Devices { get; set; } = [];

    /// <summary>Status or error.</summary>
    [ObservableProperty]
    public partial string Status { get; set; } = "";

    /// <summary>True when no model is resident.</summary>
    public bool IsEmpty => Models.Count == 0;

    /// <summary>Policy summary, e.g. <c>Idle models unload after 15 min · on-demand loading on</c>.</summary>
    public string PolicyText
    {
        get
        {
            var residency = _services.Settings.Current.Residency;
            var parts = new List<string> { ReserveText(residency) };
            parts.Add(residency.IdleUnloadMinutes > 0 ? $"idle models unload after {residency.IdleUnloadMinutes} min" : "no idle unloading");
            if (residency.MaxLoadedModels > 0)
            {
                parts.Add($"at most {residency.MaxLoadedModels} resident");
            }

            parts.Add(residency.LoadOnDemand ? "library models load on demand" : "on-demand loading off");
            return string.Join(" · ", parts);
        }
    }

    /// <summary>
    /// <c>1024 MiB kept free per device</c> for a configured reserve; automatic shows the opened devices' own figures
    /// (<c>512 MiB kept free per device (automatic)</c>, or one per device when they differ).
    /// </summary>
    private string ReserveText(ResidencySettings residency)
    {
        if (residency.ReserveMiB is { } mib)
        {
            return $"{mib} MiB kept free per device";
        }

        var figures = Devices.Select(device => device.ReserveBytes).Distinct().ToList();
        return figures.Count switch
        {
            0 => "each device keeps its own reserve free (automatic)",
            1 => $"{ByteFormat.Format(figures[0])} kept free per device (automatic)",
            _ => $"kept free (automatic): {string.Join(", ", Devices.Select(device => $"{device.Name} {ByteFormat.Format(device.ReserveBytes)}"))}",
        };
    }

    /// <summary>Re-reads models and devices.</summary>
    public void Refresh()
    {
        // Serialized: the runtime raises ModelsChanged from engine threads (after a load, unload or lease), and a dispatcher that runs inline
        // off the UI thread would otherwise edit the collection while another refresh enumerates it. A refresh requested from inside a
        // refresh (a collection or property handler reaching the runtime) runs after the current one.
        lock (_refreshLock)
        {
            if (_refreshing)
            {
                _refreshAgain = true;
                return;
            }

            _refreshing = true;
            try
            {
                do
                {
                    _refreshAgain = false;
                    RefreshCore();
                }
                while (_refreshAgain);
            }
            finally
            {
                _refreshing = false;
            }
        }
    }

    private void RefreshCore()
    {
        var current = _services.Runtime.LoadedModels;
        if (Models.Select(item => item.Model).SequenceEqual(current))
        {
            foreach (var item in Models)
            {
                item.Refresh();
            }
        }
        else
        {
            Models.Clear();
            foreach (var model in current)
            {
                Models.Add(new LoadedModelViewModel(model));
            }

            OnPropertyChanged(nameof(IsEmpty));
        }

        var residency = _services.Settings.Current.Residency;
        Devices = [.. _services.Runtime.GetDeviceUsage().Select(usage =>
            new DeviceBudgetViewModel(usage, [.. current.Where(model => model.Device.Id == usage.Id)], residency.ReserveFor(usage.PlacementReserveBytes)))];
        OnPropertyChanged(nameof(PolicyText));
    }

    [RelayCommand]
    private async Task UnloadAsync(LoadedModelViewModel model)
    {
        model.IsUnloading = true;
        Status = $"Unloading {model.Id}…";
        try
        {
            await _services.Runtime.UnloadAsync(model.Id);
            Status = $"Unloaded {model.Id}.";
        }
        catch (Exception error) when (error is InvalidOperationException or TimeoutException)
        {
            Status = error.Message;
            model.IsUnloading = false;
        }
    }

    /// <summary>Opens the page of the model's kind (the chat, transcribe or speak page) with the model chosen.</summary>
    [RelayCommand]
    private void OpenPage(LoadedModelViewModel model)
    {
        if (!_navigator.OpenKind(model.Model.Kind, model.Model))
        {
            _navigator.OpenChat(model.Model);
        }
    }

    [RelayCommand]
    private void OpenLibrary() => _navigator.OpenLibrary();
}
