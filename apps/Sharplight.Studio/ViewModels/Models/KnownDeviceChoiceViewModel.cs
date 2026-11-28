using CommunityToolkit.Mvvm.ComponentModel;
using Sharplight.Runtime;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A device model that is not present, offered as a precompile target (<see cref="KnownDevice"/>).</summary>
internal sealed partial class KnownDeviceChoiceViewModel(KnownDevice device) : ObservableObject
{
    /// <summary>The model.</summary>
    public KnownDevice Device { get; } = device;

    /// <summary><c>cuda · NVIDIA GeForce RTX 4090</c>.</summary>
    public string Title => $"{Device.Provider} · {Device.Name}";

    /// <summary>Architecture, compute units, memory and the qualified id.</summary>
    public string Detail => $"{Device.Description} · {Device.QualifiedId}";

    /// <summary>Precompile for this model.</summary>
    [ObservableProperty]
    public partial bool IsSelected { get; set; }
}
