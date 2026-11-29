using CommunityToolkit.Mvvm.ComponentModel;
using Sharplight.Runtime;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>
/// An optional component of the target machine (<see cref="KnownDeviceOptions.OptionalFeatures"/>), such as cuBLASLt for CUDA: its
/// feature is in the profiles of the known models that can have it only when it is ticked.
/// </summary>
internal sealed partial class OptionalFeatureChoiceViewModel(string feature) : ObservableObject
{
    /// <summary>The feature name (<see cref="DeviceFeatures"/>).</summary>
    public string Feature { get; } = feature;

    /// <summary>What the user ticks.</summary>
    public string Title => Feature switch
    {
        DeviceFeatures.LibraryGemm => "cuBLASLt is installed (library GEMM)",
        _ => $"{Feature} is available",
    };

    /// <summary>The target machine has it.</summary>
    [ObservableProperty]
    public partial bool IsSelected { get; set; }
}
