using Sharplight.Runtime;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A device profile read from a JSON file (exported with <c>sharplight-convert profile</c> on another machine), as a precompile target.</summary>
/// <param name="Path">The file.</param>
/// <param name="Profile">The profile it holds.</param>
internal sealed record ProfileFileViewModel(string Path, DeviceProfile Profile)
{
    /// <summary><c>vulkan · AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)</c>.</summary>
    public string Title => $"{Profile.Provider} · {Profile.Name}";

    /// <summary>The file name and code target.</summary>
    public string Detail => $"{System.IO.Path.GetFileName(Path)} · {Profile.CodeTarget}";
}
