using Sharplight.Models;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A choice of what loading an <c>.slm</c> package does with its stored graphs (<see cref="PackageGraphs"/>).</summary>
/// <param name="Value">The choice.</param>
/// <param name="Name">Shown in the picker.</param>
/// <param name="Description">What the choice does, for the tooltip.</param>
internal sealed record PackageGraphsChoice(PackageGraphs Value, string Name, string Description)
{
    /// <summary>The choices, the engine's default first.</summary>
    public static IReadOnlyList<PackageGraphsChoice> All { get; } =
    [
        new(PackageGraphs.Auto, "Automatic (default)",
            "The package's stored graphs, rebuilt from its weights when the load needs it (another KV cache type than the package was built with) "
            + "or when an older Sharplight built them."),
        new(PackageGraphs.Stored, "Stored",
            "Always the package's stored graphs, as they are; settings they cannot honour are logged and ignored."),
        new(PackageGraphs.Rebuild, "Rebuild",
            "Always rebuild the graphs with this Sharplight from the package's weights and metadata; the load fails when the package cannot be rebuilt."),
    ];
}
