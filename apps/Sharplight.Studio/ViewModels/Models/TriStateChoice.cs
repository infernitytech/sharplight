namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A three-way choice for an optional engine switch: leave it to the engine (null), force it on or force it off.</summary>
/// <param name="Value">The choice: null for the engine's default, else the forced state.</param>
/// <param name="Name">Shown in the picker.</param>
internal sealed record TriStateChoice(bool? Value, string Name)
{
    /// <summary>The choices, the engine's default first.</summary>
    public static IReadOnlyList<TriStateChoice> All { get; } =
    [
        new(null, "Default"),
        new(true, "On"),
        new(false, "Off"),
    ];

    /// <summary>The choice for <paramref name="value"/>.</summary>
    /// <param name="value">Null, true or false.</param>
    public static TriStateChoice For(bool? value) => All.First(choice => choice.Value == value);
}
