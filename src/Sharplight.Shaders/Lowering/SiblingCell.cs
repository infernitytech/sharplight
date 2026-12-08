namespace Sharplight.Shaders.Lowering;

/// <summary>
/// A buffer of its own holding one value at a time: the output of a launch that shares a dependency level with others
/// (<see cref="LoweringOptions.SiblingCellBytes"/>, #2460).
/// </summary>
internal sealed class SiblingCell
{
    /// <summary>The cell's buffer (<see cref="BufferKind.Activations"/>, sized for the largest value it held).</summary>
    public required BufferDecl Buffer { get; init; }

    /// <summary>True while a value lives in the cell.</summary>
    public bool Live { get; set; }

    /// <summary>The dependency level at which the cell's last value died.</summary>
    public int FreedLevel { get; set; }
}
