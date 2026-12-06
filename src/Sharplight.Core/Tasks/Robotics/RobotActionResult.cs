namespace Sharplight.Robotics;

/// <summary>The output of <see cref="IRobotActionPredictor.PredictAsync"/>: <see cref="Horizon"/> actions of <see cref="Dimension"/> values each.</summary>
public sealed class RobotActionResult
{
    /// <summary>The dataset whose statistics un-normalized the actions.</summary>
    public required string Dataset { get; init; }

    /// <summary>The number of actions (rows of <see cref="Actions"/>).</summary>
    public required int Horizon { get; init; }

    /// <summary>The values per action.</summary>
    public required int Dimension { get; init; }

    /// <summary>The actions in the robot's units, row-major [<see cref="Horizon"/>, <see cref="Dimension"/>] (OpenVLA: x, y, z, roll, pitch, yaw deltas and the gripper). Owned by the result.</summary>
    public required float[] Actions { get; init; }

    /// <summary>The actions before un-normalization, in the model's [-1, 1] range, laid out as <see cref="Actions"/>. Owned by the result.</summary>
    public required float[] NormalizedActions { get; init; }

    /// <summary>
    /// The generated tokens of models that emit actions as tokens (OpenVLA: one per action value; pi0-FAST: the language model's tokens, <c>Action: </c>,
    /// the FAST tokens and the end marker); empty for the others. Owned by the result.
    /// </summary>
    public int[] Tokens { get; init; } = [];

    /// <summary>The action at <paramref name="step"/> (a view of <see cref="Actions"/>).</summary>
    /// <param name="step">The step, 0 to <see cref="Horizon"/> - 1.</param>
    public ReadOnlySpan<float> Action(int step)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(step);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(step, Horizon);
        return Actions.AsSpan(step * Dimension, Dimension);
    }
}
