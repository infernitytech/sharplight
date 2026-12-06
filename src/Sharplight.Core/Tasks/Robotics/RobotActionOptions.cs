namespace Sharplight.Robotics;

/// <summary>Settings of one <see cref="IRobotActionPredictor.PredictAsync"/> request.</summary>
public sealed class RobotActionOptions
{
    /// <summary>
    /// The dataset (robot embodiment) whose action statistics un-normalize the prediction, one of <see cref="IRobotActionPredictor.Datasets"/>
    /// (OpenVLA: <c>bridge_orig</c>, <c>fractal20220817_data</c>, ...); <see langword="null"/> when the model has exactly one.
    /// </summary>
    public string? Dataset { get; init; }
}
