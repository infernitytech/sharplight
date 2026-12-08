namespace Sharplight.Robotics;

/// <summary>Settings of one <see cref="IRobotActionPredictor.PredictAsync"/> request.</summary>
public sealed class RobotActionOptions
{
    /// <summary>
    /// The dataset (robot embodiment) whose action statistics un-normalize the prediction, one of <see cref="IRobotActionPredictor.Datasets"/>
    /// (OpenVLA: <c>bridge_orig</c>, <c>fractal20220817_data</c>, ...); <see langword="null"/> when the model has exactly one (or, for a pi0 base
    /// model without statistics, none).
    /// </summary>
    public string? Dataset { get; init; }

    /// <summary>
    /// Seeds the Gaussian noise that flow-matching policies (pi0) start their action chunk from, so that a request reproduces; <see langword="null"/>
    /// draws fresh noise. Ignored by token policies (OpenVLA decodes greedily) and when <see cref="InitialNoise"/> is given.
    /// </summary>
    public long? Seed { get; init; }

    /// <summary>
    /// The initial noise of flow-matching policies (pi0), row-major [<see cref="IRobotActionPredictor.Horizon"/>, the model's padded action width
    /// (32 for pi0)], instead of drawing it (to reproduce another implementation's sample, which starts from the same noise); empty to draw it.
    /// Borrowed for the call.
    /// </summary>
    public ReadOnlyMemory<float> InitialNoise { get; init; }
}
