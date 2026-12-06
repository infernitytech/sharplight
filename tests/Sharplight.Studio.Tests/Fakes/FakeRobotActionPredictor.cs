using Sharplight.Robotics;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// An OpenVLA-shaped action predictor (7-dimensional actions, one step, OpenVLA's dataset names): the action of dataset <c>d</c> (its index) is
/// <c>normalized · (d + 1)</c> with <c>normalized[i] = (i - 3) / 4</c> and token <c>31999 - i</c>, so tests can check every cell. Records what it was asked;
/// <see cref="StateDimension"/> makes it a state-taking policy (pi0 / OpenVLA-OFT-shaped).
/// </summary>
internal sealed class FakeRobotActionPredictor : IRobotActionPredictor
{
    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.RobotAction, "fake-openvla", "openvla");

    public IReadOnlyList<string> Datasets { get; init; } = ["fractal20220817_data", "bridge_orig", "taco_play"];

    public IReadOnlyList<string> Cameras { get; init; } = ["third-person"];

    public int StateDimension { get; init; }

    public int Horizon { get; init; } = 1;

    /// <summary>When set, the prediction throws it.</summary>
    public Exception? Failure { get; set; }

    /// <summary>The observations of every request.</summary>
    public List<RobotObservation> Observations { get; } = [];

    /// <summary>The options of every request.</summary>
    public List<RobotActionOptions?> Requests { get; } = [];

    public int GetActionDimension(string? dataset = null) => 7;

    public async Task<RobotActionResult> PredictAsync(RobotObservation observation, RobotActionOptions? options = null, CancellationToken cancellationToken = default)
    {
        await Task.Yield();
        Observations.Add(observation);
        Requests.Add(options);
        if (Failure is { } failure)
        {
            throw failure;
        }

        if (observation.Images.Count != Cameras.Count)
        {
            throw new ArgumentException($"This model takes exactly {Cameras.Count} camera images ({observation.Images.Count} given).", nameof(observation));
        }

        if (observation.State.Length != StateDimension)
        {
            throw new ArgumentException($"This model takes a state of {StateDimension} values ({observation.State.Length} given).", nameof(observation));
        }

        string dataset = options?.Dataset ?? Datasets[0];
        int index = Datasets.ToList().IndexOf(dataset);
        if (index < 0)
        {
            throw new ArgumentException($"Unknown dataset {dataset}.", nameof(options));
        }

        int count = Horizon * 7;
        float[] normalized = [.. Enumerable.Range(0, count).Select(i => ((i % 7) - 3) / 4f)];
        return new RobotActionResult
        {
            Dataset = dataset,
            Horizon = Horizon,
            Dimension = 7,
            NormalizedActions = normalized,
            Actions = [.. normalized.Select(value => value * (index + 1))],
            Tokens = [.. Enumerable.Range(0, count).Select(i => 31999 - i)],
        };
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
