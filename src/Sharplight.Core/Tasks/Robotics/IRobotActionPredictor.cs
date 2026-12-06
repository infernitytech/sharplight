using Sharplight.Tasks;

namespace Sharplight.Robotics;

/// <summary>
/// Vision-language-action policies (kind <see cref="Models.ModelKinds.RobotAction"/>: OpenVLA): an observation of the robot (camera images, a language
/// instruction and, for models that take it, the robot's state) in, the next action or chunk of actions out, in the robot's own units (un-normalized with
/// the statistics of the dataset named in <see cref="RobotActionOptions.Dataset"/>). Follows the task-client pattern of every model kind
/// (<see cref="ITaskClient"/>); requests run one at a time off the caller's thread.
/// </summary>
public interface IRobotActionPredictor : ITaskClient
{
    /// <summary>The datasets whose action statistics the model carries (the valid <see cref="RobotActionOptions.Dataset"/> values), in the model's order.</summary>
    public IReadOnlyList<string> Datasets { get; }

    /// <summary>The number of camera images an observation must have.</summary>
    public int ImageCount { get; }

    /// <summary>The number of actions one prediction returns (1 for single-step policies such as OpenVLA, the chunk length for action-chunking policies).</summary>
    public int Horizon { get; }

    /// <summary>The dimension of one action for a dataset (for OpenVLA the length of that dataset's statistics: 7 for end-effector deltas plus gripper).</summary>
    /// <param name="dataset">The dataset, or <see langword="null"/> when the model has exactly one.</param>
    /// <exception cref="ArgumentException">The dataset is unknown, or <see langword="null"/> while the model has several.</exception>
    public int GetActionDimension(string? dataset = null);

    /// <summary>Predicts the next action(s) for an observation.</summary>
    /// <param name="observation">The camera images, the instruction and the state.</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults (the model's only dataset).</param>
    /// <param name="cancellationToken">Stops the prediction between model passes.</param>
    /// <returns>The actions, un-normalized for the dataset.</returns>
    /// <exception cref="ArgumentException">The observation has the wrong number of images or no instruction, or the dataset is unknown or missing.</exception>
    public Task<RobotActionResult> PredictAsync(RobotObservation observation, RobotActionOptions? options = null, CancellationToken cancellationToken = default);
}
