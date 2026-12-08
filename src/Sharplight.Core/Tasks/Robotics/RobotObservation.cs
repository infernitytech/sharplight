using Sharplight.Vision;

namespace Sharplight.Robotics;

/// <summary>What a robot policy sees: camera images, the language instruction of the task and, for models that use it, the robot's proprioceptive state.</summary>
public sealed class RobotObservation
{
    /// <summary>The camera images, in the order the model expects (<see cref="IRobotActionPredictor.Cameras"/>; OpenVLA: the one third-person view). Borrowed for the call.</summary>
    public required IReadOnlyList<RgbImage> Images { get; init; }

    /// <summary>The task in natural language (OpenVLA: "pick up the remote"; it goes into the model's prompt as given, OpenVLA's evaluations lower-case it).</summary>
    public required string Instruction { get; init; }

    /// <summary>The robot's state (joint positions, gripper), for models that take it (<see cref="IRobotActionPredictor.StateDimension"/> values); empty when unused. Borrowed for the call.</summary>
    public ReadOnlyMemory<float> State { get; init; }
}
