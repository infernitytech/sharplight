namespace Sharplight.Studio.ViewModels.Robotics;

/// <summary>One row of the action table: what it holds (the action, its normalized values or its tokens, per step) and one cell per action dimension.</summary>
/// <param name="Label">What the row holds, for example <c>Action</c> or <c>Step 2 · tokens</c>.</param>
/// <param name="Cells">The formatted values, one per dimension.</param>
/// <param name="IsAction">The row holds the action in the robot's units (shown emphasized).</param>
internal sealed record RobotActionRowViewModel(string Label, IReadOnlyList<string> Cells, bool IsAction);
