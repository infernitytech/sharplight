using System.Globalization;
using System.Text;

namespace Sharplight.Studio.Models;

/// <summary>
/// A predicted action as the Robotics page stores and exports it (<c>action.json</c> of a run): the instruction, robot state and dataset it was predicted for,
/// the actions in the robot's units, the normalized values and the raw action tokens (all <see cref="Horizon"/> × <see cref="Dimension"/>, step-major),
/// with the labels of the dimensions and the CSV rendering.
/// </summary>
internal sealed class RobotActionFile
{
    /// <summary>The instruction the action was predicted for.</summary>
    public string Instruction { get; set; } = "";

    /// <summary>The dataset whose statistics un-normalized the action.</summary>
    public string Dataset { get; set; } = "";

    /// <summary>The robot state the action was predicted from (<c>RobotObservation.State</c>); empty when the model takes none.</summary>
    public float[] State { get; set; } = [];

    /// <summary>The names of the camera images, in the order the model took them.</summary>
    public List<string> Images { get; set; } = [];

    /// <summary>The number of actions (1 for single-step policies such as OpenVLA).</summary>
    public int Horizon { get; set; }

    /// <summary>The length of one action.</summary>
    public int Dimension { get; set; }

    /// <summary>The name of every dimension (<c>x, y, z, roll, pitch, yaw, gripper</c> for 7-dimensional end-effector actions).</summary>
    public List<string> Labels { get; set; } = [];

    /// <summary>The actions in the robot's units, step-major.</summary>
    public float[] Actions { get; set; } = [];

    /// <summary>The normalized actions (in [-1, 1]), step-major.</summary>
    public float[] Normalized { get; set; } = [];

    /// <summary>The generated action tokens, step-major; empty when the model does not decode tokens.</summary>
    public int[] Tokens { get; set; } = [];

    /// <summary>The labels of <paramref name="dimension"/> action values: the end-effector names for 7 (OpenVLA's delta position, delta rotation and gripper), else <c>a1</c>, <c>a2</c>, ....</summary>
    /// <param name="dimension">The action dimension.</param>
    public static List<string> LabelsFor(int dimension)
        => dimension == 7 ? ["x", "y", "z", "roll", "pitch", "yaw", "gripper"] : [.. Enumerable.Range(1, dimension).Select(i => "a" + i.ToString(CultureInfo.InvariantCulture))];

    /// <summary>
    /// The action as CSV: one row per step with <c>step</c>, then per dimension its value (the label), its normalized value (<c>label_norm</c>) and,
    /// when there are tokens, its token (<c>label_token</c>).
    /// </summary>
    public string ToCsv()
    {
        var text = new StringBuilder("step");
        bool tokens = Tokens.Length == Horizon * Dimension && Tokens.Length > 0;
        foreach (string label in Labels)
        {
            text.Append(',').Append(Escape(label));
        }

        foreach (string label in Labels)
        {
            text.Append(',').Append(Escape(label + "_norm"));
        }

        if (tokens)
        {
            foreach (string label in Labels)
            {
                text.Append(',').Append(Escape(label + "_token"));
            }
        }

        text.Append('\n');
        for (int step = 0; step < Horizon; step++)
        {
            text.Append((step + 1).ToString(CultureInfo.InvariantCulture));
            for (int i = 0; i < Dimension; i++)
            {
                text.Append(',').Append(Number(Actions[(step * Dimension) + i]));
            }

            for (int i = 0; i < Dimension; i++)
            {
                text.Append(',').Append(Number(Normalized[(step * Dimension) + i]));
            }

            if (tokens)
            {
                for (int i = 0; i < Dimension; i++)
                {
                    text.Append(',').Append(Tokens[(step * Dimension) + i].ToString(CultureInfo.InvariantCulture));
                }
            }

            text.Append('\n');
        }

        return text.ToString();
    }

    private static string Number(float value) => value.ToString("R", CultureInfo.InvariantCulture);

    private static string Escape(string cell)
        => cell.AsSpan().IndexOfAny(",\"\n") >= 0 ? "\"" + cell.Replace("\"", "\"\"", StringComparison.Ordinal) + "\"" : cell;
}
