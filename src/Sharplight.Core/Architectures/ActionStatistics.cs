using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The per-dataset action range of a robot policy: the values that map the normalized [-1, 1] actions back to the robot's units (OpenVLA: the 1st and
/// 99th percentiles of the dataset's actions) and the mask of the dimensions that are un-normalized (the others, such as the gripper, keep their value).
/// </summary>
/// <param name="Low">The value of -1 per dimension.</param>
/// <param name="High">The value of +1 per dimension.</param>
/// <param name="Mask">Whether each dimension is un-normalized.</param>
internal sealed record ActionStatistics(double[] Low, double[] High, bool[] Mask)
{
    /// <summary>Reads the JSON form <c>{low, high, mask}</c> (mask optional, default all set).</summary>
    /// <param name="json">The object.</param>
    /// <exception cref="InvalidDataException">The arrays are missing or of different lengths.</exception>
    public static ActionStatistics Read(JsonElement json)
    {
        double[] low = [.. json.ArrayOrEmpty("low").Select(v => v.GetDouble())];
        double[] high = [.. json.ArrayOrEmpty("high").Select(v => v.GetDouble())];
        bool[] mask = json.Property("mask") is { ValueKind: JsonValueKind.Array } m ? [.. m.EnumerateArray().Select(v => v.GetBoolean())] : [.. low.Select(_ => true)];
        if (low.Length == 0 || high.Length != low.Length || mask.Length != low.Length)
        {
            throw new InvalidDataException($"Action statistics need low, high and mask arrays of the same length ({low.Length}, {high.Length}, {mask.Length}).");
        }

        return new ActionStatistics(low, high, mask);
    }
}
