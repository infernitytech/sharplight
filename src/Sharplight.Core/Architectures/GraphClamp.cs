using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>Graph helpers for optional clamping.</summary>
internal static class GraphClamp
{
    /// <summary>Clamps <paramref name="x"/> to the optional bounds <paramref name="lo"/> and <paramref name="hi"/>; the last node op takes <paramref name="name"/>.</summary>
    internal static Value Clamp(GraphBuilder b, Value x, Value? lo, Value? hi, string? name)
    {
        if (lo is not null)
        {
            x = b.Binary("Max", x, lo, hi is null ? name : null);
        }

        if (hi is not null)
        {
            x = b.Binary("Min", x, hi, name);
        }

        return x;
    }
}
