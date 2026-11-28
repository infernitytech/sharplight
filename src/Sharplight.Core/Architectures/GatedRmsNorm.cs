using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>
/// RMS norm with a low-rank sigmoid gate (GigaChat4's <c>GatedNorm</c>): n = RMSNorm(x) · w, y = n · s · sigmoid(W_down · silu(W_up · n)).
/// The gate weights sit next to the norm weight <c>{base}.weight</c> as <c>{base}.gate_up.weight</c> [r, D] and <c>{base}.gate_down.weight</c>
/// [D, r]; s is the model's <c>norm.gate_scale</c>. A norm without them is the plain RMS norm.
/// </summary>
internal static class GatedRmsNorm
{
    private const string WeightSuffix = ".weight";

    /// <summary>Normalizes the last axis of <paramref name="x"/> [T, D] with the norm weight <paramref name="weightName"/> and its gate when it has one.</summary>
    public static Value Apply(GraphBuilder b, Value x, string weightName, float eps, float gateScale, string? name = null)
    {
        string baseName = weightName.EndsWith(WeightSuffix, StringComparison.Ordinal) ? weightName[..^WeightSuffix.Length] : weightName;
        string up = baseName + ".gate_up.weight";
        if (!b.HasWeight(up))
        {
            return b.RmsNorm(x, b.Weight(weightName), eps, name);
        }

        var normed = b.RmsNorm(x, b.Weight(weightName), eps);
        var gate = b.Sigmoid(b.Linear(b.Silu(b.Linear(normed, up)), baseName + ".gate_down.weight"));
        return b.Mul(gateScale == 1f ? normed : b.Scale(normed, gateScale), gate, name);
    }
}
