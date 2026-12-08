using System.Text.Json;

namespace Sharplight.Architectures;

/// <summary>
/// LeRobot's normalization of one feature (<c>NormalizerProcessorStep._apply_transform</c>) in float32: <c>MEAN_STD</c> maps x to
/// <c>(x − mean) / (std + eps)</c> and back with <c>y · std + mean</c>; <c>MIN_MAX</c>, <c>QUANTILES</c> (q01 / q99) and <c>QUANTILE10</c> (q10 / q90) map
/// [low, high] to [−1, 1] (<c>2 (x − low) / d − 1</c>, back <c>(y + 1) / 2 · d + low</c>, d = high − low or eps where that is 0); <c>IDENTITY</c> keeps the values.
/// </summary>
/// <param name="Mode">The normalization mode.</param>
/// <param name="Center">The mean (MEAN_STD) or the low bound.</param>
/// <param name="Spread">The standard deviation (MEAN_STD) or the high bound.</param>
/// <param name="Eps">LeRobot's epsilon.</param>
internal sealed record Pi0Normalizer(string Mode, float[] Center, float[] Spread, float Eps)
{
    /// <summary>The normalizer that keeps the values.</summary>
    public static Pi0Normalizer Identity { get; } = new("IDENTITY", [], [], 0f);

    /// <summary>Reads a feature's statistics (<c>{mode, eps, mean, std, min, max, q01, q99, q10, q90}</c>); null or a missing feature is the identity.</summary>
    /// <param name="feature">The feature's JSON object, or <see langword="null"/>.</param>
    public static Pi0Normalizer Read(JsonElement? feature)
    {
        if (feature is not { ValueKind: JsonValueKind.Object } f)
        {
            return Identity;
        }

        string mode = f.TryGetProperty("mode", out var m) ? m.GetString() ?? "IDENTITY" : "IDENTITY";
        float eps = f.TryGetProperty("eps", out var e) ? e.GetSingle() : 1e-8f;
        (string low, string high) = mode switch
        {
            "IDENTITY" => ("", ""),
            "MEAN_STD" => ("mean", "std"),
            "MIN_MAX" => ("min", "max"),
            "QUANTILES" => ("q01", "q99"),
            "QUANTILE10" => ("q10", "q90"),
            _ => throw new NotSupportedException($"pi0: normalization mode '{mode}' is not supported."),
        };
        return mode == "IDENTITY" ? Identity : new Pi0Normalizer(mode, Floats(f, low), Floats(f, high), eps);
    }

    /// <summary>Normalizes <paramref name="values"/> in place (features beyond the statistics stay as they are).</summary>
    /// <param name="values">The feature's values.</param>
    public void Normalize(Span<float> values)
    {
        int n = Math.Min(values.Length, Center.Length);
        for (int i = 0; i < n; i++)
        {
            values[i] = Mode == "MEAN_STD" ? (values[i] - Center[i]) / (Spread[i] + Eps) : (2 * (values[i] - Center[i]) / Range(i)) - 1;
        }
    }

    /// <summary>Un-normalizes <paramref name="values"/> in place.</summary>
    /// <param name="values">The feature's normalized values.</param>
    public void Denormalize(Span<float> values)
    {
        int n = Math.Min(values.Length, Center.Length);
        for (int i = 0; i < n; i++)
        {
            values[i] = Mode == "MEAN_STD" ? (values[i] * Spread[i]) + Center[i] : ((values[i] + 1) / 2 * Range(i)) + Center[i];
        }
    }

    private float Range(int i) => Spread[i] - Center[i] is var d && d != 0 ? d : Eps;

    /// <summary>
    /// The dataset a request normalizes with and its state and action normalizers: the named one, or without a name the only one (the identity
    /// for a model that carries no statistics).
    /// </summary>
    /// <param name="statistics">The normalizers by dataset name.</param>
    /// <param name="dataset">The requested dataset, or <see langword="null"/> for the model's only one.</param>
    /// <exception cref="ArgumentException">The dataset is unknown, or none is named and the model carries several.</exception>
    public static (string Dataset, (Pi0Normalizer State, Pi0Normalizer Action) Normalizers) Select(
        Dictionary<string, (Pi0Normalizer State, Pi0Normalizer Action)> statistics, string? dataset)
    {
        if (dataset is null)
        {
            return statistics.Count switch
            {
                0 => ("", (Pi0Normalizer.Identity, Pi0Normalizer.Identity)),
                1 => (statistics.Keys.First(), statistics.Values.First()),
                _ => throw new ArgumentException($"This model carries the statistics of {statistics.Count} datasets; name one in RobotActionOptions.Dataset ({string.Join(", ", statistics.Keys)}).", nameof(dataset)),
            };
        }

        return statistics.TryGetValue(dataset, out var normalizers) ? (dataset, normalizers)
            : throw new ArgumentException($"Unknown dataset '{dataset}' (known: {string.Join(", ", statistics.Keys)}).", nameof(dataset));
    }

    private static float[] Floats(JsonElement f, string key)
        => f.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array ? [.. v.EnumerateArray().Select(x => x.GetSingle())]
            : throw new InvalidDataException($"pi0: the statistics lack '{key}'.");
}
