using System.Globalization;
using Sharplight.Models;

namespace Sharplight.Import.Gguf;

/// <summary>
/// The answer calibration of llama.cpp decision models (<c>clef</c>, <c>vllm-decision2</c>; read by <c>server-decision.cpp</c>):
/// <c>&lt;arch&gt;.decision.temperature.&lt;name&gt;</c> → <see cref="CanonicalKeys.SpanHeadTemperaturePrefix"/>&lt;name&gt; and
/// <c>&lt;arch&gt;.decision.score_bias.&lt;n&gt;.&lt;level&gt;</c> → <see cref="CanonicalKeys.SpanHeadScoreBiasPrefix"/>&lt;n&gt; (float[n], levels
/// without a key 0), checked as llama.cpp does (temperatures &gt; 0, 2 ≤ n ≤ 255, level &lt; n).
/// </summary>
internal static class DecisionGgufCalibration
{
    /// <summary>Adds the calibration keys of <paramref name="g"/> to <paramref name="md"/>.</summary>
    /// <exception cref="InvalidDataException">A temperature or score bias key is invalid.</exception>
    public static void Add(Dictionary<string, object> md, GgufMetadataView g)
    {
        string temperature = g.GgufArchitecture + ".decision.temperature.";
        string scoreBias = g.GgufArchitecture + ".decision.score_bias.";
        var biases = new SortedDictionary<int, float[]>();
        foreach (var (key, value) in g.All)
        {
            if (key.StartsWith(temperature, StringComparison.Ordinal))
            {
                float t = Convert.ToSingle(value, CultureInfo.InvariantCulture);
                if (!(t > 0) || float.IsPositiveInfinity(t))
                {
                    throw new InvalidDataException($"Invalid decision temperature: {key} = {t}.");
                }

                md[CanonicalKeys.SpanHeadTemperaturePrefix + key[temperature.Length..]] = t;
            }
            else if (key.StartsWith(scoreBias, StringComparison.Ordinal))
            {
                var parts = key[scoreBias.Length..].Split('.');
                if (parts.Length != 2
                    || !int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out int n)
                    || !int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out int level)
                    || n < 2 || n > 255 || level >= n)
                {
                    throw new InvalidDataException($"Invalid decision score bias: {key}.");
                }

                if (!biases.TryGetValue(n, out var offsets))
                {
                    biases[n] = offsets = new float[n];
                }

                offsets[level] = Convert.ToSingle(value, CultureInfo.InvariantCulture);
            }
        }

        foreach (var (n, offsets) in biases)
        {
            md[CanonicalKeys.SpanHeadScoreBiasPrefix + n.ToString(CultureInfo.InvariantCulture)] = offsets;
        }
    }
}
