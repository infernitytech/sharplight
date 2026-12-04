using System.Globalization;
using Sharplight.Models;

namespace Sharplight.Scoring;

/// <summary>
/// The calibration of a decision model's answers, as llama.cpp's <c>/v1/systemone</c> applies it (<c>server-decision.cpp</c> <c>format_answer</c>):
/// the score bias of a score question with n levels is added to its raw scores first, then the scores are divided by the question's temperature
/// before the softmax. The model brings both (GGUF <c>&lt;arch&gt;.decision.temperature.*</c> / <c>&lt;arch&gt;.decision.score_bias.*</c>,
/// Decision 2.0's <c>score_bias.json</c>); <see cref="None"/> leaves the scores as they are.
/// </summary>
public sealed class DecisionCalibration
{
    /// <summary>Prefix of the model properties of a temperature (float): <c>decision_temperature.&lt;name&gt;</c>.</summary>
    public const string TemperatureProperty = "decision_temperature.";

    /// <summary>Prefix of the model properties of a score bias (float[n]): <c>decision_score_bias.&lt;n&gt;</c>.</summary>
    public const string ScoreBiasProperty = "decision_score_bias.";

    /// <summary>Most levels of a score bias (llama.cpp's limit).</summary>
    public const int MaxBiasLevels = 255;

    /// <summary>No calibration: temperature 1, no score biases.</summary>
    public static DecisionCalibration None { get; } = new(new Dictionary<string, float>(), new Dictionary<int, IReadOnlyList<float>>());

    /// <summary>Creates a calibration.</summary>
    /// <param name="temperatures">
    /// Temperatures by name: the question kind ("choice", "score", "noul"), or the kind and a bucket of its option count ("choice.2", "choice.3_5",
    /// "choice.6_10", "choice.11"); "image" for requests with media.
    /// </param>
    /// <param name="scoreBiases">The offsets of the levels of a score question, by its level count (each list has that many entries).</param>
    /// <exception cref="ArgumentException">A temperature is not positive, or a bias has the wrong length or is out of range.</exception>
    public DecisionCalibration(IReadOnlyDictionary<string, float> temperatures, IReadOnlyDictionary<int, IReadOnlyList<float>> scoreBiases)
    {
        ArgumentNullException.ThrowIfNull(temperatures);
        ArgumentNullException.ThrowIfNull(scoreBiases);
        foreach (var (name, t) in temperatures)
        {
            if (!(t > 0) || float.IsPositiveInfinity(t))
            {
                throw new ArgumentException($"Invalid decision temperature {name} = {t}.", nameof(temperatures));
            }
        }

        foreach (var (n, bias) in scoreBiases)
        {
            if (n < 2 || n > MaxBiasLevels || bias is null || bias.Count != n || bias.Any(b => !float.IsFinite(b)))
            {
                throw new ArgumentException($"Invalid decision score bias for {n} levels.", nameof(scoreBiases));
            }
        }

        Temperatures = new Dictionary<string, float>(temperatures, StringComparer.Ordinal);
        ScoreBiases = scoreBiases.ToDictionary(kv => kv.Key, kv => (IReadOnlyList<float>)[.. kv.Value]);
    }

    /// <summary>Temperatures by name (see the constructor).</summary>
    public IReadOnlyDictionary<string, float> Temperatures { get; }

    /// <summary>Score biases by level count.</summary>
    public IReadOnlyDictionary<int, IReadOnlyList<float>> ScoreBiases { get; }

    /// <summary>Whether the calibration changes nothing.</summary>
    public bool IsNone => Temperatures.Count == 0 && ScoreBiases.Count == 0;

    /// <summary>
    /// The temperature of a question: "&lt;kind&gt;.&lt;bucket&gt;" (buckets by option count: 2, 3_5, 6_10, 11), else "&lt;kind&gt;", else 1;
    /// with media the "image" temperature when the model has one.
    /// </summary>
    /// <param name="kind">The question kind.</param>
    /// <param name="optionCount">Its option count.</param>
    /// <param name="hasMedia">Whether the request has images or audio.</param>
    /// <returns>The temperature.</returns>
    public float Temperature(QuestionKind kind, int optionCount, bool hasMedia = false)
    {
        if (hasMedia && Temperatures.TryGetValue("image", out var image))
        {
            return image;
        }

        string name = DecisionPrompts.KindName(kind);
        string bucket = optionCount <= 2 ? "2" : optionCount <= 5 ? "3_5" : optionCount <= 10 ? "6_10" : "11";
        return Temperatures.TryGetValue($"{name}.{bucket}", out var t) || Temperatures.TryGetValue(name, out t) ? t : 1f;
    }

    /// <summary>The offsets of a score question with <paramref name="levels"/> levels, or <see langword="null"/> when the model has none.</summary>
    /// <param name="levels">The level count.</param>
    /// <returns>The offsets.</returns>
    public IReadOnlyList<float>? ScoreBias(int levels) => ScoreBiases.GetValueOrDefault(levels);

    /// <summary>The calibration a model definition carries in its properties (<see cref="TemperatureProperty"/>, <see cref="ScoreBiasProperty"/>).</summary>
    /// <param name="properties">The model properties.</param>
    /// <returns>The calibration (<see cref="None"/> when there is none).</returns>
    /// <exception cref="ArgumentException">A property is invalid.</exception>
    public static DecisionCalibration FromProperties(IReadOnlyDictionary<string, object> properties)
    {
        ArgumentNullException.ThrowIfNull(properties);
        var temperatures = new Dictionary<string, float>(StringComparer.Ordinal);
        var biases = new Dictionary<int, IReadOnlyList<float>>();
        foreach (var (key, value) in properties)
        {
            if (key.StartsWith(TemperatureProperty, StringComparison.Ordinal))
            {
                temperatures[key[TemperatureProperty.Length..]] = ValueConverter.Convert<float>(value, "Properties", key);
            }
            else if (key.StartsWith(ScoreBiasProperty, StringComparison.Ordinal))
            {
                if (!int.TryParse(key.AsSpan(ScoreBiasProperty.Length), NumberStyles.None, CultureInfo.InvariantCulture, out int n))
                {
                    throw new ArgumentException($"Invalid decision score bias property '{key}'.", nameof(properties));
                }

                biases[n] = ValueConverter.Convert<float[]>(value, "Properties", key);
            }
        }

        return temperatures.Count == 0 && biases.Count == 0 ? None : new DecisionCalibration(temperatures, biases);
    }

    /// <summary>
    /// Copies the canonical calibration metadata (<see cref="CanonicalKeys.SpanHeadTemperaturePrefix"/>,
    /// <see cref="CanonicalKeys.SpanHeadScoreBiasPrefix"/>) of a model source to its properties.
    /// </summary>
    /// <param name="metadata">The canonical metadata.</param>
    /// <param name="properties">The model properties to add to.</param>
    internal static void CopyToProperties(IReadOnlyDictionary<string, object> metadata, IDictionary<string, object> properties)
    {
        foreach (var (key, value) in metadata)
        {
            if (key.StartsWith(CanonicalKeys.SpanHeadTemperaturePrefix, StringComparison.Ordinal))
            {
                properties[TemperatureProperty + key[CanonicalKeys.SpanHeadTemperaturePrefix.Length..]] = ValueConverter.Convert<float>(value, "Metadata", key);
            }
            else if (key.StartsWith(CanonicalKeys.SpanHeadScoreBiasPrefix, StringComparison.Ordinal))
            {
                properties[ScoreBiasProperty + key[CanonicalKeys.SpanHeadScoreBiasPrefix.Length..]] = ValueConverter.Convert<float[]>(value, "Metadata", key);
            }
        }
    }
}
