using Sharplight.Models;

namespace Sharplight.Llm;

/// <summary>
/// The reasoning efforts of a model that steers some layers by effort (Raon-1: a per-layer vector times the effort's factor added to the
/// feed-forward output), with the factor of each. A request names its effort (<see cref="Serving.GenerationRequest.ReasoningEffort"/>); the
/// rows of its sequence carry the factor as <see cref="InputRole.SteeringScale"/>.
/// </summary>
public sealed class ReasoningEffortSteering
{
    /// <summary>The effort of a request with thinking off.</summary>
    public const string None = "none";

    private readonly Dictionary<string, float> _scales;

    /// <param name="names">The efforts (<see cref="None"/> among them).</param>
    /// <param name="scales">The factor of every effort, same order.</param>
    /// <param name="defaultEffort">The effort of requests that name none.</param>
    /// <exception cref="ArgumentException">The lists differ in length, or the default is not one of the efforts.</exception>
    public ReasoningEffortSteering(IReadOnlyList<string> names, IReadOnlyList<float> scales, string defaultEffort)
    {
        if (names.Count != scales.Count)
        {
            throw new ArgumentException($"{names.Count} reasoning efforts but {scales.Count} factors.", nameof(scales));
        }

        _scales = new Dictionary<string, float>(StringComparer.Ordinal);
        for (int i = 0; i < names.Count; i++)
        {
            _scales[names[i]] = scales[i];
        }

        if (!_scales.TryGetValue(defaultEffort, out float scale))
        {
            throw new ArgumentException($"The default reasoning effort '{defaultEffort}' is not one of {string.Join(", ", names)}.", nameof(defaultEffort));
        }

        Names = [.. names];
        Default = defaultEffort;
        DefaultScale = scale;
    }

    /// <summary>The efforts, in the model's order.</summary>
    public IReadOnlyList<string> Names { get; }

    /// <summary>The effort of requests that name none.</summary>
    public string Default { get; }

    /// <summary>The factor of <see cref="Default"/>.</summary>
    public float DefaultScale { get; }

    /// <summary>The factor of <paramref name="effort"/> (null: the default effort's); false for an effort the model does not know.</summary>
    public bool TryGetScale(string? effort, out float scale)
    {
        if (effort is null)
        {
            scale = DefaultScale;
            return true;
        }

        return _scales.TryGetValue(effort, out scale);
    }

    /// <summary>The steering of a model definition (its <see cref="WellKnown.ReasoningEfforts"/> properties); null for a model without.</summary>
    public static ReasoningEffortSteering? Read(ModelDefinition definition)
    {
        var p = definition.Properties;
        if (!p.TryGetValue(WellKnown.ReasoningEfforts, out var n) || n is not string[] names
            || !p.TryGetValue(WellKnown.ReasoningEffortScales, out var s) || s is not float[] scales
            || !p.TryGetValue(WellKnown.DefaultReasoningEffort, out var d) || d is not string defaultEffort)
        {
            return null;
        }

        return new ReasoningEffortSteering(names, scales, defaultEffort);
    }

    /// <summary>Writes the steering into model properties (<see cref="WellKnown.ReasoningEfforts"/> and the keys next to it).</summary>
    public void WriteProperties(IDictionary<string, object> properties)
    {
        properties[WellKnown.ReasoningEfforts] = Names.ToArray();
        properties[WellKnown.ReasoningEffortScales] = Names.Select(name => _scales[name]).ToArray();
        properties[WellKnown.DefaultReasoningEffort] = Default;
    }
}
