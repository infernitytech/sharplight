namespace Sharplight.Speech;

/// <summary>
/// The graph contract of the <see cref="Models.ModelKinds.SpokenLanguageIdentification"/> kind: a component with the role
/// <see cref="Models.ModelComponentRoles.Encoder"/> and the graph <see cref="Graph"/> (the time-major features of a recording in, one logit per language
/// out), its configuration naming the languages (<see cref="LabelsKey"/>) and the longest input (<see cref="MaxFramesKey"/>), and a
/// <see cref="Models.ModelComponentRoles.FeatureExtractor"/> component with the front end.
/// </summary>
internal static class SpokenLanguageGraphs
{
    /// <summary>The graph.</summary>
    public const string Graph = "language_id";

    /// <summary>Input: f32 <c>[frames, channels]</c>, the front end's features (frames symbolic: the token symbol).</summary>
    public const string FeaturesInput = "features";

    /// <summary>Output: f32 <c>[1, languages]</c>, the logits (log-probabilities up to a constant).</summary>
    public const string LogitsOutput = "logits";

    /// <summary>The configuration key of the language codes, string[] in output order.</summary>
    public const string LabelsKey = "labels";

    /// <summary>The configuration key of the most feature frames one run takes.</summary>
    public const string MaxFramesKey = "maxFrames";

    /// <summary>The configuration key of the fewest feature frames one run takes (shorter audio is padded with silence).</summary>
    public const string MinFramesKey = "minFrames";
}
