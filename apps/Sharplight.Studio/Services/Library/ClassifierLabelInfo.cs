namespace Sharplight.Studio.Services.Library;

/// <summary>What <see cref="ModelInspector"/> knows of a classifier's labels: how many there are and whether one is an entailment label (an NLI head).</summary>
/// <param name="Count">The number of labels.</param>
/// <param name="IsNli">A label starts with "entail" (the zero-shot pipeline's entailment label).</param>
internal sealed record ClassifierLabelInfo(int Count, bool IsNli)
{
    /// <summary>Whether <paramref name="label"/> is an entailment label: it starts with "entail", whatever its case.</summary>
    /// <param name="label">The label name.</param>
    public static bool IsEntailment(string label) => label.StartsWith("entail", StringComparison.OrdinalIgnoreCase);
}
