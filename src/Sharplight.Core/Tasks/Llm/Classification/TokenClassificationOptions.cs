namespace Sharplight.Llm.Classification;

/// <summary>Per-request settings of <see cref="ITokenClassifier"/>.</summary>
public sealed record TokenClassificationOptions
{
    /// <summary>How tokens are merged into entities (default <see cref="TokenAggregation.Simple"/>).</summary>
    public TokenAggregation Aggregation { get; init; } = TokenAggregation.Simple;

    /// <summary>Labels (entity types after aggregation) left out of the result (default "O", the outside tag).</summary>
    public IReadOnlyList<string> IgnoreLabels { get; init; } = ["O"];
}
