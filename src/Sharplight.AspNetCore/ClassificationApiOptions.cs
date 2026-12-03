using Sharplight.Llm.Classification;

namespace Sharplight.AspNetCore;

/// <summary>
/// Default models and limits of the classification endpoints: the text classifiers a host serves on <c>/v1/classify</c>, <c>/v1/classify/zero-shot</c>, <c>/v1/classify/tokens</c> and <c>/v1/classify/entities</c>, by the name clients pass
/// as <c>model</c>, and the request limits.
/// The models are registered with <c>AddSharplightTextClassifier</c> and its siblings; their <c>configure</c> callbacks and an instance registered in the container set the limits and defaults.
/// </summary>
public sealed class ClassificationApiOptions
{
    /// <summary>Sequence classifiers by name, served on <c>/v1/classify</c>.</summary>
    internal Dictionary<string, ITextClassifier> TextClassifiers { get; } = new(StringComparer.Ordinal);

    /// <summary>Zero-shot (NLI) classifiers by name, served on <c>/v1/classify/zero-shot</c>.</summary>
    internal Dictionary<string, IZeroShotTextClassifier> ZeroShotClassifiers { get; } = new(StringComparer.Ordinal);

    /// <summary>Token classifiers (named entity recognition and the like) by name, served on <c>/v1/classify/tokens</c>.</summary>
    internal Dictionary<string, ITokenClassifier> TokenClassifiers { get; } = new(StringComparer.Ordinal);

    /// <summary>Zero-shot entity extractors (GLiNER) by name, served on <c>/v1/classify/entities</c>.</summary>
    internal Dictionary<string, IEntityExtractor> EntityExtractors { get; } = new(StringComparer.Ordinal);

    /// <summary>Sequence classifier used when a request names none or an unknown one while only one is registered (default: the first registered).</summary>
    public string? DefaultTextClassifier { get; set; }

    /// <summary>Zero-shot classifier used when a request names none or an unknown one while only one is registered (default: the first registered).</summary>
    public string? DefaultZeroShotClassifier { get; set; }

    /// <summary>Token classifier used when a request names none or an unknown one while only one is registered (default: the first registered).</summary>
    public string? DefaultTokenClassifier { get; set; }

    /// <summary>Entity extractor used when a request names none or an unknown one while only one is registered (default: the first registered).</summary>
    public string? DefaultEntityExtractor { get; set; }

    /// <summary>Most texts in one request (<c>input</c>).</summary>
    public int MaxInputs { get; set; } = 1024;

    /// <summary>Most candidate labels of a zero-shot request (every text is read once per label) and most entity types of an entity extraction request.</summary>
    public int MaxCandidateLabels { get; set; } = 128;

    /// <summary>Largest accepted request body.</summary>
    public long MaxRequestBodyBytes { get; set; } = 32 * 1024 * 1024;
}
