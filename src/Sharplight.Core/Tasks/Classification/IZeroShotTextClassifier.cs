using Sharplight.Tasks;

namespace Sharplight.Classification;

/// <summary>
/// Zero-shot text classification through natural language inference (kind <see cref="Models.ModelKinds.ZeroShotClassification"/>), as the
/// transformers zero-shot-classification pipeline does it: every candidate label becomes a hypothesis (<c>"This example is {label}."</c>) that an
/// NLI sequence classifier (MNLI / FEVER / ANLI models such as DeBERTa-v3-base-mnli-fever-anli, whose labels include "entailment") reads
/// as a pair with the text. Single-label: the softmax of the entailment logits over the candidates; multi-label: per candidate the
/// softmax of (contradiction, entailment). Follows the task-client pattern of every model kind (<see cref="ITaskClient"/>).
/// </summary>
/// <example>
/// <code>
/// services.AddZeroShotTextClassifier(o => { o.ModelPath = "DeBERTa-v3-base-mnli-fever-anli"; o.Devices = [slot]; });
/// var classifier = provider.GetRequiredService&lt;IZeroShotTextClassifier&gt;();
/// var results = await classifier.ClassifyAsync(["The new GPU doubles the frame rate"], ["technology", "sports", "politics"]);
/// // results[0].Top!.Label == "technology"
/// </code>
/// </example>
public interface IZeroShotTextClassifier : ITaskClient
{
    /// <summary>Longest (text, hypothesis) pair in tokens: the model's limit, at most <see cref="TaskLoadOptions.MaxBatchTokens"/>.</summary>
    public int MaxSequenceLength { get; }

    /// <summary>Scores every candidate label for every text (all pairs batched); results are in text order.</summary>
    /// <param name="texts">The texts to classify.</param>
    /// <param name="candidateLabels">The candidate labels (at least one).</param>
    /// <param name="options">Hypothesis template, multi-label scoring and truncation, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One classification per text, its <see cref="TextClassificationResult.Predictions"/> over the candidates, best first.</returns>
    public Task<IReadOnlyList<TextClassificationResult>> ClassifyAsync(IReadOnlyList<string> texts, IReadOnlyList<string> candidateLabels, ZeroShotClassificationOptions? options = null, CancellationToken cancellationToken = default);
}
