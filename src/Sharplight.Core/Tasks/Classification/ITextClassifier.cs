using Sharplight.Tasks;

namespace Sharplight.Classification;

/// <summary>
/// Text classification (kind <see cref="Models.ModelKinds.TextClassification"/>): label scores of a text or a text pair from an encoder's
/// sequence classification head (BERT / RoBERTa / DeBERTa / ModernBERT <c>*ForSequenceClassification</c>, the model's
/// <see cref="Models.WellKnown.ClassifyGraph"/>). Scores are the softmax over the labels, or each label's sigmoid for multi-label and
/// single-logit models, as the transformers text-classification pipeline computes them. Texts are batched as packed sequences.
/// Follows the task-client pattern of every model kind (<see cref="ITaskClient"/>); requests are serialized.
/// </summary>
/// <example>
/// <code>
/// services.AddTextClassifier(o => { o.ModelPath = "distilbert-sst2"; o.Devices = [slot]; });
/// var classifier = provider.GetRequiredService&lt;ITextClassifier&gt;();
/// var results = await classifier.ClassifyAsync(["I loved it", "Not worth the money"]);
/// // results[0].Top!.Label == "POSITIVE"
/// </code>
/// </example>
public interface ITextClassifier : ITaskClient
{
    /// <summary>The label names in the order of the head's logits (the checkpoint's <c>id2label</c>; <c>LABEL_i</c> when it has none).</summary>
    public IReadOnlyList<string> Labels { get; }

    /// <summary>Longest input in tokens (special tokens included): the model's limit, at most <see cref="TaskLoadOptions.MaxBatchTokens"/>.</summary>
    public int MaxSequenceLength { get; }

    /// <summary>Classifies every text (batched); results are in input order.</summary>
    /// <param name="texts">The texts.</param>
    /// <param name="options">Scoring, top-k and truncation, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One classification per text.</returns>
    public Task<IReadOnlyList<TextClassificationResult>> ClassifyAsync(IReadOnlyList<string> texts, TextClassificationOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Classifies text pairs (premise / hypothesis, question / passage, ...): each pair is read as one sequence with the tokenizer's pair layout
    /// (<c>[CLS] a [SEP] b [SEP]</c>, RoBERTa's <c>&lt;s&gt; a &lt;/s&gt;&lt;/s&gt; b &lt;/s&gt;</c>), longest-first truncation.
    /// </summary>
    /// <param name="texts">The first texts.</param>
    /// <param name="pairs">The second texts, as many as <paramref name="texts"/>.</param>
    /// <param name="options">Scoring, top-k and truncation, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One classification per pair.</returns>
    public Task<IReadOnlyList<TextClassificationResult>> ClassifyPairsAsync(IReadOnlyList<string> texts, IReadOnlyList<string> pairs, TextClassificationOptions? options = null, CancellationToken cancellationToken = default);
}
