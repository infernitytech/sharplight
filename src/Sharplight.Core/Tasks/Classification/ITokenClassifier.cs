using Sharplight.Tasks;

namespace Sharplight.Classification;

/// <summary>
/// Token classification (kind <see cref="Models.ModelKinds.TokenClassification"/>): named entity recognition, part-of-speech tagging and
/// other per-token labelling with an encoder's token classification head (<c>*ForTokenClassification</c>, the model's
/// <see cref="Models.WellKnown.TokenClassifyGraph"/>). Every token gets the softmax over the labels; word pieces are then merged into words
/// and BIO / IOB2 tags into entities the way the transformers token-classification pipeline does it (<see cref="TokenAggregation"/>), with
/// character offsets into the input text. Texts longer than <see cref="MaxSequenceLength"/> are read in consecutive windows. Follows the
/// task-client pattern of every model kind (<see cref="ITaskClient"/>); requests are serialized.
/// </summary>
/// <example>
/// <code>
/// services.AddTokenClassifier(o => { o.ModelPath = "bert-base-NER"; o.Devices = [slot]; });
/// var ner = provider.GetRequiredService&lt;ITokenClassifier&gt;();
/// var results = await ner.ClassifyAsync(["My name is Wolfgang and I live in Berlin"]);
/// // results[0].Entities: PER "Wolfgang" [11, 19), LOC "Berlin" [34, 40)
/// </code>
/// </example>
public interface ITokenClassifier : ITaskClient
{
    /// <summary>The label names in the order of the head's logits (the checkpoint's <c>id2label</c>, e.g. O, B-PER, I-PER, ...).</summary>
    public IReadOnlyList<string> Labels { get; }

    /// <summary>Longest window in tokens (special tokens included): the model's limit, at most <see cref="TaskLoadOptions.MaxBatchTokens"/>.</summary>
    public int MaxSequenceLength { get; }

    /// <summary>Labels the tokens of every text (batched); results are in input order.</summary>
    /// <param name="texts">The texts.</param>
    /// <param name="options">Aggregation and ignored labels, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One result per text.</returns>
    public Task<IReadOnlyList<TokenClassificationResult>> ClassifyAsync(IReadOnlyList<string> texts, TokenClassificationOptions? options = null, CancellationToken cancellationToken = default);
}
