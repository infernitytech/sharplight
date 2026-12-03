using Sharplight.Classification;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A text classifier with the labels NEG, NEU and POS that scores by the number of exclamation marks, and records what it was asked.</summary>
internal sealed class FakeTextClassifier : ITextClassifier
{
    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.TextClassification, "fake-sentiment", "bert");

    public IReadOnlyList<string> Labels { get; } = ["NEG", "NEU", "POS"];

    public int MaxSequenceLength => 512;

    /// <summary>When set, the classification throws it.</summary>
    public Exception? Failure { get; set; }

    /// <summary>The texts of every request.</summary>
    public List<string> Texts { get; } = [];

    /// <summary>The options of every request.</summary>
    public List<TextClassificationOptions?> Requests { get; } = [];

    public Task<IReadOnlyList<TextClassificationResult>> ClassifyAsync(IReadOnlyList<string> texts, TextClassificationOptions? options = null, CancellationToken cancellationToken = default)
    {
        if (Failure is { } failure)
        {
            throw failure;
        }

        Texts.AddRange(texts);
        Requests.Add(options);
        IReadOnlyList<TextClassificationResult> results = [.. texts.Select(Classify)];
        return Task.FromResult(results);
    }

    public Task<IReadOnlyList<TextClassificationResult>> ClassifyPairsAsync(IReadOnlyList<string> texts, IReadOnlyList<string> pairs, TextClassificationOptions? options = null, CancellationToken cancellationToken = default)
        => ClassifyAsync(texts, options, cancellationToken);

    private TextClassificationResult Classify(string text)
    {
        float positive = Math.Min(0.9f, 0.2f + (0.3f * text.Count(character => character == '!')));
        TextLabelScore[] all =
        [
            new(2, "POS", positive, 2f),
            new(1, "NEU", (1 - positive) * 0.7f, 0f),
            new(0, "NEG", (1 - positive) * 0.3f, -2f),
        ];
        int topK = 0;
        if (Requests.Count > 0 && Requests[^1] is { } options)
        {
            topK = options.TopK;
        }

        return new TextClassificationResult([.. all.OrderByDescending(label => label.Score).Take(topK > 0 ? topK : all.Length)], text.Split(' ').Length + 2);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
