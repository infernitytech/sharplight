using Sharplight.Classification;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A two-label sequence classifier (NEGATIVE, POSITIVE): the logits are (0, number of exclamation marks); a pair is read as <c>text [SEP] pair</c>.
/// Inputs over 16 characters are cut, or rejected without truncation. Records the options of every call.
/// </summary>
internal sealed class FakeTextClassifier : ITextClassifier
{
    public TaskClientMetadata Metadata { get; } = new(ModelKinds.TextClassification, "fake-sentiment", "fake");

    public IReadOnlyList<string> Labels { get; } = ["NEGATIVE", "POSITIVE"];

    public int MaxSequenceLength => 16;

    public List<TextClassificationOptions> Calls { get; } = [];

    public List<IReadOnlyList<string>> Pairs { get; } = [];

    public Task<IReadOnlyList<TextClassificationResult>> ClassifyAsync(IReadOnlyList<string> texts, TextClassificationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        options ??= new TextClassificationOptions();
        Calls.Add(options);
        return Run(texts, options);
    }

    public Task<IReadOnlyList<TextClassificationResult>> ClassifyPairsAsync(IReadOnlyList<string> texts, IReadOnlyList<string> pairs,
        TextClassificationOptions? options = null, CancellationToken cancellationToken = default)
    {
        options ??= new TextClassificationOptions();
        Calls.Add(options);
        Pairs.Add(pairs);
        return Run([.. texts.Select((text, i) => text + " [SEP] " + pairs[i])], options);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }

    private static Task<IReadOnlyList<TextClassificationResult>> Run(IReadOnlyList<string> texts, TextClassificationOptions options)
    {
        var results = new List<TextClassificationResult>();
        foreach (var text in texts)
        {
            if (text.Length > 16 && !options.Truncate)
            {
                return Task.FromException<IReadOnlyList<TextClassificationResult>>(new ArgumentException($"Input has {text.Length} tokens; the model accepts at most 16."));
            }

            float[] logits = [0, text.Count(c => c == '!')];
            float[] scores = options.Scoring switch
            {
                ClassifierScoring.None => logits,
                ClassifierScoring.Sigmoid => [.. logits.Select(x => 1 / (1 + MathF.Exp(-x)))],
                _ => Softmax(logits),
            };
            var predictions = new[] { "NEGATIVE", "POSITIVE" }.Select((label, i) => new TextLabelScore(i, label, scores[i], logits[i])).OrderByDescending(p => p.Score).ToList();
            results.Add(new TextClassificationResult(options.TopK > 0 ? predictions.Take(options.TopK).ToList() : predictions, Math.Min(text.Length, 16)));
        }

        return Task.FromResult<IReadOnlyList<TextClassificationResult>>(results);
    }

    private static float[] Softmax(float[] logits)
    {
        float sum = logits.Sum(MathF.Exp);
        return [.. logits.Select(x => MathF.Exp(x) / sum)];
    }
}
