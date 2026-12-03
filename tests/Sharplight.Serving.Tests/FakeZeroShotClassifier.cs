using Sharplight.Classification;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>A zero-shot classifier whose entailment logit of a candidate is 2 when the text contains it, else 0; records the calls.</summary>
internal sealed class FakeZeroShotClassifier : IZeroShotTextClassifier
{
    public TaskClientMetadata Metadata { get; } = new(ModelKinds.ZeroShotClassification, "fake-nli", "fake");

    public int MaxSequenceLength => 64;

    public List<(IReadOnlyList<string> Labels, ZeroShotClassificationOptions Options)> Calls { get; } = [];

    public Task<IReadOnlyList<TextClassificationResult>> ClassifyAsync(IReadOnlyList<string> texts, IReadOnlyList<string> candidateLabels,
        ZeroShotClassificationOptions? options = null, CancellationToken cancellationToken = default)
    {
        options ??= new ZeroShotClassificationOptions();
        Calls.Add((candidateLabels, options));
        var results = new List<TextClassificationResult>();
        foreach (var text in texts)
        {
            float[] logits = [.. candidateLabels.Select(label => text.Contains(label, StringComparison.OrdinalIgnoreCase) ? 2f : 0f)];
            float sum = logits.Sum(MathF.Exp);
            var predictions = candidateLabels
                .Select((label, i) => new TextLabelScore(i, label, options.MultiLabel ? 1 / (1 + MathF.Exp(-logits[i])) : MathF.Exp(logits[i]) / sum, logits[i]))
                .OrderByDescending(p => p.Score)
                .ToList();
            results.Add(new TextClassificationResult(predictions, text.Length * candidateLabels.Count));
        }

        return Task.FromResult<IReadOnlyList<TextClassificationResult>>(results);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
