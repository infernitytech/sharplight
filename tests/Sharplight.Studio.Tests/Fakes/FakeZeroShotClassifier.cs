using Sharplight.Classification;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A zero-shot classifier that scores a candidate label by how early it comes in the list, and records what it was asked.</summary>
internal sealed class FakeZeroShotClassifier : IZeroShotTextClassifier
{
    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.ZeroShotClassification, "fake-nli", "deberta-v2");

    public int MaxSequenceLength => 512;

    /// <summary>The candidate labels of every request.</summary>
    public List<IReadOnlyList<string>> Candidates { get; } = [];

    /// <summary>The options of every request.</summary>
    public List<ZeroShotClassificationOptions?> Requests { get; } = [];

    public Task<IReadOnlyList<TextClassificationResult>> ClassifyAsync(IReadOnlyList<string> texts, IReadOnlyList<string> candidateLabels, ZeroShotClassificationOptions? options = null, CancellationToken cancellationToken = default)
    {
        Candidates.Add(candidateLabels);
        Requests.Add(options);
        // Ascending order on purpose: the page ranks them itself.
        var predictions = candidateLabels.Select((label, index) => new TextLabelScore(index, label, 1f / (index + 2), 0f)).Reverse().ToList();
        IReadOnlyList<TextClassificationResult> results = [.. texts.Select(_ => new TextClassificationResult(predictions, 9))];
        return Task.FromResult(results);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
