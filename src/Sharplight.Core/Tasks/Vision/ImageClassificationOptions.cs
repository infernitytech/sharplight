namespace Sharplight.Vision;

/// <summary>Per-request settings of <see cref="IImageClassifier"/> and zero-shot classification.</summary>
public sealed record ImageClassificationOptions
{
    /// <summary>How many of the best classes to return; 0 returns every class. <see langword="null"/> for the default (5).</summary>
    public int? TopK { get; init; }

    /// <summary>The value a <see langword="null"/> <see cref="TopK"/> resolves to.</summary>
    internal const int DefaultTopK = 5;
}
