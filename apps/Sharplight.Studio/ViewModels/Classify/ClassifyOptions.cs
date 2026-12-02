using Sharplight.Llm.Classification;

namespace Sharplight.Studio.ViewModels.Classify;

/// <summary>The Classify page's parameters mapped to the task options of every mode (a mode uses its own).</summary>
/// <param name="Text">Options of text classification.</param>
/// <param name="ZeroShot">Options of zero-shot classification.</param>
/// <param name="Token">Options of token classification.</param>
/// <param name="TopK">How many labels the result lists (0: all).</param>
/// <param name="Entities">Options of entity extraction.</param>
internal sealed record ClassifyOptions(TextClassificationOptions Text, ZeroShotClassificationOptions ZeroShot, TokenClassificationOptions Token, int TopK,
    EntityExtractionOptions Entities);
