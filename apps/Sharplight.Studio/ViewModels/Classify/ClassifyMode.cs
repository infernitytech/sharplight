namespace Sharplight.Studio.ViewModels.Classify;

/// <summary>What the Classify page does with the chosen model; follows the model's kind.</summary>
internal enum ClassifyMode
{
    /// <summary>No model is chosen.</summary>
    None,

    /// <summary>Text classification: the labels of the model's head (sentiment, topic, ...), best first.</summary>
    Text,

    /// <summary>An NLI model: scores the candidate labels the user types (zero-shot), or classifies the text with the labels of its head when there are none.</summary>
    ZeroShot,

    /// <summary>Token classification: the entities (names, places, ...) the text contains, highlighted in it.</summary>
    Token,

    /// <summary>Entity extraction (GLiNER): the entities of the types the user names, highlighted in the text.</summary>
    Entities,
}
