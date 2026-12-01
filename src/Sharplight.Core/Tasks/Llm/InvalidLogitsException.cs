namespace Sharplight.Llm;

/// <summary>
/// A step of the model returned a logits row without a finite selectable value (NaN or infinite logits): nothing can be sampled from it. The
/// context the row was computed from is suspect too.
/// </summary>
/// <param name="message">What was wrong.</param>
public sealed class InvalidLogitsException(string message = InvalidLogitsException.DefaultMessage) : InvalidOperationException(message)
{
    internal const string DefaultMessage = "The model returned logits without a finite selectable value (NaN or infinite): the step's result is unusable.";
}
