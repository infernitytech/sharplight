namespace Sharplight.Cli.Diagnostics;

/// <summary>What <see cref="GreedyTracer"/> decodes.</summary>
/// <param name="RenderPrompt">
/// The prompt text: called with the vision encoder's image placeholder when the trace has images (the chat template with the image parts), else
/// with null (the plain prompt or the chat template's text).
/// </param>
/// <param name="AddSpecialTokens">Let the tokenizer add BOS: true for a plain prompt, false when the chat template emits it.</param>
/// <param name="MaxNewTokens">Tokens to decode.</param>
/// <param name="ReasoningEffort">Reasoning effort of models that steer by it (Raon-1); null: the model's default.</param>
internal sealed record GreedyTraceSettings(Func<string?, string> RenderPrompt, bool AddSpecialTokens, int MaxNewTokens, string? ReasoningEffort);
