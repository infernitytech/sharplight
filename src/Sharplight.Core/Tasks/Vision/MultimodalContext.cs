using Sharplight.Models;

namespace Sharplight.Vision;

/// <summary>
/// What an <see cref="IMultimodalArchitecture"/> needs to know about the loaded model while assembling a prompt:
/// the built definition (properties, vision parameters) and a way to find special tokens by their text.
/// </summary>
/// <param name="Model">The built model definition (properties, vision parameters).</param>
/// <param name="LookupToken">Finds a special token id by its text; returns <see langword="null"/> when the tokenizer has none.</param>
internal sealed record MultimodalContext(ModelDefinition Model, Func<string, int?> LookupToken)
{
    /// <summary>The id of a special token, or an error naming what the model lacks.</summary>
    /// <param name="text">The token text.</param>
    /// <exception cref="InvalidOperationException">The tokenizer has no such token.</exception>
    public int RequireToken(string text) => LookupToken(text) ?? throw new InvalidOperationException($"The tokenizer has no token '{text}'.");

    /// <summary>
    /// Tokenizes plain text the layout writes into the prompt (no special tokens added or parsed), e.g. Kimi K3.1's <c>image WxH</c>;
    /// <see langword="null"/> when the caller has no tokenizer at hand.
    /// </summary>
    public Func<string, int[]>? EncodeText { get; init; }

    /// <summary>The tokens of plain <paramref name="text"/>, or an error when the context has no <see cref="EncodeText"/>.</summary>
    /// <param name="text">The text.</param>
    /// <exception cref="InvalidOperationException">The context was created without a text encoder.</exception>
    public int[] Encode(string text)
        => (EncodeText ?? throw new InvalidOperationException("This image prompt writes text, but the multimodal context has no text encoder."))(text);
}
