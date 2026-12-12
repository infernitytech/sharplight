namespace Sharplight.ModelFeed;

/// <summary>
/// The vision encoder's activations of a multimodal chat model as a function of the host's image token budget (#2985): the
/// <see cref="MemoryRequirement.Overhead"/> it belongs to counts the encoder compiled for images of <see cref="Tokens"/> output tokens (the engine's
/// default budget: <c>LlmLoadOptions.ImageTokens</c> unset); a host that loads with another budget (Sharplight Server nodes: 2,560) needs
/// <see cref="BytesPerToken"/> more or less per token of it, never below a budget of <see cref="MinTokens"/>, which the encoder always compiles
/// (<see cref="MemoryRequirement.OverheadForImageTokens(int)"/>).
/// </summary>
public sealed record ImageInputMemory
{
    /// <summary>The image token budget the overhead counts (the engine's default bound of the model's vision encoder).</summary>
    public int Tokens { get; init; }

    /// <summary>The smallest bound the encoder compiles whatever the budget (fixed-size and tiled towers' own image size); 0 when none.</summary>
    public int MinTokens { get; init; }

    /// <summary>Activation bytes per image token of the budget (the growth between two measured budgets, rounded up).</summary>
    public long BytesPerToken { get; init; }
}
