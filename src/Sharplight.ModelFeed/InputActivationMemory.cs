namespace Sharplight.ModelFeed;

/// <summary>
/// The activations of a packed-sequence encoder (text embedder, reranker) that compiles its pass for its longest input (#2722): the
/// <see cref="MemoryRequirement.Overhead"/> it belongs to counts a pass of <see cref="Tokens"/> rows; a load with a shorter longest input
/// (<c>TaskLoadOptions.MaxSequenceLength</c>, an instance's chosen context) needs <see cref="BytesPerToken"/> less per token, down to a pass of
/// <see cref="BatchTokens"/> rows, which the encoder always compiles (<see cref="MemoryRequirement.OverheadFor(int)"/>).
/// </summary>
public sealed record InputActivationMemory
{
    /// <summary>The longest input the overhead counts (the model's maximum), in tokens.</summary>
    public int Tokens { get; init; }

    /// <summary>The rows of a batch pass: the overhead does not shrink below a pass of this many tokens.</summary>
    public int BatchTokens { get; init; }

    /// <summary>Activation bytes per token of the longest input between <see cref="BatchTokens"/> and <see cref="Tokens"/>.</summary>
    public long BytesPerToken { get; init; }
}
