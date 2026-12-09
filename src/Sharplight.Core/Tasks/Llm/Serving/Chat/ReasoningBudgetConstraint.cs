using System.Text;
using Sharplight.Llm.Structured;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// Caps a chat answer's reasoning block at a token budget (<see cref="ChatReasoning.MaxTokens"/>, #2642): once the model has written that many
/// tokens inside the block, the matcher allows only the tokens of the reasoning end marker (e.g. <c>&lt;/think&gt;</c>) until it is written,
/// so the answer starts. Wraps the request's own constraint (response format, tool calls), whose reasoning block is free text up to the same
/// end marker; without one, every token stays allowed outside the forced marker. With an answer limit (#2668) it also counts the tokens after
/// the block and ends the output (<see cref="IConstraintMatcher.IsAtLengthLimit"/>) when the answer has that many, however much of the budget
/// the block used. Immutable and thread-safe.
/// </summary>
internal sealed class ReasoningBudgetConstraint : IOutputConstraint
{
    /// <summary>Creates the constraint.</summary>
    /// <param name="tokenizer">The model's tokenizer (token texts for marker detection).</param>
    /// <param name="markers">The template's reasoning markers.</param>
    /// <param name="endTokens">The end marker as tokens (what is forced at the budget).</param>
    /// <param name="budget">Reasoning tokens allowed before the end marker is forced (≥ 0).</param>
    /// <param name="startsInReasoning">The prompt already opened the reasoning block.</param>
    /// <param name="otherEnds">Further texts that end the block without a forced marker (a tool call's start marker on Gemma 4).</param>
    /// <param name="inner">The request's own constraint, or null.</param>
    /// <param name="answerLimit">Tokens the answer after the block may have (0 = no limit of its own).</param>
    public ReasoningBudgetConstraint(ITokenizer tokenizer, ReasoningMarkers markers, int[] endTokens, int budget, bool startsInReasoning,
        IReadOnlyList<string> otherEnds, IOutputConstraint? inner, int answerLimit = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(budget);
        ArgumentOutOfRangeException.ThrowIfNegative(answerLimit);
        ArgumentOutOfRangeException.ThrowIfZero(endTokens.Length);
        Tokenizer = tokenizer;
        Start = markers.Start;
        Ends = [markers.End, .. otherEnds.Where(e => !string.IsNullOrEmpty(e))];
        EndTokens = endTokens;
        Budget = budget;
        StartsInReasoning = startsInReasoning;
        Inner = inner;
        AnswerLimit = answerLimit;
        TailLength = Math.Max(Start.Length, Ends.Max(e => e.Length));
    }

    /// <summary>The model's tokenizer.</summary>
    public ITokenizer Tokenizer { get; }
    /// <summary>Text that opens the reasoning block.</summary>
    public string Start { get; }
    /// <summary>Texts that close the reasoning block; the first is the end marker.</summary>
    public IReadOnlyList<string> Ends { get; }
    /// <summary>The forced end marker's tokens.</summary>
    public int[] EndTokens { get; }
    /// <summary>Reasoning tokens before the end marker is forced.</summary>
    public int Budget { get; }
    /// <summary>Whether the output starts inside the reasoning block.</summary>
    public bool StartsInReasoning { get; }
    /// <summary>The wrapped constraint, or null.</summary>
    public IOutputConstraint? Inner { get; }
    /// <summary>Tokens the answer after the block may have; 0 = no limit of its own.</summary>
    public int AnswerLimit { get; }
    /// <summary>Characters of output text kept for marker detection.</summary>
    internal int TailLength { get; }

    /// <summary>The text of a token for marker detection (markers are ASCII, so bytes map one to one).</summary>
    internal string TokenText(int token) => Encoding.Latin1.GetString(Tokenizer.TokenBytes(token));

    /// <inheritdoc/>
    public IConstraintMatcher CreateMatcher() => new ReasoningBudgetMatcher(this, Inner?.CreateMatcher());
}
