using Sharplight.Llm.Structured;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// The per-sequence state of a <see cref="ReasoningBudgetConstraint"/>: where the output is (before, inside or after the reasoning block), how
/// many reasoning tokens it has, how much of the forced end marker is written and how many answer tokens followed. Not thread-safe.
/// </summary>
internal sealed class ReasoningBudgetMatcher : IConstraintMatcher
{
    private readonly ReasoningBudgetConstraint _c;
    private readonly IConstraintMatcher? _inner;
    private readonly Stack<State> _history = new();
    private State _s;

    public ReasoningBudgetMatcher(ReasoningBudgetConstraint constraint, IConstraintMatcher? inner)
    {
        _c = constraint;
        _inner = inner;
        _s = new State(constraint.StartsInReasoning ? Phase.Reasoning : Phase.Before, 0, 0, "", 0);
    }

    private enum Phase
    {
        /// <summary>No reasoning block opened yet.</summary>
        Before,
        /// <summary>Inside the reasoning block.</summary>
        Reasoning,
        /// <summary>The block is closed (or the answer started without one): only the answer limit is left to apply.</summary>
        After,
    }

    /// <summary>
    /// One step's state; <paramref name="Forced"/> = end-marker tokens written by force so far, <paramref name="Answer"/> = tokens after the block
    /// (the whole output from the first answer token when there is no block).
    /// </summary>
    private readonly record struct State(Phase Phase, int Tokens, int Forced, string Tail, int Answer);

    /// <summary>Reasoning tokens written so far (for tests).</summary>
    internal int ReasoningTokens => _s.Tokens;

    /// <summary>Whether the next token is forced (the budget is used up and the end marker is not complete).</summary>
    private bool Forcing => _s.Phase == Phase.Reasoning && _s.Tokens >= _c.Budget;

    /// <summary>Answer tokens written so far (for tests).</summary>
    internal int AnswerTokens => _s.Answer;

    /// <summary>Whether the answer has <see cref="ReasoningBudgetConstraint.AnswerLimit"/> tokens.</summary>
    private bool AnswerFull => _c.AnswerLimit > 0 && _s.Phase == Phase.After && _s.Answer >= _c.AnswerLimit;

    /// <inheritdoc/>
    public bool IsComplete => !Forcing && (_inner?.IsComplete ?? true);

    /// <inheritdoc/>
    public bool IsTerminated => !Forcing && (AnswerFull || (_inner?.IsTerminated ?? false));

    /// <inheritdoc/>
    public bool IsAtLengthLimit => AnswerFull && !(_inner?.IsTerminated ?? false);

    /// <inheritdoc/>
    public void FillAllowed(TokenMask mask)
    {
        if (_inner is null)
        {
            mask.AllowAll();
        }
        else
        {
            _inner.FillAllowed(mask);
        }

        if (Forcing)
        {
            int next = _c.EndTokens[_s.Forced];
            // The wrapped grammar reads the reasoning as free text up to the same marker, so it allows it; should it not, its mask wins.
            if (mask.IsAllowed(next))
            {
                mask.Clear();
                mask.Allow(next);
            }
        }
    }

    /// <inheritdoc/>
    public bool Accept(int token)
    {
        if (_inner is not null && !_inner.Accept(token))
        {
            return false;
        }

        _history.Push(_s);
        _s = Next(_s, token);
        return true;
    }

    /// <inheritdoc/>
    public void Rollback(int count)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThan(count, _history.Count);
        _inner?.Rollback(count);
        for (int i = 0; i < count; i++)
        {
            _s = _history.Pop();
        }
    }

    private State Next(State s, int token)
    {
        if (s.Phase == Phase.After)
        {
            return s with { Answer = s.Answer + 1 };
        }

        string tail = s.Tail + _c.TokenText(token);
        if (s.Phase == Phase.Before)
        {
            int at = tail.IndexOf(_c.Start, StringComparison.Ordinal);
            if (at >= 0)
            {
                // The block opened; text after the marker in the same token is reasoning already.
                return Continue(new State(Phase.Reasoning, 0, 0, "", 0), tail[(at + _c.Start.Length)..], countsToken: false);
            }

            // Anything but whitespace or a prefix of the start marker is the answer: there is no reasoning block to cap.
            string trimmed = tail.TrimStart();
            return trimmed.Length == 0 || _c.Start.StartsWith(trimmed, StringComparison.Ordinal)
                ? s with { Tail = Keep(tail) }
                : s with { Phase = Phase.After, Tail = "", Answer = 1 };
        }

        bool forced = s.Tokens >= _c.Budget && s.Forced < _c.EndTokens.Length && token == _c.EndTokens[s.Forced];
        var next = Continue(s with { Tail = "" }, tail, countsToken: !forced);
        if (forced && next.Phase == Phase.Reasoning)
        {
            next = next with { Forced = s.Forced + 1 };
            if (next.Forced == _c.EndTokens.Length)
            {
                // The forced marker is complete even if its text did not match (a tokenizer that renders it differently).
                next = next with { Phase = Phase.After, Tail = "" };
            }
        }

        return next;
    }

    /// <summary>Advances a reasoning state over <paramref name="tail"/> (kept text plus the new token's text).</summary>
    private State Continue(State s, string tail, bool countsToken)
    {
        foreach (string end in _c.Ends)
        {
            if (tail.Contains(end, StringComparison.Ordinal))
            {
                return new State(Phase.After, s.Tokens, s.Forced, "", 0);
            }
        }

        return s with { Tokens = s.Tokens + (countsToken ? 1 : 0), Tail = Keep(tail) };
    }

    private string Keep(string tail) => tail.Length <= _c.TailLength ? tail : tail[^_c.TailLength..];
}
