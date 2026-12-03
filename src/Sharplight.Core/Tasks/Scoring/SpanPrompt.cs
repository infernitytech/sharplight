namespace Sharplight.Scoring;

/// <summary>A tokenized span scoring prompt: its tokens, question spans and option spans (see <see cref="SpanScorerClient.Encode"/>).</summary>
/// <param name="Tokens">The token ids.</param>
/// <param name="Questions">The question spans, in prompt order.</param>
/// <param name="Options">The option spans, in prompt order; each refers to its question by index.</param>
internal sealed record SpanPrompt(ReadOnlyMemory<int> Tokens, IReadOnlyList<SpanQuestion> Questions, IReadOnlyList<SpanOption> Options)
{
    /// <summary>
    /// The image rows of a prompt with images (<see cref="SpanScorerClient.Assemble"/>), or <see langword="null"/> for a text prompt (text
    /// positions, no embedding rows). <see cref="Tokens"/> are then the rows (the image placeholder's id on image rows) and the spans index rows.
    /// </summary>
    public SpanPromptMedia? Media { get; init; }

    /// <summary>
    /// Checks that the spans lie inside the tokens and have tokens, that every question has an option and that the options of a question are
    /// consecutive (options are listed question by question).
    /// </summary>
    /// <exception cref="ArgumentException">A span is invalid.</exception>
    public void Validate()
    {
        if (Questions.Count == 0 || Options.Count == 0)
        {
            throw new ArgumentException("A span scoring prompt needs at least one question and one option.");
        }

        var answered = new bool[Questions.Count];
        foreach (var q in Questions)
        {
            CheckSpan(q.Start, q.Length, "question");
        }

        int previous = -1;
        foreach (var o in Options)
        {
            CheckSpan(o.Start, o.Length, "option");
            if ((uint)o.Question >= (uint)Questions.Count)
            {
                throw new ArgumentException($"An option refers to question {o.Question}; the prompt has {Questions.Count}.");
            }

            if (o.Question != previous && answered[o.Question])
            {
                throw new ArgumentException($"The options of question {o.Question} are not consecutive.");
            }

            previous = o.Question;

            answered[o.Question] = true;
        }

        int open = Array.IndexOf(answered, false);
        if (open >= 0)
        {
            throw new ArgumentException($"Question {open} has no option.");
        }
    }

    private void CheckSpan(int start, int length, string what)
    {
        if (length <= 0 || start < 0 || start + length > Tokens.Length)
        {
            throw new ArgumentException($"A {what} span [{start}, {start + length}) is empty or outside the {Tokens.Length} tokens.");
        }
    }
}
