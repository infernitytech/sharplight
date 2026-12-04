namespace Sharplight.Scoring;

/// <summary>Typed decisions (<see cref="DecisionRequest"/>, llama.cpp's <c>/v1/systemone</c>) on an <see cref="ISpanScorer"/>.</summary>
public static class SpanScorerDecisions
{
    extension(ISpanScorer scorer)
    {
        /// <summary>
        /// Answers typed questions about a state: renders the prompts in the scorer's <see cref="ISpanScorer.DecisionFormat"/> (or
        /// <paramref name="format"/>; <see cref="DecisionPrompts.Render"/>), scores each and turns the scores into answers
        /// (<see cref="DecisionPrompts.Answer"/>). Clef answers every question in one forward pass (with the request's images, if any:
        /// <see cref="ISpanScorer.ScoreWithImagesAsync"/>), Decision 2.0 one pass per question.
        /// The probabilities are calibrated with the model's <see cref="ISpanScorer.DecisionCalibration"/> (score biases, temperatures) as llama.cpp does.
        /// </summary>
        /// <param name="request">The state and the questions.</param>
        /// <param name="format">The prompt format, or <see langword="null"/> for the scorer's.</param>
        /// <param name="options">Tokenization options, or <see langword="null"/> for the defaults (special-token text is parsed, as llama.cpp does).</param>
        /// <param name="cancellationToken">Cancels the request.</param>
        /// <returns>One answer per question, in request order.</returns>
        /// <exception cref="ArgumentException">The request is invalid, or a prompt exceeds the scorer's limits.</exception>
        /// <exception cref="NotSupportedException">
        /// The scorer has no known prompt format and none was given, or the request has images and the format or the scorer takes none
        /// (<see cref="ISpanScorer.SupportsImages"/>).
        /// </exception>
        public async Task<DecisionResult> DecideAsync(DecisionRequest request, DecisionPromptFormat? format = null, SpanScoringOptions? options = null,
            CancellationToken cancellationToken = default)
        {
            ArgumentNullException.ThrowIfNull(scorer);
            ArgumentNullException.ThrowIfNull(request);
            var f = format ?? scorer.DecisionFormat
                ?? throw new NotSupportedException($"Model '{scorer.Metadata.ModelName}' has no known decision prompt format (its span head type is not joint_schema or endpoint).");
            var prompts = DecisionPrompts.Render(f, request);
            var answers = new DecisionAnswer[request.Questions.Count];
            int tokens = 0;
            foreach (var prompt in prompts)
            {
                var result = request.Images is { Count: > 0 } images
                    ? await scorer.ScoreWithImagesAsync(prompt.Segments, images, options, cancellationToken).ConfigureAwait(false)
                    : await scorer.ScoreAsync(prompt.Segments, options, cancellationToken).ConfigureAwait(false);
                tokens += result.TokenCount;
                for (int k = 0; k < prompt.Questions.Count; k++)
                {
                    int qi = prompt.Questions[k];
                    var scores = Enumerable.Range(0, result.Scores.Count).Where(i => result.OptionQuestions[i] == k).Select(i => result.Scores[i]).ToArray();
                    answers[qi] = DecisionPrompts.Answer(f, request.Questions[qi], prompt.Options[k], scores, scorer.DecisionCalibration);
                }
            }

            return new DecisionResult(answers, tokens);
        }
    }
}
