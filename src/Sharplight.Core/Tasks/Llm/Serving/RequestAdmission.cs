namespace Sharplight.Llm.Serving;

/// <summary>
/// The checks every engine runs when a request is submitted (shared by the sequential and the batching engine): the prompt against the decoder's
/// vocabulary and context, the reasoning effort's steering factor, the media layout and a diffusion request's span. A refused request throws
/// <see cref="EngineException"/> (code <c>invalid_request</c>) or <see cref="PromptTooLongException"/>.
/// </summary>
internal static class RequestAdmission
{
    private static readonly TextDiffusionOptions DefaultDiffusion = new();

    /// <summary>The prompt is not empty, its tokens are in the vocabulary, it leaves room for a generated token, and a hidden-state sink can be served.</summary>
    /// <param name="request">The request.</param>
    /// <param name="decoder">The decoder that runs it.</param>
    /// <param name="contextLength">The context a sequence may fill.</param>
    /// <param name="diffusion">Whether the decoder denoises (masked diffusion).</param>
    internal static void CheckPrompt(GenerationRequest request, IBatchDecoder decoder, int contextLength, bool diffusion)
    {
        int n = request.PromptTokens.Length;
        if (n == 0)
        {
            throw new EngineException("The prompt is empty.", "invalid_request");
        }

        int vocabulary = Math.Min(decoder.VocabSize, decoder.EmbeddingRows);
        foreach (var t in request.PromptTokens.Span)
        {
            if ((uint)t >= (uint)vocabulary)
            {
                throw new EngineException($"Token id {t} is outside the vocabulary of {vocabulary} tokens.", "invalid_request");
            }
        }

        if (n >= contextLength)
        {
            throw new PromptTooLongException(n, contextLength - 1);
        }

        if (request.HiddenStates is not null && (decoder.HiddenSize == 0 || diffusion))
        {
            throw new EngineException("This model's decoder does not expose hidden states, which the request needs (a spoken answer in the model's own voice).", "invalid_request");
        }
    }

    /// <summary>The steering factor of the request's reasoning effort; null for a decoder that does not steer.</summary>
    /// <exception cref="EngineException">The model does not know the effort (code <c>invalid_request</c>).</exception>
    internal static float? SteeringScale(GenerationRequest request, IBatchDecoder decoder)
    {
        if (decoder.ReasoningEfforts is not { } efforts)
        {
            return null;
        }

        if (!efforts.TryGetScale(request.ReasoningEffort, out float scale))
        {
            throw new EngineException($"Unknown reasoning effort '{request.ReasoningEffort}'; this model takes {string.Join(", ", efforts.Names)}.", "invalid_request");
        }

        return scale;
    }

    /// <summary>
    /// The layout of a request with media rows, prompt positions or media weights (validated against the decoder), or null for a plain
    /// token prompt.
    /// </summary>
    /// <exception cref="EngineException">The request's media or positions do not fit the prompt or the decoder (code <c>invalid_request</c>).</exception>
    internal static PromptLayout? MediaLayout(GenerationRequest request, IBatchDecoder decoder, int budget)
    {
        if (request.PromptMedia.Count == 0 && request.PromptPositions.IsEmpty && request.PromptMediaWeights.IsEmpty && request.PromptLookahead.IsEmpty)
        {
            return null;
        }

        int n = request.PromptTokens.Length;
        string? error = null;
        int end = 0;
        foreach (var m in request.PromptMedia.OrderBy(m => m.Start))
        {
            if (m.Content is null || m.Start < end || m.End > n)
            {
                error = "Prompt media must lie inside the prompt without overlapping.";
                break;
            }

            if (m.Content.Encoder.EmbeddingWidth != decoder.EmbeddingWidth)
            {
                error = decoder.EmbeddingWidth == 0
                    ? "This model is served without image or audio input."
                    : $"Media rows of width {m.Content.Encoder.EmbeddingWidth} do not fit the model's embedding rows of width {decoder.EmbeddingWidth}.";
                break;
            }

            end = m.End;
        }

        if (error is null && request.PromptPositions is { IsEmpty: false } positions && positions.Length != n * decoder.PositionAxes)
        {
            error = $"The prompt positions hold {positions.Length} values; the model takes {decoder.PositionAxes} per prompt token ({n * decoder.PositionAxes}).";
        }

        if (error is null && request.PromptMediaWeights is { IsEmpty: false } weights && weights.Length != n)
        {
            error = $"The prompt media weights hold {weights.Length} flags for {n} prompt tokens.";
        }

        if (error is null && request.PromptLookahead is { IsEmpty: false } lookahead && lookahead.Length != n)
        {
            error = $"The prompt lookahead holds {lookahead.Length} entries for {n} prompt tokens.";
        }

        if (error is not null)
        {
            throw new EngineException(error, "invalid_request");
        }

        var layout = new PromptLayout(request, decoder.PositionAxes, decoder.TextPositionAxes);
        if (!request.PromptLookahead.IsEmpty && decoder.BidirectionalMediaRows && layout.BidirectionalSpans.FirstOrDefault(b => b.End - b.Start > budget) is { End: > 0 } big)
        {
            // Every row of a block needs the K/V of all its rows in every layer: the whole block goes into one step.
            throw new EngineException(
                $"The prompt's bidirectional block of {big.End - big.Start} rows does not fit a step of {budget} rows; load the model with a larger MaxBatchTokens.",
                "invalid_request");
        }

        return layout;
    }

    /// <summary>
    /// The span a diffusion request generates: <paramref name="maxTokens"/> (already capped by the context), rounded down to whole blocks.
    /// </summary>
    /// <exception cref="EngineException">The request has an output constraint or its schedule does not fit the span (code <c>invalid_request</c>).</exception>
    internal static int DiffusionSpan(GenerationRequest request, int maxTokens)
    {
        var d = request.TextDiffusion ?? DefaultDiffusion;
        int span = d.BlockLength > 0 ? maxTokens / d.BlockLength * d.BlockLength : maxTokens;
        string? error = request.Constraint is not null
            ? "Output constraints are not supported for masked-diffusion models."
            : !DiffusionSequence.FitsSchedule(span, d)
                ? $"The diffusion schedule (steps {d.Steps}, block length {d.BlockLength}) does not fit a span of {span} tokens: the span must be a "
                    + "multiple of the block length and the steps a multiple of the block count."
                : null;
        if (error is not null)
        {
            throw new EngineException(error, "invalid_request");
        }

        return span;
    }
}
