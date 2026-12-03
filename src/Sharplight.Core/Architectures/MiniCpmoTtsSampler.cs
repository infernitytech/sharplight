using Sharplight.Llm;

namespace Sharplight.Architectures;

/// <summary>
/// The token choice of <c>MiniCPMTTS.generate</c>: logits / temperature; from the second token on the repetition penalty of
/// <c>CustomRepetitionPenaltyLogitsProcessorRepeat</c> (each code's logit divided, when positive, or multiplied, when negative, by penalty^count, the
/// count over the last <c>window</c> tokens), then transformers' top-p and top-k warpers (both keep at least three codes); the end token masked before the
/// minimum length; a draw from the softmax. The first token is drawn from the plain softmax (the reference skips the processors and warpers for it). A
/// temperature of zero picks the arg max after the penalty (the warpers keep it), which is the reference's choice with its draw replaced by the arg max.
/// </summary>
internal sealed class MiniCpmoTtsSampler
{
    private const int MinKeep = 3;

    private readonly float _temperature;
    private readonly float _topP;
    private readonly int _topK;
    private readonly float _penalty;
    private readonly int _window;
    private readonly Random _random;
    private readonly int[] _counts;
    private readonly int[] _order;
    private readonly float[] _sorted;

    /// <summary>Creates the sampler.</summary>
    /// <param name="sampling">Temperature, top-p, top-k, the repetition penalty, its window and the seed.</param>
    /// <param name="codes">The number of codes (logits per step).</param>
    public MiniCpmoTtsSampler(SamplingOptions sampling, int codes)
    {
        ArgumentNullException.ThrowIfNull(sampling);
        _temperature = sampling.Temperature;
        _topP = sampling.TopP;
        _topK = sampling.TopK;
        _penalty = sampling.RepetitionPenalty;
        _window = sampling.RepetitionWindow;
        _random = sampling.Seed is { } seed ? new Random(unchecked((int)seed)) : new Random();
        _counts = new int[codes];
        _order = new int[codes];
        _sorted = new float[codes];
    }

    /// <summary>The next token.</summary>
    /// <param name="logits">The step's logits (modified in place).</param>
    /// <param name="previous">The tokens generated so far.</param>
    /// <param name="endToken">The end token.</param>
    /// <param name="maskEnd">Whether the end token is masked (before the minimum length).</param>
    public int Next(Span<float> logits, IReadOnlyList<int> previous, int endToken, bool maskEnd)
    {
        bool first = previous.Count == 0;
        if (!first && _penalty != 1f)
        {
            Penalize(logits, previous);
        }

        if (_temperature <= 0f)
        {
            if (maskEnd)
            {
                logits[endToken] = float.NegativeInfinity;
            }

            return Sampler.ArgMax(logits);
        }

        float inverse = 1f / _temperature;
        for (int i = 0; i < logits.Length; i++)
        {
            logits[i] *= inverse;
        }

        if (!first)
        {
            if (_topP < 1f)
            {
                TopP(logits);
            }

            if (_topK > 0)
            {
                TopK(logits);
            }
        }

        if (maskEnd)
        {
            logits[endToken] = float.NegativeInfinity;
        }

        return Draw(logits);
    }

    private void Penalize(Span<float> logits, IReadOnlyList<int> previous)
    {
        Array.Clear(_counts);
        for (int i = Math.Max(0, previous.Count - _window); i < previous.Count; i++)
        {
            _counts[previous[i]]++;
        }

        for (int c = 0; c < logits.Length; c++)
        {
            if (_counts[c] == 0)
            {
                continue;
            }

            float alpha = MathF.Pow(_penalty, _counts[c]);
            logits[c] = logits[c] < 0f ? logits[c] * alpha : logits[c] / alpha;
        }
    }

    // transformers' TopPLogitsWarper: sorted ascending, the codes whose cumulative probability stays at or below 1 - top_p are removed, the top MinKeep never.
    private void TopP(Span<float> logits)
    {
        int n = logits.Length;
        SortAscending(logits);
        float max = _sorted[n - 1];
        double total = 0;
        for (int i = 0; i < n; i++)
        {
            total += Math.Exp(_sorted[i] - max);
        }

        double cumulative = 0;
        for (int i = 0; i < n - MinKeep; i++)
        {
            cumulative += Math.Exp(_sorted[i] - max) / total;
            if (cumulative > 1.0 - _topP)
            {
                break;
            }

            logits[_order[i]] = float.NegativeInfinity;
        }
    }

    // transformers' TopKLogitsWarper: everything below the k-th largest logit is removed (ties at the threshold kept).
    private void TopK(Span<float> logits)
    {
        int k = Math.Min(Math.Max(_topK, MinKeep), logits.Length);
        SortAscending(logits);
        float threshold = _sorted[logits.Length - k];
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] < threshold)
            {
                logits[i] = float.NegativeInfinity;
            }
        }
    }

    private void SortAscending(Span<float> logits)
    {
        logits.CopyTo(_sorted);
        for (int i = 0; i < _order.Length; i++)
        {
            _order[i] = i;
        }

        // Equal logits may come out in either order (as with torch.sort); a tie only decides which of two equal codes the top-p cut removes.
        Array.Sort(_sorted, _order);
    }

    private int Draw(ReadOnlySpan<float> logits)
    {
        float max = float.NegativeInfinity;
        foreach (float v in logits)
        {
            max = MathF.Max(max, v);
        }

        if (float.IsNegativeInfinity(max) || float.IsNaN(max))
        {
            throw new InvalidLogitsException("MiniCPM-o TTS: the step has no finite logit.");
        }

        double total = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            total += Math.Exp(logits[i] - max);
        }

        double target = _random.NextDouble() * total;
        double cumulative = 0;
        int last = -1;
        for (int i = 0; i < logits.Length; i++)
        {
            if (float.IsNegativeInfinity(logits[i]))
            {
                continue;
            }

            last = i;
            cumulative += Math.Exp(logits[i] - max);
            if (cumulative > target)
            {
                return i;
            }
        }

        return last;
    }
}
