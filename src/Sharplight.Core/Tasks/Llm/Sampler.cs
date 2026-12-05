using Sharplight.Graph;

namespace Sharplight.Llm;

/// <summary>
/// CPU-side token sampler over a logits vector: logit bias, repetition / presence / frequency penalties, temperature, top-K, min-P and
/// top-P. Keeps the recent token history for the repetition penalty and counts the tokens it sampled for the presence and frequency
/// penalties. Not thread-safe.
/// </summary>
public sealed class Sampler
{
    private readonly SamplingOptions _o;
    private readonly Random _rng;
    private readonly uint _deviceSeed;
    private readonly List<int> _history = [];
    private readonly Dictionary<int, int> _sampled = [];
    private (int Id, float Logit)[] _cand = [];
    private float[] _probs = [];   // reused per token (#1512): up to the vocabulary size, so no per-step array

    /// <summary>Creates a sampler; a <see cref="SamplingOptions.Seed"/> makes its choices reproducible.</summary>
    public Sampler(SamplingOptions options)
    {
        _o = options;
        _rng = Tasks.Seeds.CreateRandom(options.Seed);
        _deviceSeed = unchecked((uint)(options.Seed is { } seed ? Tasks.Seeds.ToInt32(seed) : Random.Shared.Next()));
    }

    /// <summary>Records a prompt or sampled token for the repetition penalty.</summary>
    public void Accept(int token)
    {
        _history.Add(token);
        if (_history.Count > Math.Max(1, _o.RepetitionWindow))
        {
            _history.RemoveAt(0);
        }
    }

    /// <summary>
    /// The device sampling row for the <paramref name="counter"/>-th sampled token, or null when the options need the CPU path
    /// (repetition penalty, or a top-p cut without a top-k of at most <see cref="SamplingHead.MaxNucleusCandidates"/>: this sampler
    /// then sorts the whole vocabulary).
    /// </summary>
    internal SamplingRow? DeviceRow(int counter)
    {
        if (AdjustsLogits)
        {
            return null;
        }

        if (_o.Temperature <= 0)
        {
            return SamplingRow.Greedy();
        }

        bool nucleus = _o.TopP < 1;
        if (nucleus && (_o.TopP <= 0 || _o.TopK <= 0 || _o.TopK > SamplingHead.MaxNucleusCandidates))
        {
            return null;
        }

        return new SamplingRow
        {
            Temperature = _o.Temperature,
            TopK = _o.TopK,
            TopP = _o.TopP,
            MinP = _o.MinP,
            Seed = _deviceSeed,
            Counter = unchecked((uint)counter),
        };
    }

    /// <summary>Chooses the next token id from <paramref name="logits"/> (one value per vocabulary entry); NaN entries are never chosen.</summary>
    /// <exception cref="InvalidLogitsException">No entry has a finite value.</exception>
    public int Sample(ReadOnlySpan<float> logits)
    {
        int token = Choose(logits);
        if (_o.PresencePenalty != 0 || _o.FrequencyPenalty != 0)
        {
            _sampled[token] = _sampled.GetValueOrDefault(token) + 1;
        }

        return token;
    }

    /// <summary>True when the options change logits before sampling (bias or penalties), which the device sampling row cannot do.</summary>
    private bool AdjustsLogits => _o.RepetitionPenalty != 1f || _o.PresencePenalty != 0 || _o.FrequencyPenalty != 0 || _o.LogitBias is { Count: > 0 };

    private int Choose(ReadOnlySpan<float> logits)
    {
        int n = logits.Length;
        if (_o.Temperature <= 0 && !AdjustsLogits)
        {
            int greedy = Serving.LogitsMath.ArgMax(logits);
            Serving.LogitsMath.RequireFinite(logits[greedy]);
            return greedy;
        }

        if (_cand.Length < n)
        {
            _cand = new (int, float)[n];
        }

        for (int i = 0; i < n; i++)
        {
            _cand[i] = (i, float.IsNaN(logits[i]) ? float.NegativeInfinity : logits[i]);
        }

        if (_o.RepetitionPenalty != 1f)
        {
            foreach (var t in _history.Distinct())
            {
                var l = _cand[t].Logit;
                _cand[t].Logit = l > 0 ? l / _o.RepetitionPenalty : l * _o.RepetitionPenalty;
            }
        }

        foreach (var (t, count) in _sampled)
        {
            _cand[t].Logit -= _o.PresencePenalty + _o.FrequencyPenalty * count;
        }

        if (_o.LogitBias is { } bias)
        {
            foreach (var (t, b) in bias)
            {
                if ((uint)t < (uint)n)
                {
                    _cand[t].Logit += b;
                }
            }
        }

        if (_o.Temperature <= 0)
        {
            int best = 0;
            for (int i = 1; i < n; i++)
            {
                if (_cand[i].Logit > _cand[best].Logit)
                {
                    best = i;
                }
            }

            Serving.LogitsMath.RequireFinite(_cand[best].Logit);
            return best;
        }

        // top-k via partial sort
        int k = _o.TopK > 0 ? Math.Min(_o.TopK, n) : n;
        var span = _cand.AsSpan(0, n);
        if (k < n)
        {
            span.Sort((a, b) => b.Logit.CompareTo(a.Logit));
            span = span[..k];
        }
        else
        {
            span.Sort((a, b) => b.Logit.CompareTo(a.Logit));
        }

        float max = span[0].Logit;
        Serving.LogitsMath.RequireFinite(max);
        if (_probs.Length < span.Length)
        {
            _probs = new float[span.Length];
        }

        var probs = _probs.AsSpan(0, span.Length);
        double sum = 0;
        for (int i = 0; i < span.Length; i++)
        {
            probs[i] = MathF.Exp((span[i].Logit - max) / _o.Temperature);
            sum += probs[i];
        }

        for (int i = 0; i < probs.Length; i++)
        {
            probs[i] = (float)(probs[i] / sum);
        }

        int cut = probs.Length;
        if (_o.MinP > 0)
        {
            for (int i = 0; i < probs.Length; i++)
            {
                if (probs[i] < _o.MinP * probs[0])
                {
                    cut = Math.Max(1, i);
                    break;
                }
            }
        }

        if (_o.TopP < 1)
        {
            double acc = 0;
            for (int i = 0; i < cut; i++)
            {
                acc += probs[i];
                if (acc >= _o.TopP)
                {
                    cut = i + 1;
                    break;
                }
            }
        }
        double total = 0;
        for (int i = 0; i < cut; i++)
        {
            total += probs[i];
        }

        double r = _rng.NextDouble() * total;
        for (int i = 0; i < cut; i++)
        {
            r -= probs[i];
            if (r <= 0)
            {
                return span[i].Id;
            }
        }

        return span[cut - 1].Id;
    }

    /// <summary>Index of the largest value (the first on ties).</summary>
    public static int ArgMax(ReadOnlySpan<float> logits)
    {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > bv)
            {
                bv = logits[i];
                best = i;
            }
        }

        return best;
    }
}
