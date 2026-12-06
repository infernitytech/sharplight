using System.Diagnostics;
using Sharplight.Llm.Structured;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Serving;

/// <summary>Per-request sampling and reporting shared by the engines: masks, constrained sampling, token texts and timings.</summary>
internal static class SequenceSampling
{
    /// <summary>Applies the request's masks (minimum length, constraint) to <paramref name="logits"/> in place and samples.</summary>
    internal static int Sample(EngineSequence s, Span<float> logits, int vocab, HashSet<int> eog)
    {
        if (s.Request.Logprobs)
        {
            // Log-probabilities are reported from the model's distribution, before masks and penalties.
            s.RawLogits ??= new float[logits.Length];
            logits.CopyTo(s.RawLogits);
        }

        if (s.Generated < s.Request.MinTokens)
        {
            MaskStopTokens(s, logits, eog);
        }

        if (s.Matcher is { } matcher)
        {
            var mask = s.Mask ??= new TokenMask(vocab);
            matcher.FillAllowed(mask);
            if (s.Request.StopAtEog)
            {
                foreach (int id in eog)
                {
                    if (matcher.IsComplete)
                    {
                        mask.Allow(id);
                    }
                    else
                    {
                        mask.Disallow(id);
                    }
                }
            }

            if (mask.Count() == 0)
            {
                throw new InvalidOperationException("The output constraint allows no token here (the grammar cannot be continued with this vocabulary).");
            }

            mask.Apply(logits);
            int constrained = s.Sampler.Sample(logits);
            // Before the stop check of Commit: a token the constraint forbids (an end token above all) must fail, never end the answer.
            return mask.IsAllowed(constrained)
                ? constrained
                : throw new InvalidLogitsException($"Sampling chose token {constrained}, which the output constraint does not allow here: the step's logits are unusable.");
        }

        return s.Sampler.Sample(logits);
    }

    /// <summary>Makes the tokens that would end <paramref name="s"/> unselectable (<see cref="GenerationRequestBase.MinTokens"/>).</summary>
    internal static void MaskStopTokens(EngineSequence s, Span<float> logits, HashSet<int> eog)
    {
        foreach (int id in s.StopIds)
        {
            if ((uint)id < (uint)logits.Length)
            {
                logits[id] = float.NegativeInfinity;
            }
        }

        if (!s.Request.StopAtEog)
        {
            return;
        }

        foreach (int id in eog)
        {
            if ((uint)id < (uint)logits.Length)
            {
                logits[id] = float.NegativeInfinity;
            }
        }
    }

    /// <summary>
    /// A token's own text as it continues the stream (" Paris"), not <c>Decode([id])</c>, which drops a ▁ token's space as the text's
    /// dummy prefix (#524). Bytes of an incomplete UTF-8 character render as U+FFFD.
    /// </summary>
    internal static string TokenText(ITokenizer tokenizer, int id) => System.Text.Encoding.UTF8.GetString(tokenizer.TokenBytes(id));

    /// <summary>The timings of a request finishing at <paramref name="now"/>; phases it never reached are zero.</summary>
    internal static GenerationTimings Timings(EngineSequence s, long now)
    {
        long admitted = s.AdmitTicks != 0 ? s.AdmitTicks : now;
        long first = s.FirstTokenTicks != 0 ? s.FirstTokenTicks : now;
        return new GenerationTimings(
            Stopwatch.GetElapsedTime(s.SubmitTicks, admitted),
            Stopwatch.GetElapsedTime(admitted, first),
            s.FirstTokenTicks != 0 ? Stopwatch.GetElapsedTime(first, now) : TimeSpan.Zero,
            Stopwatch.GetElapsedTime(s.SubmitTicks, now),
            s.DraftTokens,
            s.AcceptedDraftTokens);
    }
}
