using System.Text;
using Sharplight.Classification;
using Sharplight.Embeddings;
using Sharplight.Scoring;
using Sharplight.TimeSeries;

namespace Sharplight.Native;

/// <summary>Writes the result structs of the text and retrieval task functions (#1490), each in one allocation (<see cref="NativeBlock"/>).</summary>
internal static unsafe class NativeTextTaskResults
{
    /// <summary>A <c>sharplight_multi_vector_result</c>: every text's rows in one matrix, with row offsets.</summary>
    public static NativeMultiVectorResult* MultiVector(MultiVectorEmbeddingResult embeddings, int modelDimensions, TimeSpan total, NativeOutput output)
    {
        int count = embeddings.Embeddings.Count;
        int dimensions = count > 0 ? embeddings.Embeddings[0].Dimensions : modelDimensions;
        if (embeddings.Embeddings.Any(text => text.Dimensions != dimensions))
        {
            throw new InvalidOperationException("The model returned vectors of different lengths in one call.");
        }

        int rows = embeddings.Embeddings.Sum(text => text.Count);
        bool ids = embeddings.Embeddings.Any(text => text.TokenIds.Count > 0);
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeMultiVectorResult>(1);
        int offsets = block.Reserve<nuint>(count + 1);
        int values = block.ReserveOutput<float>(checked(rows * dimensions));
        int tokenIds = ids ? block.Reserve<int>(rows) : -1;
        int tokens = block.Reserve<int>(count);
        block.Allocate();
        var offsetValues = block.At<nuint>(offsets);
        var floats = block.At<float>(values);
        var idValues = block.At<int>(tokenIds);
        var counts = block.At<int>(tokens);
        int row = 0;
        for (int i = 0; i < count; i++)
        {
            var text = embeddings.Embeddings[i];
            offsetValues[i] = (nuint)row;
            text.Values.Span.CopyTo(new Span<float>(floats + ((long)row * dimensions), text.Values.Length));
            if (idValues != null)
            {
                for (int r = 0; r < text.Count; r++)
                {
                    idValues[row + r] = r < text.TokenIds.Count ? text.TokenIds[r] : -1;
                }
            }

            counts[i] = i < embeddings.TokenCounts.Count ? embeddings.TokenCounts[i] : 0;
            row += text.Count;
        }

        offsetValues[count] = (nuint)row;
        var result = block.At<NativeMultiVectorResult>(header);
        *result = new NativeMultiVectorResult
        {
            StructSize = (uint)sizeof(NativeMultiVectorResult),
            Dimensions = (uint)dimensions,
            Count = (nuint)count,
            TotalTokens = (ulong)Math.Max(0, embeddings.TotalTokens),
            TotalMs = total.TotalMilliseconds,
            Offsets = offsetValues,
            Vectors = floats,
            TokenIds = idValues,
            TokenCounts = counts,
        };
        return result;
    }

    /// <summary>A <c>sharplight_sparse_embedding_result</c>: every text's entries in one pair of arrays, with entry offsets.</summary>
    public static NativeSparseEmbeddingResult* Sparse(SparseEmbeddingResult embeddings, int vocabularySize, TimeSpan total)
    {
        int count = embeddings.Embeddings.Count;
        int entries = embeddings.Embeddings.Sum(vector => vector.Count);
        var block = new NativeBlock();
        int header = block.Reserve<NativeSparseEmbeddingResult>(1);
        int offsets = block.Reserve<nuint>(count + 1);
        int indices = block.Reserve<int>(entries);
        int weights = block.Reserve<float>(entries);
        int tokens = block.Reserve<int>(count);
        block.Allocate();
        var offsetValues = block.At<nuint>(offsets);
        var indexValues = block.At<int>(indices);
        var weightValues = block.At<float>(weights);
        var counts = block.At<int>(tokens);
        int entry = 0;
        for (int i = 0; i < count; i++)
        {
            var vector = embeddings.Embeddings[i];
            offsetValues[i] = (nuint)entry;
            vector.Indices.Span.CopyTo(new Span<int>(indexValues + entry, vector.Count));
            vector.Values.Span.CopyTo(new Span<float>(weightValues + entry, vector.Count));
            counts[i] = i < embeddings.TokenCounts.Count ? embeddings.TokenCounts[i] : 0;
            entry += vector.Count;
        }

        offsetValues[count] = (nuint)entry;
        var result = block.At<NativeSparseEmbeddingResult>(header);
        *result = new NativeSparseEmbeddingResult
        {
            StructSize = (uint)sizeof(NativeSparseEmbeddingResult),
            VocabularySize = (uint)Math.Max(0, vocabularySize),
            Count = (nuint)count,
            TotalTokens = (ulong)Math.Max(0, embeddings.TotalTokens),
            TotalMs = total.TotalMilliseconds,
            Offsets = offsetValues,
            Indices = indexValues,
            Weights = weightValues,
            TokenCounts = counts,
        };
        return result;
    }

    /// <summary>
    /// A <c>sharplight_entity_result</c>: per input text its entities, their character offsets turned into UTF-8 byte offsets of
    /// <paramref name="inputs"/>.
    /// </summary>
    public static NativeEntityResult* Entities(IReadOnlyList<string> inputs, IReadOnlyList<(IReadOnlyList<TextEntity> Entities, int TokenCount)> texts, TimeSpan total)
    {
        var block = new NativeBlock();
        int header = block.Reserve<NativeEntityResult>(1);
        int entries = block.Reserve<NativeTextEntities>(texts.Count);
        var lists = new int[texts.Count];
        for (int i = 0; i < texts.Count; i++)
        {
            lists[i] = block.Reserve<NativeEntity>(texts[i].Entities.Count);
        }

        var labels = texts.Select(text => text.Entities.Select(entity => block.Reserve(entity.Label)).ToArray()).ToArray();
        var covered = texts.Select(text => text.Entities.Select(entity => block.Reserve(entity.Text)).ToArray()).ToArray();
        block.Allocate();
        var first = block.At<NativeTextEntities>(entries);
        for (int i = 0; i < texts.Count; i++)
        {
            var found = texts[i].Entities;
            var offsets = found.Count > 0 ? ByteOffsets(inputs[i]) : [];
            var items = block.At<NativeEntity>(lists[i]);
            for (int j = 0; j < found.Count; j++)
            {
                var entity = found[j];
                items[j] = new NativeEntity
                {
                    StructSize = (uint)sizeof(NativeEntity),
                    TokenIndex = entity.TokenIndex ?? -1,
                    Start = (nuint)offsets[Math.Clamp(entity.Start, 0, offsets.Length - 1)],
                    End = (nuint)offsets[Math.Clamp(entity.End, 0, offsets.Length - 1)],
                    Score = entity.Score,
                    Label = block.Put(labels[i][j], entity.Label),
                    Text = block.Put(covered[i][j], entity.Text),
                };
            }

            first[i] = new NativeTextEntities
            {
                StructSize = (uint)sizeof(NativeTextEntities),
                EntitySize = (uint)sizeof(NativeEntity),
                EntityCount = (nuint)found.Count,
                Entities = items,
                TokenCount = texts[i].TokenCount,
            };
        }

        var result = block.At<NativeEntityResult>(header);
        *result = new NativeEntityResult
        {
            StructSize = (uint)sizeof(NativeEntityResult),
            TextSize = (uint)sizeof(NativeTextEntities),
            TextCount = (nuint)texts.Count,
            TotalMs = total.TotalMilliseconds,
            Texts = first,
        };
        return result;
    }

    /// <summary>The UTF-8 byte offset of every UTF-16 position of <paramref name="text"/> (length + 1 entries; a surrogate pair's second half maps to its end).</summary>
    internal static long[] ByteOffsets(string text)
    {
        var offsets = new long[text.Length + 1];
        long bytes = 0;
        for (int i = 0; i < text.Length; i++)
        {
            offsets[i] = bytes;
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]))
            {
                bytes += 4;
                offsets[++i] = bytes;
                continue;
            }

            bytes += Encoding.UTF8.GetByteCount(text.AsSpan(i, 1));
        }

        offsets[text.Length] = bytes;
        return offsets;
    }

    /// <summary>A <c>sharplight_span_scoring_result</c>: raw scores, per-question softmax and the best option of every question.</summary>
    public static NativeSpanScoringResult* Spans(SpanScoringResult scored, int questions, TimeSpan total)
    {
        int count = scored.Scores.Count;
        var probabilities = scored.Probabilities();
        var block = new NativeBlock();
        int header = block.Reserve<NativeSpanScoringResult>(1);
        int scores = block.Reserve<float>(count);
        int probabilityOffset = block.Reserve<float>(count);
        int owners = block.Reserve<int>(count);
        int best = block.Reserve<int>(questions);
        block.Allocate();
        var scoreValues = block.At<float>(scores);
        var probabilityValues = block.At<float>(probabilityOffset);
        var ownerValues = block.At<int>(owners);
        var bestValues = block.At<int>(best);
        for (int i = 0; i < count; i++)
        {
            scoreValues[i] = scored.Scores[i];
            probabilityValues[i] = probabilities[i];
            ownerValues[i] = scored.OptionQuestions[i];
        }

        for (int q = 0; q < questions; q++)
        {
            bestValues[q] = scored.Best(q);
        }

        var result = block.At<NativeSpanScoringResult>(header);
        *result = new NativeSpanScoringResult
        {
            StructSize = (uint)sizeof(NativeSpanScoringResult),
            QuestionCount = (uint)questions,
            OptionCount = (nuint)count,
            TotalMs = total.TotalMilliseconds,
            Scores = scoreValues,
            Probabilities = probabilityValues,
            OptionQuestions = ownerValues,
            BestOptions = bestValues,
            TokenCount = scored.TokenCount,
        };
        return result;
    }

    /// <summary>A <c>sharplight_decision_result</c>: one answer per question, values that do not apply to its kind NaN.</summary>
    public static NativeDecisionResult* Decisions(DecisionResult decided, TimeSpan total)
    {
        var answers = decided.Answers;
        var block = new NativeBlock();
        int header = block.Reserve<NativeDecisionResult>(1);
        int entries = block.Reserve<NativeDecisionAnswer>(answers.Count);
        var parts = answers.Select(answer => (
            Id: block.Reserve(answer.Id),
            Choice: block.Reserve(answer.Choice),
            Keys: block.Reserve<nint>(answer.Probabilities.Count),
            Probabilities: block.Reserve<double>(answer.Probabilities.Count),
            KeyTexts: answer.Probabilities.Select(p => block.Reserve(p.Key)).ToArray())).ToArray();
        block.Allocate();
        var first = block.At<NativeDecisionAnswer>(entries);
        for (int i = 0; i < answers.Count; i++)
        {
            var answer = answers[i];
            var keys = block.At<nint>(parts[i].Keys);
            var probabilities = block.At<double>(parts[i].Probabilities);
            for (int k = 0; k < answer.Probabilities.Count; k++)
            {
                keys[k] = (nint)block.Put(parts[i].KeyTexts[k], answer.Probabilities[k].Key);
                probabilities[k] = answer.Probabilities[k].Value;
            }

            first[i] = new NativeDecisionAnswer
            {
                StructSize = (uint)sizeof(NativeDecisionAnswer),
                Kind = answer.Kind switch
                {
                    QuestionKind.Binary => 1u,
                    QuestionKind.Score => 2u,
                    _ => 0u,
                },
                Id = block.Put(parts[i].Id, answer.Id),
                Choice = block.Put(parts[i].Choice, answer.Choice),
                Score = answer.Score ?? double.NaN,
                Confidence = answer.Confidence ?? double.NaN,
                ProbabilityTrue = answer.ProbabilityTrue ?? double.NaN,
                OptionCount = (nuint)answer.Probabilities.Count,
                OptionKeys = (byte**)keys,
                Probabilities = probabilities,
            };
        }

        var result = block.At<NativeDecisionResult>(header);
        *result = new NativeDecisionResult
        {
            StructSize = (uint)sizeof(NativeDecisionResult),
            AnswerSize = (uint)sizeof(NativeDecisionAnswer),
            AnswerCount = (nuint)answers.Count,
            TotalMs = total.TotalMilliseconds,
            Answers = first,
            TokenCount = decided.InputTokens,
        };
        return result;
    }

    /// <summary>A <c>sharplight_forecast_result</c>: one forecast per series.</summary>
    public static NativeForecastResult* Forecasts(IReadOnlyList<TimeSeriesForecast> forecasts, TimeSpan total)
    {
        var block = new NativeBlock();
        int header = block.Reserve<NativeForecastResult>(1);
        int entries = block.Reserve<NativeForecast>(forecasts.Count);
        var parts = forecasts.Select(forecast => (
            Levels: block.Reserve<float>(forecast.QuantileLevels.Count),
            Quantiles: block.Reserve<float>(checked(forecast.QuantileLevels.Count * forecast.Horizon)),
            Mean: block.Reserve<float>(forecast.Horizon))).ToArray();
        block.Allocate();
        var first = block.At<NativeForecast>(entries);
        for (int i = 0; i < forecasts.Count; i++)
        {
            var forecast = forecasts[i];
            int horizon = forecast.Horizon;
            var levels = block.At<float>(parts[i].Levels);
            var quantiles = block.At<float>(parts[i].Quantiles);
            var mean = block.At<float>(parts[i].Mean);
            for (int q = 0; q < forecast.QuantileLevels.Count; q++)
            {
                levels[q] = forecast.QuantileLevels[q];
                var values = forecast.Quantiles[q];
                if (values.Count != horizon)
                {
                    throw new InvalidOperationException($"The model returned {values.Count} values of quantile {forecast.QuantileLevels[q]} for {horizon} steps.");
                }

                for (int t = 0; t < horizon; t++)
                {
                    quantiles[(q * horizon) + t] = values[t];
                }
            }

            for (int t = 0; t < horizon; t++)
            {
                mean[t] = forecast.Mean[t];
            }

            first[i] = new NativeForecast
            {
                StructSize = (uint)sizeof(NativeForecast),
                Horizon = (uint)horizon,
                QuantileCount = (nuint)forecast.QuantileLevels.Count,
                QuantileLevels = levels,
                Quantiles = quantiles,
                Mean = mean,
            };
        }

        var result = block.At<NativeForecastResult>(header);
        *result = new NativeForecastResult
        {
            StructSize = (uint)sizeof(NativeForecastResult),
            ForecastSize = (uint)sizeof(NativeForecast),
            Count = (nuint)forecasts.Count,
            TotalMs = total.TotalMilliseconds,
            Forecasts = first,
        };
        return result;
    }
}
