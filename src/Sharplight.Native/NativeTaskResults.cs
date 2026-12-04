using Sharplight.Audio;
using Sharplight.Classification;
using Sharplight.Embeddings;

namespace Sharplight.Native;

/// <summary>Writes the result structs of the task functions (#1485), each in one allocation (<see cref="NativeBlock"/>).</summary>
internal static unsafe class NativeTaskResults
{
    /// <summary>A <c>sharplight_embedding_result</c>: the embeddings as one row-major matrix.</summary>
    public static NativeEmbeddingResult* Embedding(TextEmbeddingResult embeddings, TimeSpan total, NativeOutput output)
    {
        int count = embeddings.Embeddings.Count;
        int dimensions = count > 0 ? embeddings.Embeddings[0].Length : 0;
        if (embeddings.Embeddings.Any(row => row.Length != dimensions))
        {
            throw new InvalidOperationException("The model returned embeddings of different lengths in one call.");
        }

        var block = new NativeBlock(output);
        int header = block.Reserve<NativeEmbeddingResult>(1);
        int values = block.ReserveOutput<float>(checked(count * dimensions));
        int tokens = block.Reserve<int>(count);
        block.Allocate();
        var floats = block.At<float>(values);
        for (int i = 0; i < count; i++)
        {
            embeddings.Embeddings[i].Span.CopyTo(new Span<float>(floats + (i * dimensions), dimensions));
        }

        var counts = block.At<int>(tokens);
        for (int i = 0; i < count; i++)
        {
            counts[i] = i < embeddings.TokenCounts.Count ? embeddings.TokenCounts[i] : 0;
        }

        var result = block.At<NativeEmbeddingResult>(header);
        *result = new NativeEmbeddingResult
        {
            StructSize = (uint)sizeof(NativeEmbeddingResult),
            Dimensions = (uint)dimensions,
            Count = (nuint)count,
            TotalTokens = (ulong)Math.Max(0, embeddings.TotalTokens),
            TotalMs = total.TotalMilliseconds,
            Embeddings = floats,
            TokenCounts = counts,
        };
        return result;
    }

    /// <summary>
    /// A <c>sharplight_embedding_result</c> the engine writes itself (#1531): the matrix of <paramref name="count"/> x <paramref name="dimensions"/>
    /// values is reserved (in the result or the host's output buffer) before the model runs, and <paramref name="embed"/> fills it in place
    /// (<c>ITextEmbedder.EmbedIntoAsync</c>), so the values are never copied. <paramref name="embed"/> returns the token count per text.
    /// </summary>
    public static NativeEmbeddingResult* EmbeddingInto(int count, int dimensions, Func<Memory<float>, IReadOnlyList<int>> embed, long started, NativeOutput output)
    {
        int length = checked(count * dimensions);
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeEmbeddingResult>(1);
        int values = block.ReserveOutput<float>(length);
        int tokens = block.Reserve<int>(count);
        block.Allocate();
        try
        {
            var floats = block.At<float>(values);
            using var memory = new NativeMemoryManager<float>(floats, length);
            var tokenCounts = embed(memory.Memory);
            var counts = block.At<int>(tokens);
            long total = 0;
            for (int i = 0; i < count; i++)
            {
                counts[i] = i < tokenCounts.Count ? tokenCounts[i] : 0;
                total += counts[i];
            }

            var result = block.At<NativeEmbeddingResult>(header);
            *result = new NativeEmbeddingResult
            {
                StructSize = (uint)sizeof(NativeEmbeddingResult),
                Dimensions = (uint)dimensions,
                Count = (nuint)count,
                TotalTokens = (ulong)total,
                TotalMs = System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds,
                Embeddings = floats,
                TokenCounts = counts,
            };
            return result;
        }
        catch
        {
            block.Free();
            throw;
        }
    }

    /// <summary>A <c>sharplight_rerank_result</c>, in document order.</summary>
    public static NativeRerankResult* Rerank(TextRerankingResult ranking, TimeSpan total)
    {
        int count = ranking.Scores.Count;
        var block = new NativeBlock();
        int header = block.Reserve<NativeRerankResult>(1);
        int scores = block.Reserve<float>(count);
        int logits = block.Reserve<float>(count);
        int tokens = block.Reserve<int>(count);
        block.Allocate();
        var scoreValues = block.At<float>(scores);
        var logitValues = block.At<float>(logits);
        var tokenValues = block.At<int>(tokens);
        for (int i = 0; i < count; i++)
        {
            scoreValues[i] = ranking.Scores[i];
            logitValues[i] = i < ranking.Logits.Count ? ranking.Logits[i] : 0f;
            tokenValues[i] = i < ranking.TokenCounts.Count ? ranking.TokenCounts[i] : 0;
        }

        var result = block.At<NativeRerankResult>(header);
        *result = new NativeRerankResult
        {
            StructSize = (uint)sizeof(NativeRerankResult),
            Count = (nuint)count,
            TotalTokens = (ulong)Math.Max(0, ranking.TotalTokens),
            TotalMs = total.TotalMilliseconds,
            Scores = scoreValues,
            Logits = logitValues,
            TokenCounts = tokenValues,
        };
        return result;
    }

    /// <summary>A <c>sharplight_classification_result</c>: one entry per text, its labels best first.</summary>
    public static NativeClassificationResult* Classification(IReadOnlyList<TextClassificationResult> texts, TimeSpan total)
    {
        var block = new NativeBlock();
        int header = block.Reserve<NativeClassificationResult>(1);
        int entries = block.Reserve<NativeTextClassification>(texts.Count);
        var labels = new int[texts.Count];
        for (int i = 0; i < texts.Count; i++)
        {
            labels[i] = block.Reserve<NativeLabelScore>(texts[i].Predictions.Count);
        }

        var names = texts.Select(text => text.Predictions.Select(prediction => block.Reserve(prediction.Label)).ToArray()).ToArray();
        block.Allocate();
        var first = block.At<NativeTextClassification>(entries);
        for (int i = 0; i < texts.Count; i++)
        {
            var predictions = texts[i].Predictions;
            var scores = block.At<NativeLabelScore>(labels[i]);
            for (int j = 0; j < predictions.Count; j++)
            {
                scores[j] = new NativeLabelScore
                {
                    StructSize = (uint)sizeof(NativeLabelScore),
                    Index = predictions[j].Index,
                    Score = predictions[j].Score,
                    Logit = predictions[j].Logit,
                    Label = block.Put(names[i][j], predictions[j].Label),
                };
            }

            first[i] = new NativeTextClassification
            {
                StructSize = (uint)sizeof(NativeTextClassification),
                LabelSize = (uint)sizeof(NativeLabelScore),
                LabelCount = (nuint)predictions.Count,
                Labels = scores,
                TokenCount = texts[i].TokenCount,
            };
        }

        var result = block.At<NativeClassificationResult>(header);
        *result = new NativeClassificationResult
        {
            StructSize = (uint)sizeof(NativeClassificationResult),
            TextSize = (uint)sizeof(NativeTextClassification),
            TextCount = (nuint)texts.Count,
            TotalMs = total.TotalMilliseconds,
            Texts = first,
        };
        return result;
    }

    /// <summary>
    /// A <c>sharplight_speech_result</c> of <paramref name="pieces"/> one after the other, each already in <paramref name="sampleRate"/> Hz and
    /// <paramref name="channels"/> channels: copied straight into the result (or the host's output buffer, #1518), no concatenated array.
    /// </summary>
    public static NativeSpeechResult* Speech(IReadOnlyList<AudioBuffer> pieces, int sampleRate, int channels, string? voice, TimeSpan total,
        NativeOutput output)
    {
        long length = 0;
        foreach (var piece in pieces)
        {
            if (piece.SampleRate != sampleRate || piece.Channels != channels)
            {
                throw new InvalidOperationException($"A piece of {piece.SampleRate} Hz / {piece.Channels} channels in a {sampleRate} Hz / {channels} channel result.");
            }

            length += piece.Samples.Length;
        }

        var block = new NativeBlock(output);
        int header = block.Reserve<NativeSpeechResult>(1);
        int samples = block.ReserveOutput<float>(checked((int)length));
        int name = block.Reserve(voice);
        block.Allocate();
        var values = block.At<float>(samples);
        long at = 0;
        foreach (var piece in pieces)
        {
            piece.Samples.Span.CopyTo(new Span<float>(values + at, piece.Samples.Length));
            at += piece.Samples.Length;
        }

        long frames = length / channels;
        var result = block.At<NativeSpeechResult>(header);
        *result = new NativeSpeechResult
        {
            StructSize = (uint)sizeof(NativeSpeechResult),
            Channels = (uint)channels,
            Frames = (nuint)frames,
            DurationMs = 1000.0 * frames / sampleRate,
            TotalMs = total.TotalMilliseconds,
            Voice = block.Put(name, voice),
            Samples = values,
            SampleRate = (uint)sampleRate,
        };
        return result;
    }
}
