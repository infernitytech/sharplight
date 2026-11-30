using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The output of <see cref="WellKnown.SparseEmbedGraph"/> (SPLADE) for the encoder graphs (<see cref="EncoderAdapter"/>, and the bidirectional
/// decoder family such as ModernBERT): the masked-LM head on every row — <c>mlm_head.dense.{weight,bias}</c>,
/// <see cref="CanonicalKeys.SparseHeadActivation"/>, the norm <c>mlm_head.norm</c>, the vocabulary projection <c>mlm_head.decoder.weight</c>
/// [V, H] (else the tied <c>token_embedding.weight</c>) plus <c>mlm_head.decoder.bias</c> — then, optionally shifted and scaled
/// (<see cref="CanonicalKeys.SparseLogitShift"/>, <see cref="CanonicalKeys.SparseLogitScale"/>), max over each sequence's rows and the
/// <see cref="CanonicalKeys.SparseActivation"/> (relu and log1p are monotonic, so pooling first is exact). With
/// <see cref="CanonicalKeys.SparsePositionTopK"/> = k the graph stops at each row's k largest logits ([T, 2k]: values, then indices) and the
/// embedder applies the rest, because the per-row cut does not commute with the pooling.
/// </summary>
internal static class SparseHead
{
    /// <summary>Whether <paramref name="src"/> is a sparse model (its <see cref="CanonicalKeys.SparseActivation"/> is set).</summary>
    public static bool IsPresent(ModelSource src) => src.Get<string?>(CanonicalKeys.SparseActivation, null) is not null;

    /// <summary>How many log(1 + x) steps follow the relu for <paramref name="activation"/>.</summary>
    /// <exception cref="NotSupportedException">The activation is not known.</exception>
    public static int LogSteps(string activation) => activation switch
    {
        "log1p_relu" => 1,
        "log1p_log1p_relu" => 2,
        _ => throw new NotSupportedException($"Unknown {CanonicalKeys.SparseActivation} '{activation}' (log1p_relu, log1p_log1p_relu)."),
    };

    /// <summary>Emits <see cref="WellKnown.SparseEmbeddingsOutput"/> from the final hidden rows.</summary>
    /// <param name="b">The graph being built.</param>
    /// <param name="src">The model source (sparse keys).</param>
    /// <param name="hidden">The final hidden rows [T, H] (after the trunk's output norm, if any).</param>
    /// <param name="spans">The packed sequence spans.</param>
    /// <param name="defaultActivation">The head activation when the model names none (the trunk's MLP activation).</param>
    /// <param name="norm">Applies the norm with the given weight prefix (<c>.weight</c> / <c>.bias</c> appended by the caller's convention).</param>
    /// <exception cref="InvalidDataException">The masked-LM head is missing.</exception>
    public static void Output(GraphBuilder b, ModelSource src, Value hidden, Value spans, string defaultActivation, Func<Value, string, Value> norm)
    {
        if (!b.HasWeight("mlm_head.dense.weight"))
        {
            throw new InvalidDataException($"{src.Architecture}: {CanonicalKeys.SparseActivation} is set but the model has no masked-LM head (mlm_head.*).");
        }

        string activation = src.Get<string?>(CanonicalKeys.SparseActivation, null)!;
        int logs = LogSteps(activation);
        var h = norm(TowerBlocks.Activation(b, b.Linear(hidden, "mlm_head.dense.weight", "mlm_head.dense.bias"), src.Get(CanonicalKeys.SparseHeadActivation, defaultActivation)), "mlm_head.norm");
        string decoder = b.HasWeight("mlm_head.decoder.weight") ? "mlm_head.decoder.weight" : "token_embedding.weight";
        var logits = b.Linear(h, decoder, "mlm_head.decoder.bias", "mlm_logits");
        int topK = src.Get(CanonicalKeys.SparsePositionTopK, 0);
        if (topK > 0)
        {
            // Each row's k best logits; the activation is monotonic, so they are the k best weights.
            var top = b.Emit("TopK", [logits], Attributes.From(("k", (long)topK)), "mlm_topk");
            b.Output(WellKnown.SparseEmbeddingsOutput, b.Concat(1, top[0], b.Emit1("Cast", [top[1]], Attributes.From(("type", "f32")))));
            return;
        }

        float shift = src.Get(CanonicalKeys.SparseLogitShift, 0f);
        float sigma = src.Get(CanonicalKeys.SparseLogitScale, 1f);
        var pooled = b.Emit1("SequencePool", [logits, spans], Attributes.From(("mode", "max")), "mlm_max");
        if (shift != 0 || sigma != 1)
        {
            pooled = b.Scale(pooled, 1 / sigma, -shift / sigma);
        }

        pooled = b.Unary("Relu", pooled);
        for (int i = 0; i < logs; i++)
        {
            pooled = b.Unary("Log", b.Emit1("Scale", [pooled], Attributes.From(("scale", 1f), ("bias", 1f))));
        }

        b.Output(WellKnown.SparseEmbeddingsOutput, pooled);
    }
}
