using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>The non-layer tensors (embedding, final norm, head) of decoder checkpoints that use the plain <c>model.*</c> / <c>lm_head</c> names.</summary>
internal static class HfDecoderGlobalTensors
{
    /// <summary>Maps <c>model.embed_tokens</c>, <c>model.norm</c> and (unless <c>tie_word_embeddings</c>) <c>lm_head</c>; false for any other name.</summary>
    public static bool TryMap(HfConfig c, string name, WeightInfo w, HfWeightCollector collector)
    {
        switch (name)
        {
            case "model.embed_tokens.weight":
                collector.Add(WeightTransforms.Plain(w, "token_embedding.weight"));
                return true;
            case "model.norm.weight":
                collector.Add(WeightTransforms.Plain(w, "output_norm.weight"));
                return true;
            case "lm_head.weight":
                if (!(c.GetBool("tie_word_embeddings") ?? false))
                {
                    collector.Add(WeightTransforms.Plain(w, "lm_head.weight"));
                }

                return true;
            default:
                return false;
        }
    }
}
