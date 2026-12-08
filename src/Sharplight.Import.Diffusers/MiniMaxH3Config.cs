using Sharplight.Models;

namespace Sharplight.Import.Diffusers;

/// <summary>The canonical metadata of a MiniMax H3 transformer (<c>minimax_h3.*</c>), read from its weights.</summary>
internal static class MiniMaxH3Config
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "minimax_h3";

    /// <summary>The metadata prefix.</summary>
    public const string Prefix = Architecture + ".";

    /// <summary>The metadata of a transformer in canonical names.</summary>
    /// <param name="weights">The canonical weights.</param>
    /// <param name="fileName">
    /// The checkpoint's file name. The first / last frame and the reference checkpoints hold the same tensors with the same shapes, so
    /// only the name tells them apart: a name with <c>ref2va</c> is the reference variant, any other the first / last frame variant.
    /// </param>
    /// <param name="rotaryFrequencies">Entries of the checkpoint's <c>rope.inv_freq</c> (rotary frequencies per position axis), or 0 without one.</param>
    public static Dictionary<string, object> FromWeights(IReadOnlyDictionary<string, WeightInfo> weights, string fileName, int rotaryFrequencies)
    {
        const string t = MiniMaxH3Names.TransformerPrefix;
        var patch = weights[t + "video_patch_proj.weight"].Shape;
        var queryKeyValue = weights[t + "blocks.0.attn.qkv_proj.weight"].Shape;
        int headDim = (int)weights[t + "blocks.0.attn.q_norm.weight"].Shape[0].Fixed;
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal);
        string p = Prefix + "transformer.";
        metadata[p + "hidden_size"] = (int)patch[0].Fixed;
        metadata[p + "latent_channels"] = (int)(patch[1].Fixed / 4);
        metadata[p + "audio_channels"] = (int)weights[t + "audio_patch_proj.weight"].Shape[1].Fixed;
        metadata[p + "text_dim"] = (int)weights[t + "condition_proj.weight"].Shape[1].Fixed;
        metadata[p + "layer_count"] = Blocks(weights, t + "blocks.");
        metadata[p + "refiner_layer_count"] = Blocks(weights, t + "token_refiner.blocks.");
        metadata[p + "head_dim"] = headDim;
        metadata[p + "head_count"] = (int)(queryKeyValue[0].Fixed / 3 / headDim);
        metadata[p + "ffn_dim"] = (int)weights[t + "blocks.0.mlp.fc2.weight"].Shape[1].Fixed;
        metadata[p + "time_embed_dim"] = (int)weights[t + "blocks.0.adaln_proj.linear.weight"].Shape[1].Fixed;
        if (rotaryFrequencies > 0)
        {
            metadata[p + "rope_frequencies"] = rotaryFrequencies;
        }

        if (weights.TryGetValue(t + "adaln_t_table", out var table))
        {
            // Canonical [T, grid] (transposed).
            metadata[p + "curve_grid"] = (int)table.Shape[1].Fixed;
        }
        else
        {
            metadata[p + "freq_dim"] = (int)weights[t + "time_embedder.proj_in.weight"].Shape[1].Fixed;
        }

        metadata[Prefix + "variant"] = fileName.Contains("ref2va", StringComparison.OrdinalIgnoreCase) ? "ref2va" : "fl2va";
        metadata[Prefix + "scheduler.shift"] = 12.0;
        metadata[Prefix + "scheduler.audio_shift"] = 3.0;
        return metadata;
    }

    private static int Blocks(IReadOnlyDictionary<string, WeightInfo> weights, string prefix)
        => weights.Keys.Count(name => name.StartsWith(prefix, StringComparison.Ordinal) && name.EndsWith(".attn.qkv_proj.weight", StringComparison.Ordinal));
}
