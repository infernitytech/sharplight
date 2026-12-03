using Sharplight.Import.PyTorch;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// Reads transformer-only CogVideoX checkpoints in one file (single <c>.safetensors</c> or GGUF, any ggml type) under
/// any of the three published namings: diffusers' (<c>transformer_blocks.N.attn1.to_q</c>, as in Kijai's CogVideoX-comfy files), ComfyUI's
/// native ones (<c>blocks.N.q</c>, <c>time_embedding_linear_1</c>) and the original SAT ones (<c>transformer.layers.N.attention.query_key_value</c>,
/// <c>mixins.adaln_layer.adaLN_modulations.N</c>), each also under <c>model.diffusion_model.</c>. They are mapped onto diffusers' names (SAT's
/// fused q / k / v split, its 12-way AdaLN modulation regrouped into <c>norm1</c> / <c>norm2</c> as diffusers' conversion script does). The
/// T5 encoder, tokenizer and VAE come as auxiliary sources (a CogVideoX diffusers folder, merged by the <c>CogVideoXCompanionAdapter</c>).
/// CogVideoX 1.0 and 1.5, text-to-video and image-to-video: the variant follows from the shapes (see <see cref="AddConfig"/>).
/// </summary>
internal static partial class CogVideoXCheckpoint
{
    private const string W = "transformer.";
    private static readonly string[] s_prefixes = ["", "model.diffusion_model.", "diffusion_model.", "transformer."];

    /// <summary>The naming of a file's transformer tensors.</summary>
    private enum Naming
    {
        Diffusers,
        Comfy,
        Sat,
    }

    /// <summary>The prefix of the CogVideoX transformer tensors, or null when the names are not a CogVideoX transformer's.</summary>
    /// <param name="names">The tensor names of the file.</param>
    public static string? TransformerPrefix(IReadOnlyCollection<string> names) => Find(names)?.Prefix;

    private static (string Prefix, Naming Naming)? Find(IReadOnlyCollection<string> names)
    {
        foreach (string prefix in s_prefixes)
        {
            if (names.Contains(prefix + "transformer_blocks.0.norm1.linear.weight") && names.Contains(prefix + "patch_embed.text_proj.weight"))
            {
                return (prefix, Naming.Diffusers);
            }

            if (names.Contains(prefix + "blocks.0.norm1.linear.weight") && names.Contains(prefix + "blocks.0.attn_out.weight")
                && names.Contains(prefix + "patch_embed.text_proj.weight"))
            {
                return (prefix, Naming.Comfy);
            }

            if (names.Contains(prefix + "transformer.layers.0.attention.query_key_value.weight") && names.Contains(prefix + "mixins.patch_embed.text_proj.weight"))
            {
                return (prefix, Naming.Sat);
            }
        }

        return null;
    }

    /// <summary>Opens the file as a transformer-only canonical <c>cogvideox</c> source (configured from the tensor shapes).</summary>
    /// <param name="path">The checkpoint.</param>
    /// <param name="torch">The configured pickle limits for PyTorch files, or <see langword="null"/> for the defaults.</param>
    public static ModelSource Open(string path, TorchCheckpointOptions? torch)
    {
        var tensors = new CheckpointTensors(torch);
        try
        {
            tensors.Add(path);
            var (prefix, naming) = Find([.. tensors.Tensors.Keys]) ?? throw new NotSupportedException($"'{path}' is not a CogVideoX transformer.");
            var weights = new CanonicalWeights();
            WeightInfo? satPositions = null;
            foreach (var (name, weight) in tensors.Tensors)
            {
                if (name.StartsWith(prefix, StringComparison.Ordinal))
                {
                    string local = name[prefix.Length..];
                    if (naming == Naming.Sat && local == "mixins.pos_embed.pos_embedding")
                    {
                        satPositions = weight;
                        continue;
                    }

                    switch (naming)
                    {
                        case Naming.Diffusers:
                            AddDiffusers(local, weight, weights);
                            break;
                        case Naming.Comfy:
                            AddDiffusers(ComfyToDiffusers(local), weight, weights);
                            break;
                        default:
                            AddSat(local, weight, weights);
                            break;
                    }
                }
            }

            // SAT stores the 2B's frozen sinusoidal table and 5b-I2V's learned one under the same name: only image-to-video (twice the
            // output channels in) learns it.
            if (satPositions is not null && weights.Weights.TryGetValue(W + "patch_embed.proj.weight", out var proj) && weights.Weights.TryGetValue(W + "proj_out.weight", out var output)
                && proj.Shape.Rank == 4 && proj.Shape[1].Fixed * proj.Shape[2].Fixed * proj.Shape[3].Fixed == 2 * output.Shape[0].Fixed)
            {
                AddDiffusers("patch_embed.pos_embedding", satPositions, weights);
            }

            var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Name] = Path.GetFileNameWithoutExtension(path),
                [CanonicalKeys.Architecture] = CogVideoXFolder.Architecture,
            };
            AddConfig(metadata, weights.Weights, path);
            return new ModelSource
            {
                Format = CheckpointTensors.IsGguf(path) ? "gguf" : "safetensors",
                Architecture = CogVideoXFolder.Architecture,
                Metadata = metadata,
                Weights = weights.Weights,
                OwnedResources = tensors.Resources,
                Path = path,
            };
        }
        catch
        {
            tensors.DisposeAll();
            throw;
        }
    }

    /// <summary>
    /// The transformer configuration from the tensor shapes: 2-D patch convolution (1.0) or Linear over (C, 2, 2, 2) (1.5, temporal patches),
    /// twice the output channels in for image-to-video, a stored position table (5b-I2V's learned positions), the offset embedding (1.5 I2V);
    /// 64-wide heads, the 2B's sinusoidal positions at width 1920 and RoPE otherwise, the release's sample grid (1.0: 90 × 60 × 49, 1.5:
    /// 170 × 96 × 81), CogVideoX's scheduler (SNR shift 3 for the 2B, 1 for the 5B models) and pipeline defaults. A companion folder whose
    /// transformer has the same layout overrides the head layout, positions, grid, scheduler and defaults with its own configuration.
    /// </summary>
    private static void AddConfig(Dictionary<string, object> metadata, IReadOnlyDictionary<string, WeightInfo> weights, string path)
    {
        var patch = weights.GetValueOrDefault(W + "patch_embed.proj.weight") ?? throw new NotSupportedException($"'{path}' has no CogVideoX patch embedding.");
        int hidden = (int)patch.Shape[0].Fixed;
        int patchSize = 2;
        int temporalPatch = 1;
        int inChannels;
        if (patch.Shape.Rank == 4)
        {
            inChannels = (int)patch.Shape[1].Fixed;
            patchSize = (int)patch.Shape[2].Fixed;
        }
        else if (patch.Shape.Rank == 2)
        {
            // CogVideoX 1.5: a Linear over (C, 2, 2, 2) patches.
            temporalPatch = 2;
            inChannels = (int)(patch.Shape[1].Fixed / (patchSize * patchSize * temporalPatch));
        }
        else
        {
            throw new NotSupportedException($"'{path}': a CogVideoX patch embedding of rank {patch.Shape.Rank}.");
        }

        int outChannels = (int)(weights[W + "proj_out.weight"].Shape[0].Fixed / (patchSize * patchSize * temporalPatch));
        if (inChannels != outChannels && inChannels != 2 * outChannels)
        {
            throw new NotSupportedException($"Not supported: a CogVideoX transformer with {inChannels} input and {outChannels} output channels.");
        }

        int offsetDim = weights.TryGetValue(W + "ofs_embedding.linear_1.weight", out var offset) ? (int)offset.Shape[1].Fixed : 0;
        bool v15 = temporalPatch > 1;
        string t = CogVideoXFolder.Prefix + "transformer.";
        bool rotary = hidden != 1920;
        metadata[t + "latent_channels"] = inChannels;
        metadata[t + "out_channels"] = outChannels;
        metadata[t + "temporal_patch_size"] = temporalPatch;
        metadata[t + "ofs_dim"] = offsetDim;
        metadata[t + "learned_positions"] = weights.ContainsKey(W + "patch_embed.pos_embedding");
        metadata[t + "max_text_length"] = 226;
        metadata[t + "sample_frames"] = v15 ? 81 : 49;
        metadata[t + "head_count"] = hidden / 64;
        metadata[t + "hidden_size"] = hidden;
        metadata[t + "layer_count"] = weights.Keys.Count(k => k.StartsWith(W + "transformer_blocks.", StringComparison.Ordinal)
            && k.EndsWith(".norm1.linear.weight", StringComparison.Ordinal));
        metadata[t + "patch_size"] = patchSize;
        metadata[t + "text_dim"] = (int)weights[W + "patch_embed.text_proj.weight"].Shape[1].Fixed;
        metadata[t + "norm_eps"] = 1e-5f;
        metadata[t + "rotary"] = rotary;
        metadata[t + "sample_width"] = v15 ? 170 : 90;
        metadata[t + "sample_height"] = v15 ? 96 : 60;
        metadata[t + "temporal_compression"] = 4;
        metadata[t + "spatial_interpolation_scale"] = 1.875f;
        metadata[t + "temporal_interpolation_scale"] = 1f;
        CogVideoXFolder.AddScheduler(null, metadata);
        metadata[CogVideoXFolder.Prefix + "scheduler.snr_shift_scale"] = rotary ? 1.0 : 3.0;
        CogVideoXFolder.AddDefaults(metadata, v15 ? 170 : 90, v15 ? 96 : 60, v15 ? 81 : 49, 226, v15 ? 16.0 : 8.0);
    }

    /// <summary>A diffusers-named tensor.</summary>
    private static void AddDiffusers(string name, WeightInfo weight, CanonicalWeights weights)
    {
        if (weight.Type == DataType.F64)
        {
            weights.Add(W + name, CogVideoXFolder.F64ToF32(W + name, weight));
        }
        else if (name == "patch_embed.pos_embedding")
        {
            // The learned position table is added to activations: f32 whatever the file stores (bf16 / f16 single files).
            weights.AddF32(W + name, weight);
        }
        else
        {
            weights.Add(W + name, weight.As(W + name));
        }
    }

    /// <summary>ComfyUI's native CogVideoX names (comfy/ldm/cogvideo) to diffusers'.</summary>
    private static string ComfyToDiffusers(string name)
    {
        if (name.StartsWith("time_embedding_linear_", StringComparison.Ordinal))
        {
            return "time_embedding.linear_" + name["time_embedding_linear_".Length..];
        }

        if (name.StartsWith("ofs_embedding_linear_", StringComparison.Ordinal))
        {
            return "ofs_embedding.linear_" + name["ofs_embedding_linear_".Length..];
        }

        var match = ComfyBlock().Match(name);
        if (!match.Success)
        {
            return name;
        }

        string module = match.Groups[2].Value switch
        {
            "q" => "attn1.to_q",
            "k" => "attn1.to_k",
            "v" => "attn1.to_v",
            "norm_q" => "attn1.norm_q",
            "norm_k" => "attn1.norm_k",
            "attn_out" => "attn1.to_out.0",
            "ff_proj" => "ff.net.0.proj",
            "ff_out" => "ff.net.2",
            string other => other,
        };
        return $"transformer_blocks.{match.Groups[1].Value}.{module}.{match.Groups[3].Value}";
    }

    /// <summary>The original SAT names (as diffusers' <c>convert_cogvideox_to_diffusers.py</c> maps them).</summary>
    private static void AddSat(string name, WeightInfo weight, CanonicalWeights weights)
    {
        if (name.Contains("freqs_sin", StringComparison.Ordinal) || name.Contains("freqs_cos", StringComparison.Ordinal)
            || name.Contains("embed_tokens", StringComparison.Ordinal) || name.Contains("position_embedding", StringComparison.Ordinal)
            || name.StartsWith("mixins.pos_embed.", StringComparison.Ordinal))
        {
            // Rotary tables are computed at build time (the position table is handled in Open).
            return;
        }

        if (SatLayer().Match(name) is { Success: true } layer)
        {
            string block = $"transformer_blocks.{layer.Groups[1].Value}.";
            string kind = layer.Groups[3].Value;
            switch (layer.Groups[2].Value)
            {
                case "attention.query_key_value":
                    long third = weight.Shape[0].Fixed / 3;
                    string[] parts = ["to_q", "to_k", "to_v"];
                    for (int i = 0; i < 3; i++)
                    {
                        string canonical = W + block + $"attn1.{parts[i]}.{kind}";
                        weights.Add(canonical, weight.RowSlice(canonical, i * third, third));
                    }

                    return;
                case "attention.dense":
                    AddDiffusers(block + "attn1.to_out.0." + kind, weight, weights);
                    return;
                case "input_layernorm":
                    AddDiffusers(block + "norm1.norm." + kind, weight, weights);
                    return;
                case "post_attention_layernorm":
                    AddDiffusers(block + "norm2.norm." + kind, weight, weights);
                    return;
                case "mlp.dense_h_to_4h":
                    AddDiffusers(block + "ff.net.0.proj." + kind, weight, weights);
                    return;
                case "mlp.dense_4h_to_h":
                    AddDiffusers(block + "ff.net.2." + kind, weight, weights);
                    return;
            }
        }

        if (SatMixin().Match(name) is { Success: true } mixin)
        {
            string block = $"transformer_blocks.{mixin.Groups[2].Value}.";
            string kind = mixin.Groups[3].Value;
            switch (mixin.Groups[1].Value)
            {
                case "adaLN_modulations":
                    // Twelve chunks: norm1 (video shift, scale, gate), norm2 (video), norm1 (text), norm2 (text); diffusers' norm1 / norm2
                    // take their video then text chunks.
                    long chunk = weight.Shape[0].Fixed / 12;
                    string norm1 = W + block + "norm1.linear." + kind;
                    string norm2 = W + block + "norm2.linear." + kind;
                    weights.Add(norm1, weight.GatherRows(norm1, [(0, 3 * chunk), (6 * chunk, 3 * chunk)]));
                    weights.Add(norm2, weight.GatherRows(norm2, [(3 * chunk, 3 * chunk), (9 * chunk, 3 * chunk)]));
                    return;
                case "query_layernorm_list":
                    AddDiffusers(block + "attn1.norm_q." + kind, weight, weights);
                    return;
                case "key_layernorm_list":
                    AddDiffusers(block + "attn1.norm_k." + kind, weight, weights);
                    return;
            }
        }

        string? renamed = name switch
        {
            _ when name.StartsWith("transformer.final_layernorm.", StringComparison.Ordinal) => "norm_final." + name["transformer.final_layernorm.".Length..],
            _ when name.StartsWith("time_embed.0.", StringComparison.Ordinal) => "time_embedding.linear_1." + name["time_embed.0.".Length..],
            _ when name.StartsWith("time_embed.2.", StringComparison.Ordinal) => "time_embedding.linear_2." + name["time_embed.2.".Length..],
            _ when name.StartsWith("ofs_embed.0.", StringComparison.Ordinal) => "ofs_embedding.linear_1." + name["ofs_embed.0.".Length..],
            _ when name.StartsWith("ofs_embed.2.", StringComparison.Ordinal) => "ofs_embedding.linear_2." + name["ofs_embed.2.".Length..],
            _ when name.StartsWith("mixins.patch_embed.", StringComparison.Ordinal) => "patch_embed." + name["mixins.patch_embed.".Length..],
            _ when name.StartsWith("mixins.final_layer.norm_final.", StringComparison.Ordinal) => "norm_out.norm." + name["mixins.final_layer.norm_final.".Length..],
            _ when name.StartsWith("mixins.final_layer.linear.", StringComparison.Ordinal) => "proj_out." + name["mixins.final_layer.linear.".Length..],
            _ when name.StartsWith("mixins.final_layer.adaLN_modulation.1.", StringComparison.Ordinal)
                => "norm_out.linear." + name["mixins.final_layer.adaLN_modulation.1.".Length..],
            _ => null,
        };
        if (renamed is not null)
        {
            AddDiffusers(renamed, weight, weights);
        }
    }

    [GeneratedRegex(@"^blocks\.(\d+)\.(.+)\.(weight|bias)$")]
    private static partial Regex ComfyBlock();

    [GeneratedRegex(@"^transformer\.layers\.(\d+)\.(.+)\.(weight|bias)$")]
    private static partial Regex SatLayer();

    [GeneratedRegex(@"^mixins\.adaln_layer\.(adaLN_modulations|query_layernorm_list|key_layernorm_list)\.(\d+)\.(weight|bias)$")]
    private static partial Regex SatMixin();
}
