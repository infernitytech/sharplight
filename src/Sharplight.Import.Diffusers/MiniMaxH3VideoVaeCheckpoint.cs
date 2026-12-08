using System.Text.Json;
using Sharplight.Import.PyTorch;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// The MiniMax H3 video VAE as a stand-alone source of architecture <c>minimax_h3</c> (weights <c>vae.*</c>, metadata <c>minimax_h3.vae.*</c>),
/// the companion of a transformer file (<c>MiniMaxH3CompanionAdapter</c>, role <c>vae</c>): Comfy-Org's single file in the original names
/// (<c>minimax_h3_video_vae_fp16.safetensors</c>; the header entry <c>minimax_h3_video_vae</c> holds the latent statistics and the source
/// configuration) or a diffusers <c>vae</c> folder of <c>AutoencoderKLMiniMaxH3</c> (sharded or not, configuration from <c>config.json</c>).
/// </summary>
/// <remarks>
/// Canonical names (<c>MiniMaxH3VideoVaeGraphBuilder</c>): the original ones under <c>vae.</c>, with 3-D convolution kernels folded into
/// 2-D kernels over stacked frame windows (<see cref="Conv3dKernels"/>), the fused per-head [q k v] projection split into
/// <c>attn.to_q</c> / <c>to_k</c> / <c>to_v</c>, <c>post_quant_conv</c> as a matrix and <c>decoder.mask_token</c> (training only) dropped.
/// diffusers names map onto them (<c>down_blocks.{i}.resnets.{j}</c> → <c>down.{i}.block.{j}</c>, <c>conv_shortcut</c> → <c>nin_shortcut</c>,
/// <c>downsamplers.0</c> → <c>downsample</c>, <c>proj_in</c> → <c>x_embedder</c>, <c>to_out.0</c> → <c>to_out</c>, <c>ff.net.0.proj</c>
/// [value; gate] → <c>ff.w1</c> [gate; value], <c>ff.net.2</c> → <c>ff.w2</c>).
/// </remarks>
internal static class MiniMaxH3VideoVaeCheckpoint
{
    /// <summary>The diffusers class of the VAE.</summary>
    public const string DiffusersClass = "AutoencoderKLMiniMaxH3";

    private const string P = "vae.";
    private const string M = MiniMaxH3Config.Prefix + "vae.";
    private const string HeaderKey = "minimax_h3_video_vae";

    /// <summary>Whether the tensor names are the video VAE's (original or diffusers names).</summary>
    /// <param name="names">The tensor names.</param>
    public static bool IsVideoVae(IReadOnlyCollection<string> names)
        => names.Contains("decoder.register_tokens") && names.Contains("post_quant_conv.weight")
            && (names.Contains("decoder.x_embedder.weight") || names.Contains("decoder.proj_in.weight"));

    /// <summary>Whether <paramref name="path"/> is a diffusers folder of the VAE (its <c>config.json</c> names <see cref="DiffusersClass"/>).</summary>
    /// <param name="path">A path.</param>
    public static bool IsFolder(string path)
    {
        string config = Path.Combine(path, "config.json");
        if (!Directory.Exists(path) || !File.Exists(config) || !SafetensorsCheckpoint.HasWeights(path))
        {
            return false;
        }

        try
        {
            return JsonValues.ReadFile(config).StringOrNull("_class_name") == DiffusersClass;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    /// <summary>Opens a diffusers folder of the VAE.</summary>
    /// <param name="folder">The folder.</param>
    /// <param name="torch">The configured pickle limits for PyTorch files, or <see langword="null"/> for the defaults.</param>
    public static ModelSource OpenFolder(string folder, TorchCheckpointOptions? torch)
    {
        var checkpoint = SafetensorsCheckpoint.Open(folder, torch);
        try
        {
            var stored = checkpoint.Tensors.ToDictionary(pair => pair.Key, pair => pair.Value.ToWeightInfo(), StringComparer.Ordinal);
            return Build(folder, stored, JsonValues.ReadFile(Path.Combine(folder, "config.json")), [checkpoint]);
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    /// <summary>Opens the single file (or a weights file of a diffusers folder, whose <c>config.json</c> is read).</summary>
    /// <param name="path">The file.</param>
    /// <param name="tensors">The file's tensors (owned by the result).</param>
    public static ModelSource Open(string path, CheckpointTensors tensors)
    {
        ArgumentNullException.ThrowIfNull(tensors);
        string configPath = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path))!, "config.json");
        JsonElement? config = null;
        if (File.Exists(configPath) && JsonValues.ReadFile(configPath) is var json && json.StringOrNull("_class_name") == DiffusersClass)
        {
            config = json;
        }
        else if (tensors.Resources.OfType<SafetensorsFile>().FirstOrDefault()?.Metadata.TryGetValue(HeaderKey, out string? header) == true)
        {
            using var document = JsonDocument.Parse(header!);
            config = document.RootElement.Clone();
        }

        return Build(path, tensors.Tensors, config, tensors.Resources);
    }

    private static ModelSource Build(string path, IReadOnlyDictionary<string, WeightInfo> stored, JsonElement? config, IReadOnlyList<IDisposable> resources)
    {
        bool diffusers = stored.ContainsKey("decoder.proj_in.weight");
        var weights = new CanonicalWeights();
        int heads = Heads(config, stored);
        foreach (var (name, weight) in stored)
        {
            string canonical = diffusers ? FromDiffusers(name) : name;
            Add(canonical, weight, weights, heads);
        }

        var metadata = Metadata(weights.Weights, config, heads, stored);
        metadata[CanonicalKeys.Name] = Path.GetFileNameWithoutExtension(path.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        metadata[CanonicalKeys.Architecture] = MiniMaxH3Config.Architecture;
        return new ModelSource
        {
            Format = "safetensors",
            Architecture = MiniMaxH3Config.Architecture,
            Metadata = metadata,
            Weights = weights.Weights,
            OwnedResources = resources,
            Path = path,
        };
    }

    /// <summary>A diffusers name in the original vocabulary (attention projections and the gated projection are mapped in <see cref="Add"/>).</summary>
    private static string FromDiffusers(string name)
    {
        if (name.StartsWith("encoder.down_blocks.", StringComparison.Ordinal))
        {
            var parts = name.Split('.');
            string level = parts[2];
            string rest = string.Join('.', parts[5..]);
            return parts[3] == "resnets"
                ? $"encoder.down.{level}.block.{parts[4]}.{rest.Replace("conv_shortcut", "nin_shortcut", StringComparison.Ordinal)}"
                : $"encoder.down.{level}.downsample.{rest}";
        }

        return name
            .Replace("decoder.proj_in.", "decoder.x_embedder.", StringComparison.Ordinal)
            .Replace(".attn.to_out.0.", ".attn.to_out.", StringComparison.Ordinal)
            .Replace(".ff.net.0.proj.", ".ff.proj.", StringComparison.Ordinal)
            .Replace(".ff.net.2.", ".ff.w2.", StringComparison.Ordinal);
    }

    private static void Add(string name, WeightInfo weight, CanonicalWeights weights, int heads)
    {
        if (name is "decoder.mask_token" or "latents_mean" or "latents_std")
        {
            return;
        }

        if (name.Contains(".attn.to_qkv.", StringComparison.Ordinal))
        {
            // Per head [q; k; v] rows → all queries, all keys, all values.
            long rows = weight.Shape[0].Fixed;
            long headDim = rows / 3 / heads;
            for (int part = 0; part < 3; part++)
            {
                string target = P + name.Replace(".to_qkv.", $".to_{"qkv"[part]}.", StringComparison.Ordinal);
                int index = part;
                weights.Add(target, weight.GatherRows(target, Enumerable.Range(0, heads).Select(h => ((((h * 3) + index) * headDim), headDim))));
            }

            return;
        }

        if (name.Contains(".ff.proj.", StringComparison.Ordinal))
        {
            // diffusers' SwiGLU projection is [value; gate]; the canonical w1 is [gate; value].
            long half = weight.Shape[0].Fixed / 2;
            string target = P + name.Replace(".ff.proj.", ".ff.w1.", StringComparison.Ordinal);
            weights.Add(target, weight.GatherRows(target, [(half, half), (0, half)]));
            return;
        }

        string canonical = P + name;
        if (name == "decoder.register_tokens")
        {
            weights.AddF32(canonical, weight.As(canonical, new Shape(weight.Shape[1], weight.Shape[2])));
        }
        else if (name == "post_quant_conv.weight")
        {
            weights.Add(canonical, weight.As(canonical, new Shape(weight.Shape[0], weight.Shape[1])));
        }
        else if (weight.Shape.Rank == 5)
        {
            weights.Add(canonical, Conv3dKernels.FoldTimeTaps(canonical, weight));
        }
        else
        {
            weights.Add(canonical, weight);
        }
    }

    /// <summary>The decoder's head count: from the configuration, else 64-wide heads.</summary>
    private static int Heads(JsonElement? config, IReadOnlyDictionary<string, WeightInfo> stored)
    {
        var embedder = stored.TryGetValue("decoder.x_embedder.weight", out var x) ? x : stored["decoder.proj_in.weight"];
        int width = (int)embedder.Shape[0].Fixed;
        if (config is { } c)
        {
            if (c.IntOrNull("decoder_num_attention_heads") is { } heads)
            {
                return heads;
            }

            if (Vit(c) is { } vit && vit.IntOrNull("heads") is { } vitHeads)
            {
                return vitHeads;
            }
        }

        return width / 64;
    }

    private static JsonElement? Vit(JsonElement config)
        => config.Property("source_config") is { ValueKind: JsonValueKind.Object } source && source.Property("vit_decoder_kwargs") is { ValueKind: JsonValueKind.Object } vit ? vit : null;

    private static Dictionary<string, object> Metadata(IReadOnlyDictionary<string, WeightInfo> weights, JsonElement? config, int heads,
        IReadOnlyDictionary<string, WeightInfo> stored)
    {
        int latent = (int)weights[P + "post_quant_conv.weight"].Shape[0].Fixed;
        int levels = 0;
        while (weights.ContainsKey($"{P}encoder.down.{levels}.block.0.conv1.weight"))
        {
            levels++;
        }

        var blockChannels = Enumerable.Range(0, levels).Select(i => (int)weights[$"{P}encoder.down.{i}.block.0.conv1.weight"].Shape[0].Fixed).ToArray();
        int layers = weights.Keys.Count(n => n.StartsWith(P + "encoder.down.0.block.", StringComparison.Ordinal) && n.EndsWith(".conv1.weight", StringComparison.Ordinal));
        int decoderLayers = weights.Keys.Count(n => n.StartsWith(P + "decoder.transformer_blocks.", StringComparison.Ordinal) && n.EndsWith(".attn.to_q.weight", StringComparison.Ordinal));
        int width = (int)weights[P + "decoder.x_embedder.weight"].Shape[0].Fixed;
        int headDim = width / heads;
        var source = config is { } c0 && c0.Property("source_config") is { ValueKind: JsonValueKind.Object } s ? s : (JsonElement?)null;
        var vit = config is { } c1 ? Vit(c1) : null;
        int[] spatial = Ints(config, "spatial_downsample_factors") ?? Ints(source, "space_down") ?? Default([2, 2, 2, 2, 1, 1], levels, 1);
        int[] temporal = Ints(config, "temporal_downsample_factors") ?? Ints(source, "time_down") ?? Default([1, 2, 2, 1, 1, 1], levels, 1);
        double ratio = config?.DoubleOrNull("decoder_rope_dim_ratio") ?? vit?.DoubleOrNull("rope_dim_ratio") ?? 0.75;
        float[]? mean = config?.FloatsOrNull("latents_mean") ?? Floats(stored, "latents_mean");
        float[]? std = config?.FloatsOrNull("latents_std") ?? Floats(stored, "latents_std");
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [M + "latent_channels"] = latent,
            [M + "block_channels"] = blockChannels,
            [M + "layers_per_block"] = layers,
            [M + "spatial_factors"] = spatial,
            [M + "temporal_factors"] = temporal,
            [M + "groups"] = config?.IntOrNull("norm_num_groups") ?? 32,
            [M + "norm_eps"] = (float)(config?.DoubleOrNull("norm_eps") ?? 1e-6),
            [M + "decoder_layers"] = decoderLayers,
            [M + "decoder_heads"] = heads,
            [M + "decoder_head_dim"] = headDim,
            [M + "register_tokens"] = (int)weights[P + "decoder.register_tokens"].Shape[0].Fixed,
            [M + "decoder_ffn_dim"] = (int)weights[P + "decoder.transformer_blocks.0.ff.w2.weight"].Shape[1].Fixed,
            [M + "rope_theta"] = (float)(config?.DoubleOrNull("decoder_rope_theta") ?? vit?.DoubleOrNull("rope_theta") ?? 100.0),
            [M + "rope_frequencies"] = (int)Math.Round(headDim * ratio) / 6,
            [M + "decoder_norm_eps"] = (float)(config?.DoubleOrNull("decoder_norm_eps") ?? 1e-5),
            [M + "clip_length"] = config?.IntOrNull("clip_length") ?? config?.IntOrNull("vae_clip_length") ?? 17,
            [M + "token_drop"] = config?.IntOrNull("token_drop") ?? config?.IntOrNull("vae_token_drop") ?? 3,
        };
        if (mean is not null && std is not null)
        {
            metadata[M + "latents_mean"] = mean;
            metadata[M + "latents_std"] = std;
        }

        return metadata;
    }

    private static int[]? Ints(JsonElement? element, string key)
        => element is { } e && e.Property(key) is { ValueKind: JsonValueKind.Array } array ? [.. array.EnumerateArray().Select(v => v.GetInt32())] : null;

    private static int[] Default(int[] values, int levels, int fill) => [.. Enumerable.Range(0, levels).Select(i => i < values.Length ? values[i] : fill)];

    private static float[]? Floats(IReadOnlyDictionary<string, WeightInfo> stored, string name)
        => stored.TryGetValue(name, out var weight) ? WeightValues.ReadFloats(weight) : null;
}
