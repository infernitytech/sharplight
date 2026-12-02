using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Models;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// ControlNets for SD3 / SD3.5 in diffusers' <c>SD3ControlNetModel</c> layout (InstantX/SD3-Controlnet-Canny / -Pose / -Tile,
/// stabilityai/stable-diffusion-3.5-large-controlnet-{canny,depth,blur}): a short copy of the SD3 transformer (its own timestep / pooled-text
/// embedders, optionally its own patch and position embedding and text projection, and its blocks), the patch embedding of the control image's
/// VAE latents added to its image tokens (<c>pos_embed_input</c>) and one zero-initialised linear per block (<c>controlnet_blocks.{i}</c>) that
/// turns its image stream into residuals of the main transformer's. InstantX's ControlNets have joint-attention blocks (every one updating the
/// text stream too), SD3.5 Large's have none of the text parts: image-only <c>SD3SingleTransformerBlock</c>s, no patch embedding of their own
/// (<c>use_pos_embed</c> false: the pipeline gives them the transformer's) and no text projection (<c>joint_attention_dim</c> null).
/// <para>
/// They open as sources of architecture <see cref="ControlNetCheckpoint.Architecture"/>: the transformer copy under <c>controlnet.</c> with the
/// SD3 transformer's canonical names (<c>controlnet.patch_embed</c>, <c>controlnet.pos_embed</c>, <c>controlnet.txt_in</c>,
/// <c>controlnet.time_in|vector_in.*</c>, <c>controlnet.joint.{i}.*</c>), plus <c>controlnet.control_in</c> [D, C·p²] and
/// <c>controlnet.blocks.{i}</c>; metadata <c>controlnet.sd3.layers</c>, <c>controlnet.sd3.head_count</c>, <c>controlnet.sd3.joint</c> (false
/// for image-only blocks), <c>controlnet.sd3.position_grid</c> (0 without an own position embedding), <c>controlnet.sd3.dual_attention_layers</c>
/// and <c>controlnet.sd3.zero_pooled</c> (diffusers' <c>force_zeros_for_pooled_projection</c>: zero pooled text and control latents without
/// the VAE's shift) and <c>controlnet.sd3.extra_channels</c> (diffusers' <c>extra_conditioning_channels</c>: 1 for inpainting ControlNets such as
/// alimama-creative/SD3-Controlnet-Inpainting, whose control embedding takes the masked image's latents and the inverted mask).
/// </para>
/// </summary>
internal static partial class Sd3ControlNetCheckpoint
{
    /// <summary>Metadata key: the ControlNet's blocks.</summary>
    public const string LayersKey = Prefix + "sd3.layers";

    private const string Prefix = "controlnet.";

    /// <summary>Whether the tensor names are an SD3 ControlNet (diffusers' layout).</summary>
    /// <param name="names">The tensor names.</param>
    public static bool IsControlNet(IReadOnlyCollection<string> names)
        => names.Contains("pos_embed_input.proj.weight") && names.Contains("controlnet_blocks.0.weight")
           && names.Contains("transformer_blocks.0.norm1.linear.weight") && names.Contains("time_text_embed.timestep_embedder.linear_1.weight");

    /// <summary>Opens the tensors as an SD3 ControlNet source.</summary>
    /// <param name="path">The file (its <c>config.json</c> beside it is read when present).</param>
    /// <param name="tensors">Its tensors (owned by the source from here on).</param>
    /// <exception cref="NotSupportedException">The ControlNet has parts that are not supported.</exception>
    public static ModelSource Open(string path, CheckpointTensors tensors)
    {
        string folder = Path.GetDirectoryName(Path.GetFullPath(path))!;
        string configPath = Path.Combine(folder, "config.json");
        JsonElement? config = null;
        if (File.Exists(configPath))
        {
            using var document = JsonDocument.Parse(File.ReadAllBytes(configPath));
            config = document.RootElement.Clone();
        }

        var transformer = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var extra = new CanonicalWeights();
        int residuals = 0;
        foreach (var (name, weight) in tensors.Tensors)
        {
            var residual = Residual().Match(name);
            if (residual.Success)
            {
                residuals = Math.Max(residuals, int.Parse(residual.Groups[1].Value, CultureInfo.InvariantCulture) + 1);
                extra.Add($"{Prefix}blocks.{residual.Groups[1].Value}.{residual.Groups[2].Value}", weight);
                continue;
            }

            if (name.StartsWith("pos_embed_input.proj.", StringComparison.Ordinal))
            {
                string canonical = Prefix + "control_in." + name["pos_embed_input.proj.".Length..];
                // The patch embedding convolution [D, C, p, p] as a linear weight [D, C·p²] (as the transformer's patch_embed).
                extra.Add(canonical, weight.Shape.Rank == 4 ? weight.As(canonical, new Tensors.Shape(weight.Shape[0].Fixed, weight.Shape.Elements() / weight.Shape[0].Fixed)) : weight);
                continue;
            }

            transformer[name] = weight;
        }

        var mapped = new CanonicalWeights();
        Sd3Names.AddDiffusers(transformer, mapped, lastBlockContextPreOnly: false);
        foreach (var (name, weight) in mapped.Weights.Concat(extra.Weights))
        {
            string canonical = name.StartsWith("transformer.", StringComparison.Ordinal) ? Prefix + name["transformer.".Length..] : name;
            weights[canonical] = canonical == name ? weight : weight.As(canonical);
        }

        int layers = Sd3Names.CountBlocks(mapped.Weights);
        if (layers != residuals)
        {
            throw new NotSupportedException($"'{path}': the SD3 ControlNet has {layers} blocks but {residuals} residual projections.");
        }

        var patchIn = weights[Prefix + "control_in.weight"];
        long hidden = patchIn.Shape[0].Fixed;
        int latentChannels = 16;
        int patchArea = config?.Int("patch_size", 2) is int patch ? patch * patch : 4;
        long controlChannels = patchIn.Shape[1].Fixed / patchArea;
        int extraChannels = (int)(controlChannels - latentChannels);
        if (patchIn.Shape[1].Fixed % patchArea != 0 || extraChannels is not (0 or 1)
            || config?.Int("extra_conditioning_channels", extraChannels) is int configured && configured != extraChannels)
        {
            // extra_conditioning_channels 1 is alimama-creative's inpainting ControlNet (the mask beside the masked image's latents), the only
            // kind diffusers has a pipeline for (StableDiffusion3ControlNetInpaintingPipeline).
            throw new NotSupportedException($"'{path}': the SD3 ControlNet's control embedding takes {patchIn.Shape[1].Fixed} values per patch; supported are "
                + $"{latentChannels} latent channels (control images) and {latentChannels} + 1 (inpainting ControlNets: masked image latents and the mask).");
        }

        bool joint = weights.ContainsKey(Prefix + "txt_in.weight");
        bool ownPositions = weights.ContainsKey(Prefix + "patch_embed.weight");
        if (ownPositions && !weights.ContainsKey(Prefix + "pos_embed"))
        {
            throw new NotSupportedException($"'{path}': the SD3 ControlNet has a patch embedding but no stored position grid (pos_embed_max_size).");
        }

        // Every SD3 release has 64-wide heads; files with q / k norms tell it, the config too.
        int headDim = weights.TryGetValue(Prefix + "joint.0.img_attn.norm_q.weight", out var norm) ? (int)norm.Shape[0].Fixed : config?.Int("attention_head_dim", 64) ?? 64;
        int dual = 0;
        while (weights.ContainsKey(string.Create(CultureInfo.InvariantCulture, $"{Prefix}joint.{dual}.img_attn2.qkv.weight")))
        {
            dual++;
        }

        // diffusers' default force_zeros_for_pooled_projection is true (InstantX's configs leave it out); SD3.5 Large's say false. Without a
        // config the block kind tells them apart.
        bool zeroPooled = config?.Bool("force_zeros_for_pooled_projection", true) ?? joint;
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [CanonicalKeys.Name] = config is not null ? Path.GetFileName(folder) : Path.GetFileNameWithoutExtension(path),
            [CanonicalKeys.Architecture] = ControlNetCheckpoint.Architecture,
            [LayersKey] = layers,
            [Prefix + "sd3.hidden_size"] = (int)hidden,
            [Prefix + "sd3.head_count"] = (int)(hidden / headDim),
            [Prefix + "sd3.joint"] = joint,
            [Prefix + "sd3.position_grid"] = ownPositions ? (int)Math.Round(Math.Sqrt(weights[Prefix + "pos_embed"].Shape[0].Fixed)) : 0,
            [Prefix + "sd3.dual_attention_layers"] = dual,
            [Prefix + "sd3.zero_pooled"] = zeroPooled,
            [Prefix + "sd3.extra_channels"] = extraChannels,
        };
        return new ModelSource
        {
            Format = "safetensors",
            Architecture = ControlNetCheckpoint.Architecture,
            Metadata = metadata,
            Weights = weights,
            OwnedResources = tensors.Resources,
            Path = path,
        };
    }

    [GeneratedRegex(@"^controlnet_blocks\.(\d+)\.(weight|bias)$")]
    private static partial Regex Residual();
}
