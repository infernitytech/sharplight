using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// ControlNets for FLUX.1 in diffusers' <c>FluxControlNetModel</c> layout (InstantX/FLUX.1-dev-Controlnet-Canny, ...): a shorter copy of the
/// FLUX transformer (its own embedders and dual- / single-stream blocks, diffusers names) whose image tokens also take the VAE latents of the
/// control image (<c>controlnet_x_embedder</c>), and one zero-initialised linear per block (<c>controlnet_blocks.{i}</c>,
/// <c>controlnet_single_blocks.{i}</c>) that turns its image stream into residuals of the main transformer's. They open as sources of
/// architecture <see cref="ControlNetCheckpoint.Architecture"/>: the transformer copy under <c>controlnet.</c> with the FLUX transformer's
/// canonical names (<c>controlnet.img_in</c>, <c>controlnet.double.{i}.*</c>, <c>controlnet.single.{i}.*</c>, ...), plus
/// <c>controlnet.control_in</c>, <c>controlnet.blocks.{i}</c> and <c>controlnet.single_blocks.{i}</c>; metadata
/// <c>controlnet.flux.double_layers</c> and <c>controlnet.flux.single_layers</c>.
/// <para>
/// Union ControlNets (InstantX/FLUX.1-dev-Controlnet-Union, Shakker-Labs Union-Pro: <c>controlnet_mode_embedder</c>, one embedding row per control
/// mode that is prepended to the ControlNet's text tokens) add <c>controlnet.mode_embedding.weight</c> and <c>controlnet.flux.modes</c>.
/// XLabs ControlNets (XLabs-AI/flux-controlnet-*-v3) take the control image's pixels through a convolutional hint block instead of its VAE
/// latents: diffusers' <c>input_hint_block</c> (<c>conv_in</c>, <c>blocks.{i}</c>, <c>conv_out</c>) or, in XLabs' original files
/// (x-flux's <c>ControlNetFlux</c>: BFL transformer names, <c>input_hint_block.{0, 2, ..., 14}</c>, <c>pos_embed_input</c>), the same
/// network; both map to <c>controlnet.condition_embedding.{input_conv, blocks.{i}, output_conv}</c> as UNet ControlNets name theirs, and
/// XLabs ControlNets add their residuals to transformer block i by i mod residuals (metadata <c>controlnet.flux.hint</c>).
/// </para>
/// </summary>
internal static partial class FluxControlNetCheckpoint
{
    /// <summary>Metadata key: the ControlNet's dual-stream blocks.</summary>
    public const string DoubleLayersKey = Prefix + "flux.double_layers";

    /// <summary>Metadata key: the ControlNet's single-stream blocks.</summary>
    public const string SingleLayersKey = Prefix + "flux.single_layers";

    /// <summary>Metadata key: the control modes of a union ControlNet (absent otherwise).</summary>
    public const string ModesKey = Prefix + "flux.modes";

    /// <summary>Metadata key: true when the ControlNet takes the control image's pixels through a hint block (XLabs).</summary>
    public const string HintKey = Prefix + "flux.hint";

    private const string Prefix = "controlnet.";

    /// <summary>Whether the tensor names are a FLUX ControlNet (diffusers' layout or XLabs' original names).</summary>
    /// <param name="names">The tensor names.</param>
    public static bool IsControlNet(IReadOnlyCollection<string> names)
        => (names.Contains("controlnet_x_embedder.weight") && names.Contains("x_embedder.weight") && names.Contains("controlnet_blocks.0.weight"))
           || IsXLabsOriginal(names);

    private static bool IsXLabsOriginal(IReadOnlyCollection<string> names)
        => names.Contains("pos_embed_input.weight") && names.Contains("img_in.weight") && names.Contains("controlnet_blocks.0.weight")
           && names.Contains("input_hint_block.0.weight");

    /// <summary>Opens the tensors as a FLUX ControlNet source.</summary>
    /// <param name="path">The file (for the name and messages).</param>
    /// <param name="tensors">Its tensors (owned by the source from here on).</param>
    /// <exception cref="NotSupportedException">The ControlNet has parts that are not supported.</exception>
    public static ModelSource Open(string path, CheckpointTensors tensors)
    {
        bool original = IsXLabsOriginal([.. tensors.Tensors.Keys]);
        var transformer = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        int blocks = 0;
        int singleBlocks = 0;
        int modes = 0;
        bool hint = false;
        foreach (var (name, weight) in tensors.Tensors)
        {
            var residual = Residual().Match(name);
            if (residual.Success)
            {
                bool single = residual.Groups[1].Value == "single_";
                int index = int.Parse(residual.Groups[2].Value, CultureInfo.InvariantCulture);
                if (single)
                {
                    singleBlocks = Math.Max(singleBlocks, index + 1);
                }
                else
                {
                    blocks = Math.Max(blocks, index + 1);
                }

                Add(weights, $"{Prefix}{(single ? "single_blocks" : "blocks")}.{residual.Groups[2].Value}.{residual.Groups[3].Value}", weight);
                continue;
            }

            if (name.StartsWith("controlnet_x_embedder.", StringComparison.Ordinal) || name.StartsWith("pos_embed_input.", StringComparison.Ordinal))
            {
                Add(weights, Prefix + "control_in." + name[(name.IndexOf('.', StringComparison.Ordinal) + 1)..], weight);
                continue;
            }

            if (name == "controlnet_mode_embedder.weight")
            {
                modes = (int)weight.Shape[0].Fixed;
                Add(weights, Prefix + "mode_embedding.weight", weight);
                continue;
            }

            if (name.StartsWith("input_hint_block.", StringComparison.Ordinal))
            {
                hint = true;
                Add(weights, Prefix + HintName(name, path), weight);
                continue;
            }

            transformer[name] = weight;
        }

        var mapped = new CanonicalWeights();
        if (original)
        {
            FluxNames.AddOriginal(transformer, "", mapped);
        }
        else
        {
            FluxNames.AddDiffusers(transformer, mapped);
        }

        foreach (var (name, weight) in mapped.Weights)
        {
            Add(weights, Prefix + name["transformer.".Length..], weight);
        }

        int doubleLayers = CountBlocks(weights, "double");
        int singleLayers = CountBlocks(weights, "single");
        if (doubleLayers != blocks || singleLayers != singleBlocks)
        {
            throw new NotSupportedException($"'{path}': the FLUX ControlNet has {doubleLayers} dual-stream and {singleLayers} single-stream blocks but "
                + $"{blocks} and {singleBlocks} residual projections.");
        }

        if (hint && !weights.ContainsKey(Prefix + "condition_embedding.output_conv.weight"))
        {
            throw new NotSupportedException($"'{path}': the FLUX ControlNet's hint block is incomplete (no output convolution).");
        }

        string folder = Path.GetDirectoryName(Path.GetFullPath(path))!;
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [CanonicalKeys.Name] = File.Exists(Path.Combine(folder, "config.json")) ? Path.GetFileName(folder) : Path.GetFileNameWithoutExtension(path),
            [CanonicalKeys.Architecture] = ControlNetCheckpoint.Architecture,
            [DoubleLayersKey] = doubleLayers,
            [SingleLayersKey] = singleLayers,
        };
        if (modes > 0)
        {
            metadata[ModesKey] = modes;
        }

        if (hint)
        {
            metadata[HintKey] = true;
        }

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

    private static void Add(Dictionary<string, WeightInfo> weights, string canonical, WeightInfo weight) => weights[canonical] = weight.As(canonical);

    /// <summary>
    /// The canonical name (after <c>controlnet.</c>) of a hint block tensor: diffusers' <c>input_hint_block.{conv_in, blocks.{i}, conv_out}</c> or
    /// XLabs' <c>input_hint_block.{0, 2, ..., 14}</c> (an <c>nn.Sequential</c> with a SiLU after every convolution but the last).
    /// </summary>
    private static string HintName(string name, string path)
    {
        var diffusers = DiffusersHint().Match(name);
        if (diffusers.Success)
        {
            string conv = diffusers.Groups[1].Value switch
            {
                "conv_in" => "input_conv",
                "conv_out" => "output_conv",
                var block => block,
            };
            return $"condition_embedding.{conv}.{diffusers.Groups[2].Value}";
        }

        var original = OriginalHint().Match(name);
        if (original.Success && int.Parse(original.Groups[1].Value, CultureInfo.InvariantCulture) is int index && index % 2 == 0 && index <= 14)
        {
            return ControlNetCheckpoint.HintName(index, original.Groups[2].Value);
        }

        throw new NotSupportedException($"'{path}': unexpected FLUX ControlNet hint block tensor '{name}'.");
    }

    private static int CountBlocks(Dictionary<string, WeightInfo> weights, string stack)
    {
        int count = 0;
        while (weights.Keys.Any(n => n.StartsWith(string.Create(CultureInfo.InvariantCulture, $"{Prefix}{stack}.{count}."), StringComparison.Ordinal)))
        {
            count++;
        }

        return count;
    }

    [GeneratedRegex(@"^controlnet_(single_)?blocks\.(\d+)\.(weight|bias)$")]
    private static partial Regex Residual();

    [GeneratedRegex(@"^input_hint_block\.(conv_in|conv_out|blocks\.\d+)\.(weight|bias)$")]
    private static partial Regex DiffusersHint();

    [GeneratedRegex(@"^input_hint_block\.(\d+)\.(weight|bias)$")]
    private static partial Regex OriginalHint();
}
