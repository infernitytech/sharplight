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
/// <c>controlnet.flux.double_layers</c> and <c>controlnet.flux.single_layers</c>. Union ControlNets (<c>controlnet_mode_embedder</c>) and those
/// with a pixel-space hint block (<c>input_hint_block</c>) are rejected.
/// </summary>
internal static partial class FluxControlNetCheckpoint
{
    /// <summary>Metadata key: the ControlNet's dual-stream blocks.</summary>
    public const string DoubleLayersKey = Prefix + "flux.double_layers";

    /// <summary>Metadata key: the ControlNet's single-stream blocks.</summary>
    public const string SingleLayersKey = Prefix + "flux.single_layers";

    private const string Prefix = "controlnet.";

    /// <summary>Whether the tensor names are a diffusers FLUX ControlNet.</summary>
    /// <param name="names">The tensor names.</param>
    public static bool IsControlNet(IReadOnlyCollection<string> names)
        => names.Contains("controlnet_x_embedder.weight") && names.Contains("x_embedder.weight") && names.Contains("controlnet_blocks.0.weight");

    /// <summary>Opens the tensors as a FLUX ControlNet source.</summary>
    /// <param name="path">The file (for the name and messages).</param>
    /// <param name="tensors">Its tensors (owned by the source from here on).</param>
    /// <exception cref="NotSupportedException">The ControlNet has parts that are not supported.</exception>
    public static ModelSource Open(string path, CheckpointTensors tensors)
    {
        var names = tensors.Tensors.Keys;
        if (names.Any(n => n.StartsWith("controlnet_mode_embedder.", StringComparison.Ordinal)))
        {
            throw new NotSupportedException($"Not supported yet: union FLUX ControlNets with a control mode (controlnet_mode_embedder, '{path}').");
        }

        if (names.Any(n => n.StartsWith("input_hint_block.", StringComparison.Ordinal)))
        {
            throw new NotSupportedException($"Not supported yet: FLUX ControlNets with a pixel-space hint block (input_hint_block, '{path}').");
        }

        var transformer = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        int blocks = 0;
        int singleBlocks = 0;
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

                string canonical = $"{Prefix}{(single ? "single_blocks" : "blocks")}.{residual.Groups[2].Value}.{residual.Groups[3].Value}";
                weights[canonical] = weight.As(canonical);
                continue;
            }

            if (name.StartsWith("controlnet_x_embedder.", StringComparison.Ordinal))
            {
                string canonical = Prefix + "control_in." + name["controlnet_x_embedder.".Length..];
                weights[canonical] = weight.As(canonical);
                continue;
            }

            transformer[name] = weight;
        }

        var mapped = new CanonicalWeights();
        FluxNames.AddDiffusers(transformer, mapped);
        foreach (var (name, weight) in mapped.Weights)
        {
            string canonical = Prefix + name["transformer.".Length..];
            weights[canonical] = weight.As(canonical);
        }

        int doubleLayers = CountBlocks(weights, "double");
        int singleLayers = CountBlocks(weights, "single");
        if (doubleLayers != blocks || singleLayers != singleBlocks)
        {
            throw new NotSupportedException($"'{path}': the FLUX ControlNet has {doubleLayers} dual-stream and {singleLayers} single-stream blocks but "
                + $"{blocks} and {singleBlocks} residual projections.");
        }

        string folder = Path.GetDirectoryName(Path.GetFullPath(path))!;
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [CanonicalKeys.Name] = File.Exists(Path.Combine(folder, "config.json")) ? Path.GetFileName(folder) : Path.GetFileNameWithoutExtension(path),
            [CanonicalKeys.Architecture] = ControlNetCheckpoint.Architecture,
            [DoubleLayersKey] = doubleLayers,
            [SingleLayersKey] = singleLayers,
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
}
