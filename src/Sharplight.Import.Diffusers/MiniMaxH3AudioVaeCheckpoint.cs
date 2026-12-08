using System.Globalization;
using System.Text.Json;
using Sharplight.Import.PyTorch;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// MiniMax H3's audio VAE as one file (Comfy-Org's <c>minimax_h3_audio_vae_fp32.safetensors</c>: weight norms folded, the latent statistics as
/// <c>latents_mean</c> / <c>latents_std</c> tensors and its configuration as the <c>minimax_h3_audio_vae</c> JSON metadata; or diffusers'
/// <c>AutoencoderKLMiniMaxH3Audio</c> state dict with <c>weight_g</c> / <c>weight_v</c> and a <c>config.json</c> beside it). It opens as a
/// <c>minimax_h3</c> source holding only the audio VAE (weights <c>audio_vae.*</c> in <c>MiniMaxH3AudioVaeGraphBuilder</c>'s vocabulary, metadata
/// <c>minimax_h3.audio_vae.*</c>), the companion of a transformer file (role <c>audio-vae</c>).
/// </summary>
internal static class MiniMaxH3AudioVaeCheckpoint
{
    private const string WeightPrefix = "audio_vae.";
    private const string MetadataPrefix = MiniMaxH3Config.Prefix + "audio_vae.";
    private const string ComfyMetadataKey = "minimax_h3_audio_vae";

    /// <summary>Whether the tensor names are those of the audio VAE.</summary>
    /// <param name="names">The tensor names.</param>
    public static bool IsAudioVae(IReadOnlyCollection<string> names)
        => names.Contains("dec_in_proj.weight") && names.Contains("pre_block.attn.qkv.weight") && names.Contains("decoder.conv_pre.bias");

    /// <summary>Opens the file.</summary>
    /// <param name="path">The file.</param>
    /// <param name="torch">The configured pickle limits for PyTorch files, or <see langword="null"/> for the defaults.</param>
    public static ModelSource Open(string path, TorchCheckpointOptions? torch)
    {
        var tensors = new CheckpointTensors(torch);
        try
        {
            tensors.Add(path);
            var folded = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
            WeightNormFolding.AddFolded(tensors.Tensors, "", weight => weight, folded);
            if (!IsAudioVae(folded.Keys))
            {
                throw new NotSupportedException($"'{path}' is not a MiniMax H3 audio VAE.");
            }

            var weights = new CanonicalWeights();
            int encoderBlocks = Enumerable.Range(1, 64).TakeWhile(k => folded.ContainsKey($"encoder.block.{k}.block.0.block.0.alpha")).Count();
            foreach (var (name, weight) in folded)
            {
                if (Canonical(name, encoderBlocks) is { } canonical)
                {
                    // Snake parameters [1, C, 1] as [C].
                    var shape = canonical.EndsWith(".alpha", StringComparison.Ordinal) && weight.Shape.Rank == 3 ? new Tensors.Shape(weight.Shape[1]) : weight.Shape;
                    weights.Add(WeightPrefix + canonical, weight.As(WeightPrefix + canonical, shape));
                }
            }

            var metadata = Config(path, folded, encoderBlocks);
            metadata[CanonicalKeys.Name] = Path.GetFileNameWithoutExtension(path);
            metadata[CanonicalKeys.Architecture] = MiniMaxH3Config.Architecture;
            return new ModelSource
            {
                Format = "safetensors",
                Architecture = MiniMaxH3Config.Architecture,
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

    // The canonical name of a tensor (weight norms folded), or null for buffers the graph computes and the unused log-std head.
    private static string? Canonical(string name, int encoderBlocks)
    {
        if (name.EndsWith(".filter", StringComparison.Ordinal) || name == "pre_block.attn.zero_k_bias" || name.StartsWith("logs_proj.", StringComparison.Ordinal))
        {
            return null;
        }

        if (!name.StartsWith("encoder.block.", StringComparison.Ordinal))
        {
            return name;
        }

        // encoder.block.{k}.{rest}: k = 0 the input convolution, 1..n the downsampling blocks, n + 1 the last snake, n + 2 the output convolution.
        string[] parts = name.Split('.');
        int k = int.Parse(parts[2], CultureInfo.InvariantCulture);
        string tail = parts[^1];
        if (k == 0)
        {
            return "encoder.conv_in." + tail;
        }

        if (k == encoderBlocks + 1)
        {
            return "encoder.snake_out." + tail;
        }

        if (k == encoderBlocks + 2)
        {
            return "encoder.conv_out." + tail;
        }

        // encoder.block.{k}.block.{u}[.block.{j}].{tail}: units 0-2 are residual units (snake1, conv1, snake2, conv2), 3 the snake, 4 the strided convolution.
        string block = $"encoder.blocks.{k - 1}.";
        int unit = int.Parse(parts[4], CultureInfo.InvariantCulture);
        return unit switch
        {
            < 3 => $"{block}res{unit}.{(int.Parse(parts[6], CultureInfo.InvariantCulture) switch { 0 => "snake1", 1 => "conv1", 2 => "snake2", _ => "conv2" })}.{tail}",
            3 => block + "snake." + tail,
            _ => block + "conv." + tail,
        };
    }

    // minimax_h3.audio_vae.*: diffusers' config.json beside the file, else the released file's JSON metadata, else the shapes and the released model's constants.
    private static Dictionary<string, object> Config(string path, IReadOnlyDictionary<string, WeightInfo> weights, int encoderBlocks)
    {
        JsonElement config = default;
        string configPath = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path))!, "config.json");
        if (File.Exists(configPath) && JsonValues.ReadFile(configPath) is var diffusers && diffusers.StringOrNull("_class_name") == "AutoencoderKLMiniMaxH3Audio")
        {
            config = diffusers;
        }
        else if (ReadComfyMetadata(path) is { } comfy)
        {
            // {"sample_rate", "latent_channels", "kwargs": {"decoder_rates", "encoder_rates", ...}} in diffusers' names where they differ.
            config = comfy;
        }

        var kwargs = config.Property("kwargs") ?? default;
        long Dim(string name, int axis) => weights[name].Shape[axis].Fixed;
        int stages = Enumerable.Range(0, 64).TakeWhile(s => weights.ContainsKey($"decoder.ups.{s}.0.weight")).Count();
        int[] kernels = [.. Enumerable.Range(0, stages).Select(s => (int)Dim($"decoder.ups.{s}.0.weight", 2))];
        int amp = Enumerable.Range(0, 1024).TakeWhile(r => weights.ContainsKey($"decoder.resblocks.{r}.convs1.0.weight")).Count() / Math.Max(stages, 1);
        int[] resblockKernels = [.. Enumerable.Range(0, amp).Select(j => (int)Dim($"decoder.resblocks.{j}.convs1.0.weight", 2))];
        int rounds = Enumerable.Range(0, 64).TakeWhile(j => weights.ContainsKey($"decoder.resblocks.0.convs1.{j}.weight")).Count();
        int[]? dilations = config.Property("resblock_dilation_sizes") is { ValueKind: JsonValueKind.Array } nested
            ? [.. nested.EnumerateArray().SelectMany(block => block.EnumerateArray().Select(d => d.GetInt32()))]
            : null;
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [MetadataPrefix + "sample_rate"] = config.IntOrNull("sampling_rate") ?? config.IntOrNull("sample_rate") ?? 32000,
            [MetadataPrefix + "latent_channels"] = (int)Dim("dec_in_proj.weight", 1),
            [MetadataPrefix + "latent_dim"] = (int)Dim("dec_in_proj.weight", 0),
            [MetadataPrefix + "encoder_dim"] = (int)Dim("encoder.block.0.weight", 0),
            // The strided convolutions have kernel 2 · stride.
            [MetadataPrefix + "encoder_rates"] = Enumerable.Range(1, encoderBlocks).Select(k => (int)Dim($"encoder.block.{k}.block.4.weight", 2) / 2).ToArray(),
            [MetadataPrefix + "head_count"] = config.IntOrNull("num_attention_heads") ?? kwargs.IntOrNull("num_attention_heads") ?? 8,
            [MetadataPrefix + "decoder_dim"] = (int)Dim("decoder.conv_pre.weight", 0),
            // Without a configuration: ⌈kernel / 2⌉, the released model's rates (kernel 9 for 5, 4 for 2).
            [MetadataPrefix + "decoder_rates"] = config.IntsOrNull("decoder_rates") ?? kwargs.IntsOrNull("decoder_rates") ?? [.. kernels.Select(k => (k + 1) / 2)],
            [MetadataPrefix + "decoder_kernels"] = kernels,
            [MetadataPrefix + "resblock_kernels"] = resblockKernels,
            [MetadataPrefix + "resblock_dilations"] = dilations ?? [.. Enumerable.Range(0, amp).SelectMany(_ => Enumerable.Range(0, rounds).Select(r => (2 * r) + 1))],
        };
        return metadata;
    }

    private static JsonElement? ReadComfyMetadata(string path)
    {
        if (!path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        using var file = SafetensorsFile.Open(path);
        if (!file.Metadata.TryGetValue(ComfyMetadataKey, out string? json))
        {
            return null;
        }

        using var document = JsonDocument.Parse(json);
        return document.RootElement.Clone();
    }
}
