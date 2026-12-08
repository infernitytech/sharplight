using Sharplight.Import.PyTorch;
using Sharplight.Models;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// A MiniMax H3 transformer as one file in the original names (safetensors, or GGUF with any ggml type): the first / last frame or the
/// reference checkpoint, with a time embedder or in the pruned form with the time-embedding curve table (<c>adaln_t_table</c>). The video
/// VAE file opens as a <c>minimax_h3</c> source too (<see cref="MiniMaxH3VideoVaeCheckpoint"/>), the audio VAE file as well
/// (<see cref="MiniMaxH3AudioVaeCheckpoint"/>).
/// </summary>
internal static class MiniMaxH3Checkpoint
{
    private static readonly string[] s_prefixes = ["", "model.diffusion_model."];

    /// <summary>The name prefix of a MiniMax H3 transformer among the tensor names, or null.</summary>
    /// <param name="names">The tensor names.</param>
    public static string? TransformerPrefix(IReadOnlyCollection<string> names)
        => s_prefixes.FirstOrDefault(prefix => names.Contains(prefix + "video_patch_proj.weight") && names.Contains(prefix + "audio_patch_proj.weight")
            && names.Contains(prefix + "blocks.0.adaln_proj.linear.weight") && names.Contains(prefix + "blocks.0.attn.qkv_proj.weight"));

    /// <summary>Opens the file as a transformer-only source.</summary>
    /// <param name="path">The file.</param>
    /// <param name="torch">The configured pickle limits for PyTorch files, or <see langword="null"/> for the defaults.</param>
    public static ModelSource Open(string path, TorchCheckpointOptions? torch)
    {
        if (SingleFileCheckpoint.TensorNames(path, torch) is var names && MiniMaxH3AudioVaeCheckpoint.IsAudioVae(names))
        {
            return MiniMaxH3AudioVaeCheckpoint.Open(path, torch);
        }

        var tensors = new CheckpointTensors(torch);
        try
        {
            tensors.Add(path);
            if (MiniMaxH3VideoVaeCheckpoint.IsVideoVae([.. tensors.Tensors.Keys]))
            {
                return MiniMaxH3VideoVaeCheckpoint.Open(path, tensors);
            }

            string prefix = TransformerPrefix([.. tensors.Tensors.Keys]) ?? throw new NotSupportedException($"'{path}' is not a MiniMax H3 transformer.");
            var weights = new CanonicalWeights();
            foreach (var (name, weight) in tensors.Tensors)
            {
                if (name.StartsWith(prefix, StringComparison.Ordinal))
                {
                    MiniMaxH3Names.Add(name[prefix.Length..], weight, weights);
                }
            }

            int rotaryFrequencies = tensors.Tensors.TryGetValue(prefix + "rope.inv_freq", out var frequencies) ? (int)frequencies.Shape[0].Fixed : 0;
            var metadata = MiniMaxH3Config.FromWeights(weights.Weights, Path.GetFileName(path), rotaryFrequencies);
            metadata[CanonicalKeys.Name] = Path.GetFileNameWithoutExtension(path);
            metadata[CanonicalKeys.Architecture] = MiniMaxH3Config.Architecture;
            return new ModelSource
            {
                Format = CheckpointTensors.IsGguf(path) ? "gguf" : "safetensors",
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
}
