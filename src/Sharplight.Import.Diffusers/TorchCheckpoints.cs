using Sharplight.Import.PyTorch;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// PyTorch checkpoints (<c>.ckpt</c>, <c>.pt</c>, <c>.pth</c>) as weight views, read with the restricted unpickler of
/// Sharplight.Import.PyTorch, which never executes code. Training checkpoints keep PyTorch Lightning callbacks and numpy scalars
/// (the global step) beside the weights; those globals load as inert placeholders.
/// </summary>
internal static class TorchCheckpoints
{
    private static readonly string[] s_inertPrefixes = ["pytorch_lightning", "lightning", "numpy"];

    /// <summary>
    /// The reader options of a file: a copy of the configured options (<see cref="TorchCheckpointOptions.CopyOf"/>, so the pickle limits come
    /// from the container) with Lightning and numpy objects inert in addition to the configured inert prefixes.
    /// </summary>
    /// <param name="torch">The configured options, or <see langword="null"/> for the defaults.</param>
    /// <returns>A new instance, so no state is shared between files.</returns>
    public static TorchCheckpointOptions NewOptions(TorchCheckpointOptions? torch)
    {
        var options = TorchCheckpointOptions.CopyOf(torch);
        options.InertModulePrefixes = [.. options.InertModulePrefixes.Union(s_inertPrefixes, StringComparer.Ordinal)];
        return options;
    }

    /// <summary>Opens a checkpoint with <see cref="NewOptions"/>.</summary>
    /// <param name="path">The file.</param>
    /// <param name="torch">The configured options, or <see langword="null"/> for the defaults.</param>
    public static TorchCheckpointFile Open(string path, TorchCheckpointOptions? torch) => TorchCheckpointFile.Open(path, NewOptions(torch));
}
