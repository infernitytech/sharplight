namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The robot-platform constants of an OpenVLA-OFT checkpoint (openvla-oft's <c>prismatic/vla/constants.py</c>), which the checkpoint does not store:
/// openvla-oft picks them from its command line ("libero", "aloha" or "bridge" in it, LIBERO by default), where the dataset key (<c>unnorm_key</c>)
/// is; here they come from the dataset keys of the checkpoint's statistics in the same order, then from the checkpoint's path. The camera count is the one of openvla-oft's evaluation
/// configurations (LIBERO: third-person + wrist; ALOHA: high + two wrists; Bridge: one).
/// </summary>
/// <param name="Horizon">The action chunk length (<c>NUM_ACTIONS_CHUNK</c>).</param>
/// <param name="Bounds">Whether actions and state are normalized with min / max (<c>BOUNDS</c>) instead of the 1st / 99th percentiles (<c>BOUNDS_Q99</c>).</param>
/// <param name="Images">The camera images per observation (<c>num_images_in_input</c>).</param>
internal sealed record OftPlatform(int Horizon, bool Bounds, int Images)
{
    /// <summary>LIBERO: 8 actions per chunk, q01 / q99, two cameras.</summary>
    public static readonly OftPlatform Libero = new(8, false, 2);

    /// <summary>ALOHA: 25 actions per chunk, min / max, three cameras.</summary>
    public static readonly OftPlatform Aloha = new(25, true, 3);

    /// <summary>Bridge: 5 actions per chunk, q01 / q99, one camera.</summary>
    public static readonly OftPlatform Bridge = new(5, false, 1);

    /// <summary>
    /// The platform of a checkpoint: from the dataset keys of its statistics, else from the checkpoint's path (openvla-oft's command line holds the
    /// checkpoint path too, so a run on a checkpoint whose datasets name no platform — a custom robot — takes the keyword in the path), else LIBERO.
    /// </summary>
    /// <param name="datasets">The dataset keys of its statistics.</param>
    /// <param name="directory">The checkpoint's directory, or null.</param>
    public static OftPlatform Of(IEnumerable<string> datasets, string? directory = null)
        => Find(datasets.Select(k => k.ToLowerInvariant()).ToList())
            ?? (directory is null ? null : Find([Path.GetFullPath(directory).ToLowerInvariant()]))
            ?? Libero;

    private static OftPlatform? Find(List<string> keys)
        => keys.Any(k => k.Contains("libero", StringComparison.Ordinal)) ? Libero
            : keys.Any(k => k.Contains("aloha", StringComparison.Ordinal)) ? Aloha
            : keys.Any(k => k.Contains("bridge", StringComparison.Ordinal)) ? Bridge
            : null;
}
