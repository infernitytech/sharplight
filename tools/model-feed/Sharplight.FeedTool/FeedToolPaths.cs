namespace Sharplight.FeedTool;

/// <summary>Default locations in the repository.</summary>
internal static class FeedToolPaths
{
    /// <summary>The verified catalog, relative to the repository root.</summary>
    public const string Catalog = "catalog/verified-models.json";

    /// <summary>The feed overlay, relative to the repository root.</summary>
    public const string Overlay = "tools/model-feed/feed-overlay.json";

    /// <summary>The feed definition (what the official feed publishes), relative to the repository root.</summary>
    public const string Models = "tools/model-feed/feed-models.json";

    /// <summary>The model set definitions (docs/model-feed.md "Model sets"), relative to the repository root.</summary>
    public const string Sets = "tools/model-feed/feed-sets.json";

    /// <summary>
    /// The calibration text of variants with <c>"calibrate"</c> (<see cref="FeedCalibration"/>), relative to the repository root: the first
    /// 617,650 bytes of wikitext-2-raw-v1 <b>train</b> (whole articles), so the wikitext-2 test text the quality check scores stays unseen.
    /// </summary>
    public const string CalibrationText = "tools/model-feed/calibration/wikitext-2-train-600k.txt";

    /// <summary>The official feed's public key, relative to the repository root.</summary>
    public const string OfficialFeedKey = "tools/model-feed/keys/sharplight-feed.pub.pem";

    /// <summary>A file below the repository that contains the working directory.</summary>
    /// <param name="relative">Path relative to the repository root.</param>
    /// <exception cref="DirectoryNotFoundException">The working directory is not inside a Sharplight repository.</exception>
    public static string InRepository(string relative) =>
        FindInRepository(relative) ?? throw new DirectoryNotFoundException($"No Sharplight repository above {Environment.CurrentDirectory}; pass the path explicitly.");

    /// <summary>A file below the repository that contains the working directory, or <see langword="null"/> outside a repository.</summary>
    /// <param name="relative">Path relative to the repository root.</param>
    /// <returns>The path.</returns>
    public static string? FindInRepository(string relative)
    {
        for (var directory = new DirectoryInfo(Environment.CurrentDirectory); directory is not null; directory = directory.Parent)
        {
            if (File.Exists(Path.Combine(directory.FullName, "Sharplight.slnx")))
            {
                return Path.Combine(directory.FullName, relative);
            }
        }

        return null;
    }
}
