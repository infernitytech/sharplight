using Sharplight.Hub;
using Sharplight.ImageGeneration;

namespace Sharplight.Studio.ViewModels.Image;

/// <summary>
/// The <see cref="ControlImageEncoding"/> a ControlNet was trained with, recognised by its name (#1901). The engine can't tell: the diffusers
/// configs of stabilityai/stable-diffusion-3.5-large-controlnet-canny and its depth / blur siblings are identical and the weights carry no
/// <c>control_type</c>, so the canny ControlNet's <see cref="ControlImageEncoding.HalfByteRange"/> (its model card, Stability AI's
/// <c>sd3_infer.py</c>; docs/model-support/1744.md) is a Studio default by name.
/// </summary>
internal static class ControlEncodingDefaults
{
    /// <summary>The Hugging Face repository of the SD3.5 Large canny ControlNet.</summary>
    public const string Sd35LargeCannyRepository = "stabilityai/stable-diffusion-3.5-large-controlnet-canny";

    /// <summary>
    /// Names (lower case, <c>_</c> read as <c>-</c>) of the ControlNets trained on <see cref="ControlImageEncoding.HalfByteRange"/>: the
    /// repository name (also in Hugging Face cache folders and the catalog's companion folders) and Stability AI's single-file name.
    /// </summary>
    private static readonly string[] s_halfByteRangeNames = ["stable-diffusion-3.5-large-controlnet-canny", "sd3.5-large-controlnet-canny"];

    /// <summary>The value of a <see cref="ControlImageEncoding"/> in the Image page's <c>controlEncoding</c> choice (the HTTP API's spelling).</summary>
    /// <param name="encoding">The encoding.</param>
    public static string ValueOf(ControlImageEncoding encoding) => encoding == ControlImageEncoding.HalfByteRange ? "half-byte-range" : "signed";

    /// <summary>The encoding of a <c>controlEncoding</c> choice value; anything else is <see cref="ControlImageEncoding.Signed"/>.</summary>
    /// <param name="value">The choice value.</param>
    public static ControlImageEncoding Parse(string value) => value == "half-byte-range" ? ControlImageEncoding.HalfByteRange : ControlImageEncoding.Signed;

    /// <summary>
    /// The encoding a model's ControlNet was trained with: <see cref="ControlImageEncoding.HalfByteRange"/> when the ControlNet file or folder
    /// (<paramref name="controlNetPath"/>) or the manifest of a catalog install (<paramref name="manifests"/>: the model's own, whose source files
    /// include its ControlNet companion, or the ControlNet's) names the SD3.5 Large canny ControlNet, otherwise the default
    /// <see cref="ControlImageEncoding.Signed"/>.
    /// </summary>
    /// <param name="controlNetPath">The ControlNet attached at load (role <c>controlnet</c>), or null / empty.</param>
    /// <param name="manifests">Manifests of the library entries of the model and of the ControlNet (nulls are skipped).</param>
    public static ControlImageEncoding For(string? controlNetPath, params ReadOnlySpan<ModelManifest?> manifests)
    {
        if (!string.IsNullOrEmpty(controlNetPath) && Names(controlNetPath))
        {
            return ControlImageEncoding.HalfByteRange;
        }

        foreach (var manifest in manifests)
        {
            if (manifest is not null
                && (string.Equals(manifest.Repository, Sd35LargeCannyRepository, StringComparison.OrdinalIgnoreCase)
                    || manifest.SourceFiles.Any(file => Names(file.Path))))
            {
                return ControlImageEncoding.HalfByteRange;
            }
        }

        return ControlImageEncoding.Signed;
    }

    /// <summary>Whether a path names a ControlNet trained on <see cref="ControlImageEncoding.HalfByteRange"/> anywhere in it (a folder, file or cache folder name).</summary>
    private static bool Names(string path)
    {
        string normalized = path.Replace('_', '-').ToLowerInvariant();
        return s_halfByteRangeNames.Any(name => normalized.Contains(name, StringComparison.Ordinal));
    }
}
