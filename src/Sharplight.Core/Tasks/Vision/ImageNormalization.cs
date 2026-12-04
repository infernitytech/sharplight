namespace Sharplight.Vision;

/// <summary>
/// The per-channel (RGB) normalization statistics image processors use when a checkpoint does not give its own. Each property returns a
/// new array, so callers may store or change it.
/// </summary>
internal static class ImageNormalization
{
    /// <summary>OpenAI CLIP's mean (<c>OPENAI_CLIP_MEAN</c> in transformers).</summary>
    public static float[] ClipMean => [0.48145466f, 0.4578275f, 0.40821073f];

    /// <summary>OpenAI CLIP's standard deviation (<c>OPENAI_CLIP_STD</c>).</summary>
    public static float[] ClipStd => [0.26862954f, 0.26130258f, 0.27577711f];

    /// <summary>ImageNet's mean (<c>IMAGENET_DEFAULT_MEAN</c>).</summary>
    public static float[] ImageNetMean => [0.485f, 0.456f, 0.406f];

    /// <summary>ImageNet's standard deviation (<c>IMAGENET_DEFAULT_STD</c>).</summary>
    public static float[] ImageNetStd => [0.229f, 0.224f, 0.225f];

    /// <summary>0.5 per channel (<c>IMAGENET_STANDARD_MEAN</c> / <c>_STD</c>): maps [0, 1] to [-1, 1].</summary>
    public static float[] Half => [0.5f, 0.5f, 0.5f];
}
