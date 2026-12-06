using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// The camera preprocessing openvla-oft's evaluations apply before the processor (<c>experiments/robot/openvla_utils.py</c>, <c>center_crop=True</c>
/// for policies trained with random-crop augmentation): a center crop of <c>scale</c> of the area resized back to the model's square side with
/// TensorFlow's <c>tf.image.crop_and_resize</c> (bilinear, box corners at <c>(1 ± √scale) / 2</c>), on the image as float32 in [0, 1]
/// (<c>convert_image_dtype</c>: · (1 / 255)) and back to 8 bits (clipped, · 255.5, truncated), computed in float32 as TensorFlow's CPU kernel does.
/// openvla-oft resizes other sizes to the side first (a JPEG round trip and a Lanczos resize); here the crop reads any image size directly.
/// </summary>
internal static class OpenVlaOftImagePreprocessing
{
    /// <summary>The center crop as an 8-bit image of <paramref name="side"/>².</summary>
    /// <param name="image">The camera image.</param>
    /// <param name="scale">The crop's share of the area (openvla-oft: 0.9).</param>
    /// <param name="side">The output side (the model's image size).</param>
    public static RgbImage CenterCrop(RgbImage image, float scale, int side)
    {
        int w = image.Width;
        int h = image.Height;
        var rgb = image.Rgb.Span;
        float extent = Math.Clamp(MathF.Sqrt(scale), 0f, 1f);
        float offset = (1f - extent) / 2f;
        float start = offset;
        float end = offset + extent;
        float heightScale = side > 1 ? (end - start) * (h - 1) / (side - 1) : 0f;
        float widthScale = side > 1 ? (end - start) * (w - 1) / (side - 1) : 0f;
        float toUnit = 1f / 255f;
        var output = new byte[side * side * 3];
        var left = new int[side];
        var right = new int[side];
        var xLerp = new float[side];
        for (int x = 0; x < side; x++)
        {
            float inX = side > 1 ? (start * (w - 1)) + (x * widthScale) : 0.5f * (start + end) * (w - 1);
            left[x] = (int)MathF.Floor(inX);
            right[x] = (int)MathF.Ceiling(inX);
            xLerp[x] = inX - left[x];
        }

        for (int y = 0; y < side; y++)
        {
            float inY = side > 1 ? (start * (h - 1)) + (y * heightScale) : 0.5f * (start + end) * (h - 1);
            int top = (int)MathF.Floor(inY);
            int bottom = (int)MathF.Ceiling(inY);
            float yLerp = inY - top;
            for (int x = 0; x < side; x++)
            {
                for (int c = 0; c < 3; c++)
                {
                    float topLeft = rgb[(((top * w) + left[x]) * 3) + c] * toUnit;
                    float topRight = rgb[(((top * w) + right[x]) * 3) + c] * toUnit;
                    float bottomLeft = rgb[(((bottom * w) + left[x]) * 3) + c] * toUnit;
                    float bottomRight = rgb[(((bottom * w) + right[x]) * 3) + c] * toUnit;
                    float upper = topLeft + ((topRight - topLeft) * xLerp[x]);
                    float lower = bottomLeft + ((bottomRight - bottomLeft) * xLerp[x]);
                    float v = upper + ((lower - upper) * yLerp);
                    output[(((y * side) + x) * 3) + c] = (byte)Math.Clamp(Math.Clamp(v, 0f, 1f) * 255.5f, 0f, 255f);
                }
            }
        }

        return new RgbImage(side, side, output);
    }
}
