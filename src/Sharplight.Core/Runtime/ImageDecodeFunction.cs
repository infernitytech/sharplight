namespace Sharplight.Runtime;

/// <summary>
/// Decodes an encoded image file for the IR <c>ImageDecode</c> op (<see cref="ImageDecodeKernel"/>).
/// </summary>
/// <param name="encoded">The encoded file (JPEG, PNG, ...).</param>
/// <param name="pixelFormat">The op's <c>pixel_format</c> attribute: <c>rgb</c>, <c>bgr</c> or <c>grayscale</c>.</param>
/// <param name="maxPixels">Upper bound on height · width; a larger image must fail on its header, before the pixel buffers are allocated.</param>
/// <returns>The decoded image.</returns>
public delegate ImageDecodeResult ImageDecodeFunction(ReadOnlySpan<byte> encoded, string pixelFormat, long maxPixels);
