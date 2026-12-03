namespace Sharplight.ImageCodecs;

/// <summary>A decoded 8-bit image.</summary>
/// <param name="Width">Width in pixels.</param>
/// <param name="Height">Height in pixels.</param>
/// <param name="Channels">1 (grayscale) or 3 (RGB).</param>
/// <param name="Pixels">Interleaved row-major HWC samples, <c>Width * Height * Channels</c> bytes.</param>
internal sealed record DecodedImage(int Width, int Height, int Channels, ReadOnlyMemory<byte> Pixels);
