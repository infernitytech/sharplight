namespace Sharplight.Runtime;

/// <summary>An image decoded by an <see cref="ImageDecodeFunction"/>.</summary>
/// <param name="Width">Width in pixels.</param>
/// <param name="Height">Height in pixels.</param>
/// <param name="Channels">1 (grayscale) or 3 (RGB / BGR).</param>
/// <param name="Pixels">Interleaved row-major HWC samples, <c>Width * Height * Channels</c> bytes.</param>
public sealed record ImageDecodeResult(int Width, int Height, int Channels, ReadOnlyMemory<byte> Pixels);
