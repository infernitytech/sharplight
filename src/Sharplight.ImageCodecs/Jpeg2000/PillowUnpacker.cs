using System.Buffers.Binary;

namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>
/// Reproduces how Pillow (JPEG2KDecode.c) copies a decoded tile into the image: OpenJPEG's packed per-component tile buffer
/// (1, 2 or 4 bytes per sample) is read back with Pillow's own offsets and shifted to 8 bits without clipping. That also
/// reproduces its quirks: precisions above 8 bits wrap at 256 after rounding, and subsampled components are addressed with
/// <c>tile width / dx</c> rather than the true component width.
/// </summary>
internal static class PillowUnpacker
{
    /// <summary>Output rows per parallel work item.</summary>
    private const int MinRowsPerChunk = 32;

    /// <summary>Picks the unpacker Pillow would use, or throws where Pillow fails or needs a conversion that is not implemented.</summary>
    /// <param name="mode">The Pillow mode from the file header.</param>
    /// <param name="colorSpace">The colour space reported by OpenJPEG.</param>
    /// <param name="components">The SIZ components.</param>
    public static PillowSampleLayout Select(PillowMode mode, ImageColorSpace colorSpace, IReadOnlyList<ImageComponent> components)
    {
        int count = components.Count;
        int firstSubsampled = -1;
        for (int c = 0; c < count; c++)
        {
            if (components[c].SubsamplingX != 1 || components[c].SubsamplingY != 1)
            {
                firstSubsampled = c;
                break;
            }
        }

        // Pillow's guess for an unspecified colour space: chroma subsampling suggests YCbCr.
        if (colorSpace == ImageColorSpace.Unknown)
        {
            colorSpace = count <= 2 ? ImageColorSpace.Gray : firstSubsampled is 1 or 2 ? ImageColorSpace.Sycc : ImageColorSpace.Srgb;
        }

        if (colorSpace == ImageColorSpace.Sycc && count >= 3)
        {
            throw new NotSupportedException("JPEG 2000 images in the sYCC colour space are not supported");
        }

        if (mode == PillowMode.Cmyk || colorSpace == ImageColorSpace.Cmyk)
        {
            throw new NotSupportedException("JPEG 2000 CMYK images are not supported");
        }

        bool notSubsampled = firstSubsampled < 0;
        bool gray = colorSpace == ImageColorSpace.Gray;
        bool srgb = colorSpace == ImageColorSpace.Srgb;
        PillowSampleLayout? layout = mode switch
        {
            PillowMode.Gray when gray && count == 1 && notSubsampled => PillowSampleLayout.Gray,
            PillowMode.Gray16 when gray && count == 1 && notSubsampled => PillowSampleLayout.Gray16,
            PillowMode.GrayAlpha when gray && count == 2 && notSubsampled => PillowSampleLayout.Gray,
            PillowMode.Rgb or PillowMode.Rgba when gray && count <= 2 && notSubsampled => PillowSampleLayout.Gray,
            PillowMode.Rgb when srgb && count >= 3 => PillowSampleLayout.Color,
            PillowMode.Rgba when (srgb && count >= 3) || (gray && count == 4) => PillowSampleLayout.Color,
            _ => null,
        };
        if (layout is null)
        {
            throw new NotSupportedException(
                $"JPEG 2000 image with {count} components, colour space {colorSpace}, mode {mode}"
                + (notSubsampled ? string.Empty : " and subsampling") + " is not supported");
        }

        return layout.Value;
    }

    /// <summary>Writes <paramref name="tile"/> into <paramref name="pixels"/> as Pillow would.</summary>
    /// <param name="tile">The decoded tile.</param>
    /// <param name="image">The SIZ parameters.</param>
    /// <param name="layout">The unpacker from <see cref="Select"/>.</param>
    /// <param name="width">Image width in pixels.</param>
    /// <param name="height">Image height in pixels.</param>
    /// <param name="channels">1 or 3 output channels.</param>
    /// <param name="pixels">The interleaved output image.</param>
    /// <exception cref="InvalidDataException">The tile lies outside the image (Pillow rejects it).</exception>
    public static void Unpack(DecodedTile tile, ImageHeader image, PillowSampleLayout layout, int width, int height, int channels, byte[] pixels)
    {
        int tileWidth = tile.X1 - tile.X0;
        int tileHeight = tile.Y1 - tile.Y0;
        int left = tile.X0 - image.OffsetX;
        int top = tile.Y0 - image.OffsetY;
        if (left + tileWidth > width || top + tileHeight > height)
        {
            throw new InvalidDataException("JPEG 2000 tile lies outside the image area declared by the file header");
        }

        var components = image.Components;
        byte[] buffer = PackTile(tile, tileWidth, tileHeight);
        int componentsUsed = layout == PillowSampleLayout.Color ? 3 : 1;
        var shifts = new int[componentsUsed];
        var offsets = new uint[componentsUsed];
        var sampleSizes = new int[componentsUsed];
        var planeStarts = new long[componentsUsed];
        long planeStart = 0;
        for (int c = 0; c < componentsUsed; c++)
        {
            var component = components[c];
            shifts[c] = (layout == PillowSampleLayout.Gray16 ? 16 : 8) - component.Precision;
            int offset = component.IsSigned ? 1 << (component.Precision - 1) : 0;
            if (shifts[c] < 0)
            {
                offset += 1 << (-shifts[c] - 1);
            }

            offsets[c] = (uint)offset;
            sampleSizes[c] = SampleSize(component.Precision);
            planeStarts[c] = planeStart;
            planeStart += (long)sampleSizes[c] * (tileWidth / component.SubsamplingX) * (tileHeight / component.SubsamplingY);
        }

        // Rows are independent: they are converted in parallel.
        ParallelWork.For(
            tileHeight,
            MinRowsPerChunk,
            static () => 0,
            (first, last, _) =>
            {
                for (int y = first; y < last; y++)
                {
                    int rowStart = ((top + y) * width) + left;
                    for (int x = 0; x < tileWidth; x++)
                    {
                        int target = (rowStart + x) * channels;
                        if (layout == PillowSampleLayout.Color)
                        {
                            for (int c = 0; c < 3; c++)
                            {
                                int dx = components[c].SubsamplingX;
                                int dy = components[c].SubsamplingY;
                                long index = planeStarts[c] + ((long)sampleSizes[c] * (((long)(y / dy) * (tileWidth / dx)) + (x / dx)));
                                pixels[target + c] = (byte)Shift(offsets[c] + Read(buffer, index, sampleSizes[c]), shifts[c]);
                            }

                            continue;
                        }

                        long grayIndex = (long)sampleSizes[0] * (((long)y * tileWidth) + x);
                        uint value = Shift(offsets[0] + Read(buffer, grayIndex, sampleSizes[0]), shifts[0]);
                        byte gray = layout == PillowSampleLayout.Gray16 ? (byte)Math.Min((ushort)value, (ushort)255) : (byte)value;
                        for (int c = 0; c < channels; c++)
                        {
                            pixels[target + c] = gray;
                        }
                    }
                }
            });
    }

    /// <summary>Builds OpenJPEG's opj_decode_tile_data output: each tile-component in turn, packed at its sample size.</summary>
    private static byte[] PackTile(DecodedTile tile, int tileWidth, int tileHeight)
    {
        long packedSize = 0;
        long sampleSizeSum = 0;
        foreach (var component in tile.Components)
        {
            int size = SampleSize(component.Component.Precision);
            packedSize += (long)size * component.Width * component.Height;
            sampleSizeSum += size;
        }

        // Pillow allocates (and zeroes) at least width * height * sum(sample sizes) bytes.
        long bufferSize = Math.Max(packedSize, (long)tileWidth * tileHeight * sampleSizeSum);
        if (bufferSize > Array.MaxLength)
        {
            throw new NotSupportedException("JPEG 2000 tile is too large");
        }

        var buffer = new byte[bufferSize];
        int position = 0;
        for (int c = 0; c < tile.Components.Length; c++)
        {
            int size = SampleSize(tile.Components[c].Component.Precision);
            foreach (int sample in tile.Samples[c])
            {
                switch (size)
                {
                    case 1:
                        buffer[position] = unchecked((byte)sample);
                        break;
                    case 2:
                        BinaryPrimitives.WriteUInt16LittleEndian(buffer.AsSpan(position), unchecked((ushort)sample));
                        break;
                    default:
                        BinaryPrimitives.WriteInt32LittleEndian(buffer.AsSpan(position), sample);
                        break;
                }

                position += size;
            }
        }

        return buffer;
    }

    /// <summary>OpenJPEG's bytes per sample: 1 up to 8 bits, 2 up to 16 bits, 4 otherwise.</summary>
    private static int SampleSize(int precision)
    {
        int size = (precision + 7) >> 3;
        return size == 3 ? 4 : size;
    }

    /// <summary>Reads an unsigned little-endian sample; outside the buffer it reads 0.</summary>
    private static uint Read(byte[] buffer, long index, int size)
    {
        if (index < 0 || index + size > buffer.Length)
        {
            return 0;
        }

        var bytes = buffer.AsSpan((int)index, size);
        return size switch
        {
            1 => bytes[0],
            2 => BinaryPrimitives.ReadUInt16LittleEndian(bytes),
            _ => BinaryPrimitives.ReadUInt32LittleEndian(bytes),
        };
    }

    /// <summary>Pillow's j2ku_shift: left shift for positive, right shift for negative amounts (unsigned).</summary>
    private static uint Shift(uint value, int amount)
    {
        return amount < 0 ? value >> -amount : value << amount;
    }
}
