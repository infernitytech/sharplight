namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Decodes one tile: tier-2, tier-1, dequantization, inverse wavelet, inverse component transform and DC level shift.</summary>
internal static class TileDecoder
{
    /// <summary>Decodes <paramref name="tile"/> of <paramref name="codestream"/>.</summary>
    /// <param name="codestream">The parsed codestream.</param>
    /// <param name="tile">The tile to decode.</param>
    /// <param name="blockDecoder">The tier-1 decoder to use (its buffers are reused).</param>
    public static DecodedTile Decode(Codestream codestream, TileData tile, CodeBlockDecoder blockDecoder)
    {
        var image = codestream.Image;
        int column = tile.Index % image.TilesAcross;
        int row = tile.Index / image.TilesAcross;
        long x0 = Math.Max(image.TileOffsetX + ((long)column * image.TileWidth), image.OffsetX);
        long y0 = Math.Max(image.TileOffsetY + ((long)row * image.TileHeight), image.OffsetY);
        long x1 = Math.Min(image.TileOffsetX + ((long)(column + 1) * image.TileWidth), image.Width);
        long y1 = Math.Min(image.TileOffsetY + ((long)(row + 1) * image.TileHeight), image.Height);
        var parameters = TileCodingParameters.Resolve(image, codestream.Main, tile.Markers);
        int count = image.Components.Count;
        var components = new TileComponent[count];
        for (int c = 0; c < count; c++)
        {
            components[c] = new TileComponent(
                image.Components[c],
                x0,
                y0,
                x1,
                y1,
                parameters.ComponentStyles[c],
                parameters.Quantizations[c],
                parameters.RegionOfInterestShifts[c]);
        }

        var packets = new PacketIterator(components, parameters.CodingStyle.LayerCount, x0, y0, x1, y1).Enumerate(parameters.Volumes);
        new PacketDecoder(tile.ToArray(), components, parameters.CodingStyle).DecodeAll(packets);

        var integerPlanes = new int[count][];
        var floatPlanes = new float[count][];
        for (int c = 0; c < count; c++)
        {
            var component = components[c];
            if (component.Style.IsReversible)
            {
                integerPlanes[c] = new int[component.Width * component.Height];
                DecodeCodeBlocks(component, blockDecoder, integerPlanes[c], null);
                ReversibleWavelet.Inverse(integerPlanes[c], component.Width, component.Resolutions);
            }
            else
            {
                floatPlanes[c] = new float[component.Width * component.Height];
                DecodeCodeBlocks(component, blockDecoder, null, floatPlanes[c]);
                IrreversibleWavelet.Inverse(floatPlanes[c], component.Width, component.Resolutions);
            }
        }

        if (parameters.CodingStyle.MultipleComponentTransform == 1 && count >= 3)
        {
            ApplyComponentTransform(components, integerPlanes, floatPlanes);
        }

        var samples = new int[count][];
        for (int c = 0; c < count; c++)
        {
            samples[c] = LevelShift(image.Components[c], integerPlanes[c], floatPlanes[c]);
        }

        return new DecodedTile((int)x0, (int)y0, (int)x1, (int)y1, components, samples);
    }

    /// <summary>Tier-1 decodes every code-block of a tile-component and stores the dequantized coefficients in its sub-band area.</summary>
    private static void DecodeCodeBlocks(TileComponent component, CodeBlockDecoder blockDecoder, int[]? integers, float[]? floats)
    {
        int stride = component.Width;
        for (int r = 0; r < component.Resolutions.Length; r++)
        {
            var resolution = component.Resolutions[r];
            foreach (var band in resolution.Subbands)
            {
                int offsetX = (band.Orientation & 1) != 0 ? component.Resolutions[r - 1].Width : 0;
                int offsetY = (band.Orientation & 2) != 0 ? component.Resolutions[r - 1].Height : 0;
                float halfStep = 0.5f * band.StepSize;
                foreach (var precinct in band.Precincts)
                {
                    foreach (var block in precinct.CodeBlocks)
                    {
                        if (block.Segments.Count == 0 || block.Width <= 0 || block.Height <= 0)
                        {
                            continue;
                        }

                        int[] coefficients = blockDecoder.Decode(block, band.Orientation, component.Style.Style, component.RegionOfInterestShift);
                        RemoveRegionOfInterestShift(coefficients, block.Width * block.Height, component.RegionOfInterestShift);
                        int origin = ((block.Y0 - band.Y0 + offsetY) * stride) + block.X0 - band.X0 + offsetX;
                        for (int y = 0; y < block.Height; y++)
                        {
                            for (int x = 0; x < block.Width; x++)
                            {
                                int value = coefficients[(y * block.Width) + x];
                                int target = origin + (y * stride) + x;
                                if (integers is not null)
                                {
                                    integers[target] = value / 2;
                                }
                                else
                                {
                                    floats![target] = value * halfStep;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// <summary>Undoes the RGN max-shift (T.800 H.1) the way OpenJPEG does it on the doubled coefficients.</summary>
    private static void RemoveRegionOfInterestShift(int[] coefficients, int count, int shift)
    {
        if (shift == 0)
        {
            return;
        }

        int threshold = 1 << shift;
        for (int i = 0; i < count; i++)
        {
            int value = coefficients[i];
            int magnitude = Math.Abs(value);
            if (magnitude >= threshold)
            {
                magnitude >>= shift;
                coefficients[i] = value < 0 ? -magnitude : magnitude;
            }
        }
    }

    /// <summary>Applies the inverse RCT or ICT to components 0..2.</summary>
    private static void ApplyComponentTransform(TileComponent[] components, int[][] integerPlanes, float[][] floatPlanes)
    {
        bool sameSize = components[1].Width == components[0].Width && components[2].Width == components[0].Width
            && components[1].Height == components[0].Height && components[2].Height == components[0].Height;
        if (!sameSize)
        {
            throw new InvalidDataException("JPEG 2000 multiple component transform needs components 0..2 of equal size");
        }

        bool reversible = components[0].Style.IsReversible;
        if (components[1].Style.IsReversible != reversible || components[2].Style.IsReversible != reversible)
        {
            throw new NotSupportedException("JPEG 2000 component transform over components with different wavelets is not supported");
        }

        if (reversible)
        {
            ComponentTransform.InverseReversible(integerPlanes[0], integerPlanes[1], integerPlanes[2]);
        }
        else
        {
            ComponentTransform.InverseIrreversible(floatPlanes[0], floatPlanes[1], floatPlanes[2]);
        }
    }

    /// <summary>Adds the DC level shift and clamps to the component range (9/7 values are first rounded half to even).</summary>
    private static int[] LevelShift(ImageComponent component, int[]? integers, float[]? floats)
    {
        int shift = component.IsSigned ? 0 : 1 << (component.Precision - 1);
        long min = component.IsSigned ? -(1L << (component.Precision - 1)) : 0;
        long max = component.IsSigned ? (1L << (component.Precision - 1)) - 1 : (1L << component.Precision) - 1;
        if (integers is not null)
        {
            for (int i = 0; i < integers.Length; i++)
            {
                integers[i] = (int)Math.Clamp((long)integers[i] + shift, min, max);
            }

            return integers;
        }

        var result = new int[floats!.Length];
        for (int i = 0; i < floats.Length; i++)
        {
            float value = floats[i];
            if (value > int.MaxValue)
            {
                result[i] = (int)max;
            }
            else if (value < int.MinValue)
            {
                result[i] = (int)min;
            }
            else
            {
                long rounded = (long)MathF.Round(value, MidpointRounding.ToEven);
                result[i] = (int)Math.Clamp(rounded + shift, min, max);
            }
        }

        return result;
    }
}
