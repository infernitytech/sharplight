namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Decodes one tile: tier-2, tier-1, dequantization, inverse wavelet, inverse component transform and DC level shift.</summary>
internal static class TileDecoder
{
    /// <summary>Code-blocks per parallel work item: most are 64x64 (about 0.5 ms of tier-1 each), so one is worth a hand-off.</summary>
    private const int MinBlocksPerChunk = 1;

    /// <summary>Decodes <paramref name="tile"/> of <paramref name="codestream"/>.</summary>
    /// <param name="codestream">The parsed codestream.</param>
    /// <param name="tile">The tile to decode.</param>
    public static DecodedTile Decode(Codestream codestream, TileData tile)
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
            }
            else
            {
                floatPlanes[c] = new float[component.Width * component.Height];
            }
        }

        DecodeCodeBlocks(components, integerPlanes, floatPlanes);
        for (int c = 0; c < count; c++)
        {
            var component = components[c];
            if (component.Style.IsReversible)
            {
                ReversibleWavelet.Inverse(integerPlanes[c], component.Width, component.Resolutions);
            }
            else
            {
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

    /// <summary>
    /// Tier-1 decodes every code-block of the tile and stores the dequantized coefficients in its sub-band area. Code-blocks are
    /// independent (T.800 D.1) and cover disjoint plane areas, so they are decoded in parallel, one <see cref="CodeBlockDecoder"/> per worker.
    /// </summary>
    private static void DecodeCodeBlocks(TileComponent[] components, int[]?[] integerPlanes, float[]?[] floatPlanes)
    {
        var jobs = new List<CodeBlockJob>();
        for (int c = 0; c < components.Length; c++)
        {
            var component = components[c];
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

                            int origin = ((block.Y0 - band.Y0 + offsetY) * stride) + block.X0 - band.X0 + offsetX;
                            jobs.Add(new CodeBlockJob(c, block, band.Orientation, origin, halfStep));
                        }
                    }
                }
            }
        }

        ParallelWork.For(
            jobs.Count,
            MinBlocksPerChunk,
            static () => new CodeBlockDecoder(),
            (first, last, decoder) =>
            {
                for (int j = first; j < last; j++)
                {
                    var job = jobs[j];
                    var component = components[job.Component];
                    DecodeCodeBlock(job, component, decoder, integerPlanes[job.Component], floatPlanes[job.Component]);
                }
            });
    }

    /// <summary>Tier-1 decodes one code-block into its plane area.</summary>
    private static void DecodeCodeBlock(CodeBlockJob job, TileComponent component, CodeBlockDecoder decoder, int[]? integers, float[]? floats)
    {
        var block = job.Block;
        int stride = component.Width;
        int[] coefficients = decoder.Decode(block, job.Orientation, component.Style.Style, component.RegionOfInterestShift);
        RemoveRegionOfInterestShift(coefficients, block.Width * block.Height, component.RegionOfInterestShift);
        for (int y = 0; y < block.Height; y++)
        {
            var source = coefficients.AsSpan(y * block.Width, block.Width);
            int target = job.Origin + (y * stride);
            if (integers is not null)
            {
                var row = integers.AsSpan(target, block.Width);
                for (int x = 0; x < row.Length; x++)
                {
                    row[x] = source[x] / 2;
                }
            }
            else
            {
                var row = floats.AsSpan(target, block.Width);
                for (int x = 0; x < row.Length; x++)
                {
                    row[x] = source[x] * job.HalfStep;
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
