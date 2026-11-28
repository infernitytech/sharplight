namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>
/// Enumerates the packets of a tile in codestream order (T.800 B.12) for the default progression or a list of
/// progression order changes. A packet that an earlier volume already produced is not produced again.
/// </summary>
internal sealed class PacketIterator
{
    private readonly TileComponent[] components;
    private readonly int layerCount;
    private readonly long tileX0;
    private readonly long tileY0;
    private readonly long tileX1;
    private readonly long tileY1;
    private readonly int maxResolutions;
    private readonly int maxPrecincts;
    private readonly bool[] emitted;
    private readonly List<PacketAddress> packets = [];

    /// <summary>Creates the iterator for a tile whose area on the reference grid is [tileX0, tileX1) x [tileY0, tileY1).</summary>
    public PacketIterator(TileComponent[] components, int layerCount, long tileX0, long tileY0, long tileX1, long tileY1)
    {
        this.components = components;
        this.layerCount = layerCount;
        this.tileX0 = tileX0;
        this.tileY0 = tileY0;
        this.tileX1 = tileX1;
        this.tileY1 = tileY1;
        maxResolutions = components.Max(c => c.Resolutions.Length);
        maxPrecincts = Math.Max(components.Max(c => c.Resolutions.Max(r => r.PrecinctCount)), 1);
        long size = (long)layerCount * maxResolutions * components.Length * maxPrecincts;
        if (size > Array.MaxLength)
        {
            throw new NotSupportedException("JPEG 2000 tile has too many packets");
        }

        emitted = new bool[size];
    }

    /// <summary>Returns the packets of all <paramref name="volumes"/> in order.</summary>
    public List<PacketAddress> Enumerate(IReadOnlyList<ProgressionChange> volumes)
    {
        foreach (var volume in volumes)
        {
            int layerEnd = Math.Min(volume.LayerEnd, layerCount);
            int componentEnd = Math.Min(volume.ComponentEnd, components.Length);
            int resolutionEnd = Math.Min(volume.ResolutionEnd, maxResolutions);
            var bounds = new VolumeBounds(volume.ResolutionStart, resolutionEnd, volume.ComponentStart, componentEnd, layerEnd);
            switch (volume.Order)
            {
                case ProgressionOrder.LayerResolutionComponentPosition:
                    LayerResolutionComponentPosition(bounds);
                    break;
                case ProgressionOrder.ResolutionLayerComponentPosition:
                    ResolutionLayerComponentPosition(bounds);
                    break;
                case ProgressionOrder.ResolutionPositionComponentLayer:
                    ResolutionPositionComponentLayer(bounds);
                    break;
                case ProgressionOrder.PositionComponentResolutionLayer:
                    PositionComponentResolutionLayer(bounds);
                    break;
                default:
                    ComponentPositionResolutionLayer(bounds);
                    break;
            }
        }

        return packets;
    }

    /// <summary>LRCP.</summary>
    private void LayerResolutionComponentPosition(VolumeBounds bounds)
    {
        for (int layer = 0; layer < bounds.LayerEnd; layer++)
        {
            for (int r = bounds.ResolutionStart; r < bounds.ResolutionEnd; r++)
            {
                for (int c = bounds.ComponentStart; c < bounds.ComponentEnd; c++)
                {
                    AllPrecincts(layer, r, c);
                }
            }
        }
    }

    /// <summary>RLCP.</summary>
    private void ResolutionLayerComponentPosition(VolumeBounds bounds)
    {
        for (int r = bounds.ResolutionStart; r < bounds.ResolutionEnd; r++)
        {
            for (int layer = 0; layer < bounds.LayerEnd; layer++)
            {
                for (int c = bounds.ComponentStart; c < bounds.ComponentEnd; c++)
                {
                    AllPrecincts(layer, r, c);
                }
            }
        }
    }

    /// <summary>RPCL.</summary>
    private void ResolutionPositionComponentLayer(VolumeBounds bounds)
    {
        var (stepX, stepY) = PositionSteps(0, components.Length);
        if (stepX == 0)
        {
            return;
        }

        for (int r = bounds.ResolutionStart; r < bounds.ResolutionEnd; r++)
        {
            for (long y = tileY0; y < tileY1; y += stepY - (y % stepY))
            {
                for (long x = tileX0; x < tileX1; x += stepX - (x % stepX))
                {
                    for (int c = bounds.ComponentStart; c < bounds.ComponentEnd; c++)
                    {
                        AllLayersAt(bounds.LayerEnd, r, c, x, y);
                    }
                }
            }
        }
    }

    /// <summary>PCRL.</summary>
    private void PositionComponentResolutionLayer(VolumeBounds bounds)
    {
        var (stepX, stepY) = PositionSteps(0, components.Length);
        if (stepX == 0)
        {
            return;
        }

        for (long y = tileY0; y < tileY1; y += stepY - (y % stepY))
        {
            for (long x = tileX0; x < tileX1; x += stepX - (x % stepX))
            {
                for (int c = bounds.ComponentStart; c < bounds.ComponentEnd; c++)
                {
                    int resolutionEnd = Math.Min(bounds.ResolutionEnd, components[c].Resolutions.Length);
                    for (int r = bounds.ResolutionStart; r < resolutionEnd; r++)
                    {
                        AllLayersAt(bounds.LayerEnd, r, c, x, y);
                    }
                }
            }
        }
    }

    /// <summary>CPRL.</summary>
    private void ComponentPositionResolutionLayer(VolumeBounds bounds)
    {
        for (int c = bounds.ComponentStart; c < bounds.ComponentEnd; c++)
        {
            var (stepX, stepY) = PositionSteps(c, c + 1);
            if (stepX == 0)
            {
                return;
            }

            int resolutionEnd = Math.Min(bounds.ResolutionEnd, components[c].Resolutions.Length);
            for (long y = tileY0; y < tileY1; y += stepY - (y % stepY))
            {
                for (long x = tileX0; x < tileX1; x += stepX - (x % stepX))
                {
                    for (int r = bounds.ResolutionStart; r < resolutionEnd; r++)
                    {
                        AllLayersAt(bounds.LayerEnd, r, c, x, y);
                    }
                }
            }
        }
    }

    /// <summary>Emits the packets of every precinct of resolution <paramref name="r"/> of component <paramref name="c"/>.</summary>
    private void AllPrecincts(int layer, int r, int c)
    {
        var component = components[c];
        if (r >= component.Resolutions.Length)
        {
            return;
        }

        int count = component.Resolutions[r].PrecinctCount;
        for (int p = 0; p < count; p++)
        {
            Emit(new PacketAddress(layer, r, c, p));
        }
    }

    /// <summary>
    /// Emits all layers of the precinct of resolution <paramref name="r"/> of component <paramref name="c"/> that starts at the
    /// reference-grid position (<paramref name="x"/>, <paramref name="y"/>), if one does (T.800 B.12.1.3).
    /// </summary>
    private void AllLayersAt(int layerEnd, int r, int c, long x, long y)
    {
        var component = components[c];
        if (r >= component.Resolutions.Length)
        {
            return;
        }

        var resolution = component.Resolutions[r];
        int levelNumber = component.Resolutions.Length - 1 - r;
        long scaleX = (long)component.Component.SubsamplingX << levelNumber;
        long scaleY = (long)component.Component.SubsamplingY << levelNumber;
        long resolutionX0 = ImageHeader.CeilDiv(tileX0, scaleX);
        long resolutionY0 = ImageHeader.CeilDiv(tileY0, scaleY);
        long resolutionX1 = ImageHeader.CeilDiv(tileX1, scaleX);
        long resolutionY1 = ImageHeader.CeilDiv(tileY1, scaleY);
        int precinctX = resolution.PrecinctWidthExponent + levelNumber;
        int precinctY = resolution.PrecinctHeightExponent + levelNumber;
        if (precinctX >= 62 || precinctY >= 62)
        {
            return;
        }

        bool alignedY = y % (component.Component.SubsamplingY << precinctY) == 0
            || (y == tileY0 && ((resolutionY0 << levelNumber) % (1L << precinctY)) != 0);
        bool alignedX = x % (component.Component.SubsamplingX << precinctX) == 0
            || (x == tileX0 && ((resolutionX0 << levelNumber) % (1L << precinctX)) != 0);
        if (!alignedX || !alignedY || resolution.PrecinctCount == 0 || resolutionX0 == resolutionX1 || resolutionY0 == resolutionY1)
        {
            return;
        }

        long precinctColumn = (ImageHeader.CeilDiv(x, scaleX) >> resolution.PrecinctWidthExponent) - (resolutionX0 >> resolution.PrecinctWidthExponent);
        long precinctRow = (ImageHeader.CeilDiv(y, scaleY) >> resolution.PrecinctHeightExponent) - (resolutionY0 >> resolution.PrecinctHeightExponent);
        long precinct = precinctColumn + (precinctRow * resolution.PrecinctsWide);
        if (precinct < 0 || precinct >= resolution.PrecinctCount)
        {
            return;
        }

        for (int layer = 0; layer < layerEnd; layer++)
        {
            Emit(new PacketAddress(layer, r, c, (int)precinct));
        }
    }

    /// <summary>The smallest precinct size on the reference grid over components [first, end) and their resolutions.</summary>
    private (long X, long Y) PositionSteps(int first, int end)
    {
        long stepX = 0;
        long stepY = 0;
        for (int c = first; c < end; c++)
        {
            var component = components[c];
            for (int r = 0; r < component.Resolutions.Length; r++)
            {
                var resolution = component.Resolutions[r];
                int levelNumber = component.Resolutions.Length - 1 - r;
                int shiftX = resolution.PrecinctWidthExponent + levelNumber;
                int shiftY = resolution.PrecinctHeightExponent + levelNumber;
                if (shiftX < 32)
                {
                    long candidate = (long)component.Component.SubsamplingX << shiftX;
                    stepX = stepX == 0 ? candidate : Math.Min(stepX, candidate);
                }

                if (shiftY < 32)
                {
                    long candidate = (long)component.Component.SubsamplingY << shiftY;
                    stepY = stepY == 0 ? candidate : Math.Min(stepY, candidate);
                }
            }
        }

        return stepY == 0 ? (0, 0) : (stepX, stepY);
    }

    /// <summary>Adds a packet unless it was produced before.</summary>
    private void Emit(PacketAddress packet)
    {
        long index = (((((long)packet.Layer * maxResolutions) + packet.Resolution) * components.Length) + packet.Component) * maxPrecincts
            + packet.Precinct;
        if (emitted[index])
        {
            return;
        }

        emitted[index] = true;
        packets.Add(packet);
    }
}
