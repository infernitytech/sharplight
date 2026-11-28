namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Packet progression orders (T.800 Table A.16).</summary>
internal enum ProgressionOrder
{
    /// <summary>Layer, resolution, component, position.</summary>
    LayerResolutionComponentPosition = 0,

    /// <summary>Resolution, layer, component, position.</summary>
    ResolutionLayerComponentPosition = 1,

    /// <summary>Resolution, position, component, layer.</summary>
    ResolutionPositionComponentLayer = 2,

    /// <summary>Position, component, resolution, layer.</summary>
    PositionComponentResolutionLayer = 3,

    /// <summary>Component, position, resolution, layer.</summary>
    ComponentPositionResolutionLayer = 4,
}
