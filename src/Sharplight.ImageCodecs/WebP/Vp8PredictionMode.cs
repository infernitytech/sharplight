namespace Sharplight.ImageCodecs.WebP;

/// <summary>
/// VP8 intra prediction modes. The first four double as the 16x16 luma and chroma modes (DC, TM, V, H); the order is the one
/// <see cref="Vp8Tables.SubblockModeProbabilities"/> and <see cref="Vp8Tables.SubblockModeTree"/> are laid out in.
/// </summary>
internal enum Vp8PredictionMode : byte
{
    /// <summary>Average of the edge pixels.</summary>
    Dc,

    /// <summary>TrueMotion: left + above - above-left.</summary>
    TrueMotion,

    /// <summary>Copy of the row above (smoothed for 4x4 blocks).</summary>
    Vertical,

    /// <summary>Copy of the left column (smoothed for 4x4 blocks).</summary>
    Horizontal,

    /// <summary>4x4 down-right diagonal.</summary>
    DownRight,

    /// <summary>4x4 vertical-right.</summary>
    VerticalRight,

    /// <summary>4x4 down-left diagonal.</summary>
    DownLeft,

    /// <summary>4x4 vertical-left.</summary>
    VerticalLeft,

    /// <summary>4x4 horizontal-down.</summary>
    HorizontalDown,

    /// <summary>4x4 horizontal-up.</summary>
    HorizontalUp,
}
