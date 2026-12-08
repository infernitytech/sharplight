namespace Sharplight.Cpu;

/// <summary>Which <see cref="IVectorClip"/> is exact for a pair of bounds (#1936, #1939, <see cref="VectorClip.Choose(float, float)"/>).</summary>
internal enum ClipKind
{
    /// <summary><see cref="IeeeClip"/>: NaN bounds, hi = -0.</summary>
    Ieee,

    /// <summary><see cref="NativeClip"/>: every other lo except +0.</summary>
    Native,

    /// <summary><see cref="NativeZeroClip"/>: lo = +0.</summary>
    NativeZero,

    /// <summary><see cref="NoClip"/>: lo = -∞ and hi = +∞.</summary>
    Unbounded,
}
