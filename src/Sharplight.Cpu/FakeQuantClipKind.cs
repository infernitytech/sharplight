namespace Sharplight.Cpu;

/// <summary>Which clip <see cref="FakeQuantKernel"/>'s division loops use for a pair of bounds (#1936, <see cref="FakeQuantKernel.ChooseClip"/>).</summary>
internal enum FakeQuantClipKind
{
    /// <summary><see cref="FakeQuantIeeeClip"/>: NaN bounds, hi = -0.</summary>
    Ieee,

    /// <summary><see cref="FakeQuantNativeClip"/>: every other lo except +0.</summary>
    Native,

    /// <summary><see cref="FakeQuantNativeZeroClip"/>: lo = +0.</summary>
    NativeZero,
}
