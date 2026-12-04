using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_zero_shot_options</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeZeroShotOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* HypothesisTemplate;
    public nint Cancellation;
}
