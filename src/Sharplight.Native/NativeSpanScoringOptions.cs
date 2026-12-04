using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_span_scoring_options</c> (#1490; images #1497).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSpanScoringOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public void* Images;
    public nuint ImageCount;
}
