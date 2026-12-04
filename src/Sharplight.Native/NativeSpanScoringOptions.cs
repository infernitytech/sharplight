using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_span_scoring_options</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeSpanScoringOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
}
