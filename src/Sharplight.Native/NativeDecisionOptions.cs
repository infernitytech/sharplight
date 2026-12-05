using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_decision_options</c> (#1497).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeDecisionOptions
{
    public uint StructSize;
    public uint Flags;
    public uint Format;
    public uint Reserved;
    public nint Cancellation;
    public void* Images;
    public nuint ImageCount;
}
