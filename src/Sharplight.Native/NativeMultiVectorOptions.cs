using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_multi_vector_options</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeMultiVectorOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
}
