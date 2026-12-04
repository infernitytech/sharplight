using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_classification_options</c> (#1485).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeClassificationOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public int TopK;
    public uint Reserved;
}
