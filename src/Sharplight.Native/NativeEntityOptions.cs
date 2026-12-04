using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_entity_options</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeEntityOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public float Threshold;
    public uint Reserved;
}
