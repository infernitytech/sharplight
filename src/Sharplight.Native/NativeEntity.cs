using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_entity</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeEntity
{
    public uint StructSize;
    public int TokenIndex;
    public nuint Start;
    public nuint End;
    public float Score;
    public uint Reserved;
    public byte* Label;
    public byte* Text;
}
