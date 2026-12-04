using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_entity_result</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeEntityResult
{
    public uint StructSize;
    public uint TextSize;
    public nuint TextCount;
    public double TotalMs;
    public NativeTextEntities* Texts;
}
