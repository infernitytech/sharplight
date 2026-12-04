using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_text_entities</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTextEntities
{
    public uint StructSize;
    public uint EntitySize;
    public nuint EntityCount;
    public NativeEntity* Entities;
    public int TokenCount;
    public uint Reserved;
}
