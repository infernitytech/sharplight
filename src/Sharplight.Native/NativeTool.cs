using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_tool</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTool
{
    public byte* Name;
    public byte* Description;
    public byte* Parameters;
    public uint Flags;
    public uint Reserved;
}
