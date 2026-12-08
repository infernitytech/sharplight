using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_tool_call</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeToolCall
{
    public byte* Id;
    public byte* Name;
    public byte* Arguments;
}
