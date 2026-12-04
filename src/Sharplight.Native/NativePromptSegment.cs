using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_prompt_segment</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativePromptSegment
{
    public byte* Text;
    public uint Role;
    public uint Kind;
}
