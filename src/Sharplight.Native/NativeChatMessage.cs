using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_chat_message</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeChatMessage
{
    public byte* Role;
    public byte* Content;
}
