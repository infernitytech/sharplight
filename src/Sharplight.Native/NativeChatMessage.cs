using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_chat_message</c>; a host before #1492 passes only <see cref="Role"/> and <see cref="Content"/> (request <c>message_size</c> 0).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeChatMessage
{
    public byte* Role;
    public byte* Content;
    public NativeChatPart* Parts;
    public nuint PartCount;
    public NativeToolCall* ToolCalls;
    public nuint ToolCallCount;
    public byte* ToolCallId;
    public byte* Name;
    public byte* Reasoning;
}
