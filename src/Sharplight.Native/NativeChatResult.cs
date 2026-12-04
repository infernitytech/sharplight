using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_chat_result</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeChatResult
{
    public uint StructSize;
    public int FinishReason;
    public double QueueMs;
    public double PrefillMs;
    public double DecodeMs;
    public double TotalMs;
    public byte* Text;
    public byte* Reasoning;
    public uint PromptTokens;
    public uint CachedTokens;
    public uint GeneratedTokens;
    public uint ToolCallSize;
    public NativeToolCall* ToolCalls;
    public nuint ToolCallCount;
}
