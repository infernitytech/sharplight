using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_chat_request</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeChatRequest
{
    public uint StructSize;
    public uint Flags;
    public NativeChatMessage* Messages;
    public nuint MessageCount;
    public byte* JsonSchema;
    public ulong Seed;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, byte*, void> OnText;
    public void* UserData;
    public int MaxTokens;
    public float Temperature;
    public float TopP;
    public int TopK;
    public float MinP;
    public float RepetitionPenalty;
    public uint TimeoutMs;
    public uint Reserved;
}
