using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_chat_part</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeChatPart
{
    public uint Type;
    public uint Channels;
    public byte* Text;
    public void* Data;
    public nuint DataSize;
    public byte* Format;
    public float* Samples;
    public nuint Frames;
    public uint SampleRate;
    public uint ImageTokens;
}
