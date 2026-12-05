using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_chat_video</c> (#1500): the decoded frames of a video part.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeChatVideo
{
    public uint StructSize;
    public uint Flags;
    public void* Frames;
    public nuint FrameCount;
    public double FramesPerSecond;
}
