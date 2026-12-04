using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_voice_segment</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeVoiceSegment
{
    public uint StructSize;
    public float Probability;
    public double StartMs;
    public double EndMs;
    public ulong StartFrame;
    public ulong EndFrame;
}
