using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_transcript_update</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTranscriptUpdate
{
    public uint StructSize;
    public int Kind;
    public double StartMs;
    public double EndMs;
    public double ReceivedMs;
    public byte* Text;
    public byte* Language;
}
