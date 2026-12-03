using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_transcription_segment</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTranscriptionSegment
{
    public uint StructSize;
    public uint Reserved;
    public double StartMs;
    public double EndMs;
    public byte* Text;
    public byte* Language;
    public byte* Speaker;
}
