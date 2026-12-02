using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_transcription_result</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTranscriptionResult
{
    public uint StructSize;
    public uint SegmentSize;
    public nuint SegmentCount;
    public double DurationMs;
    public double WaitMs;
    public double TotalMs;
    public byte* Text;
    public byte* Language;
    public NativeTranscriptionSegment* Segments;
}
