using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_transcription_options</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTranscriptionOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* Language;
    public byte* Prompt;
    public nint Cancellation;
}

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
