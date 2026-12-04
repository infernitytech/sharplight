using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_vad_result</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeVadResult
{
    public uint StructSize;
    public uint SegmentSize;
    public nuint SegmentCount;
    public NativeVoiceSegment* Segments;
    public nuint ProbabilityCount;
    public float* Probabilities;
    public double FrameMs;
    public double DurationMs;
    public double TotalMs;
}
