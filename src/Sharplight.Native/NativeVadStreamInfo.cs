using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_vad_stream_info</c> (#2873).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeVadStreamInfo
{
    public uint StructSize;
    public uint SampleRate;
    public uint DetectorSampleRate;
    public uint FrameSamples;
    public double FrameMs;
}
