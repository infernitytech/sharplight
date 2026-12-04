using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_video_result</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeVideoResult
{
    public uint StructSize;
    public uint FrameSize;
    public nuint FrameCount;
    public double FramesPerSecond;
    public ulong Seed;
    public double TotalMs;
    public NativeImage* Frames;
    public float* AudioSamples;
    public nuint AudioFrames;
    public uint AudioSampleRate;
    public uint AudioChannels;
}
