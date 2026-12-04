using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_video_generation_info</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeVideoGenerationInfo
{
    public uint StructSize;
    public uint Flags;
    public int Width;
    public int Height;
    public int Frames;
    public int Steps;
    public double FramesPerSecond;
    public float GuidanceScale;
    public int SizeMultiple;
    public int FrameStep;
    public uint Reserved;
    public byte* Sampler;
    public byte* NegativePrompt;
}
