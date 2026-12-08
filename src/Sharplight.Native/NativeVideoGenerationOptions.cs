using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_video_generation_options</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeVideoGenerationOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* NegativePrompt;
    public byte* Sampler;
    public NativeImage* Image;
    public NativeImage* LastImage;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, NativeGenerationProgress*, void> OnProgress;
    public void* UserData;
    public ulong Seed;
    public double FramesPerSecond;
    public int Width;
    public int Height;
    public int Frames;
    public int Steps;
    public int PreviewInterval;
    public float GuidanceScale;
    public float GuidanceScale2;
    public uint Reserved;

    /// <summary><c>const sharplight_output_allocator *output</c> (#1518): NULL = the large arrays stay in the result's allocation.</summary>
    public NativeOutputAllocator* Output;
}
